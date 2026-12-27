"""File discovery with nested .gitignore and .codesearchignore support."""

from __future__ import annotations

import errno
import logging
import os
import sys
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import pathspec
from pydantic import BaseModel, ConfigDict
from vector_core.utils.hashing import hash_content

from mcp_codesearch.settings import settings

from .notebook import extract_notebook_source

logger = logging.getLogger(__name__)

# Receives the relative path of what exists but cannot be read, so that a caller does
# not take it for deleted. The path of a directory ends with a slash, and that of the
# codebase itself is "".
OnError = Callable[[str], object]


def _report(on_error: OnError | None, rel_path: str, error: OSError) -> None:
    """Report a failure, unless it means that the path is gone or became a symlink."""
    if rel_path and error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
        return
    logger.info("Cannot read %s: %s", rel_path or "the codebase", error)
    if on_error:
        on_error(rel_path)


def _safe_read_file(
    file_path: Path, on_error: Callable[[OSError], object] | None = None
) -> str | None:
    """Read file atomically without following symlinks (TOCTOU-safe).

    This prevents race conditions where a file could be replaced with a symlink
    between the is_symlink() check and the actual file read.

    Args:
        file_path: Path to the file to read
        on_error: Gets the error if the file cannot be opened or read

    Returns:
        File contents as string, or None if file is a symlink, doesn't exist,
        or cannot be read.
    """
    fd = -1
    try:
        if sys.platform == "win32":
            # No O_NOFOLLOW on Windows; the symlink check has a small TOCTOU window.
            if file_path.is_symlink():
                return None
            with file_path.open("r", encoding="utf-8", newline="") as f:
                return f.read()
        # Unix: Use O_NOFOLLOW for atomic symlink rejection.
        fd = os.open(str(file_path), os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "r", encoding="utf-8", newline="") as f:
            fd = -1  # fdopen took ownership
            return f.read()
    except OSError as e:
        # Symlink, doesn't exist, or permission denied
        if on_error:
            on_error(e)
        return None
    except UnicodeDecodeError as e:
        logger.warning("Skipping invalid UTF-8 source %s: %s", file_path, e)
        return None
    except Exception as e:
        # Log for debugging, but continue (one bad file shouldn't stop indexing)
        logger.debug(f"Unexpected error reading {file_path}: {type(e).__name__}: {e}")
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_indexable_content(
    file_path: Path, on_error: Callable[[OSError], object] | None = None
) -> str | None:
    """Read a file's content for indexing, converting notebooks to their code.

    ``.ipynb`` files are reduced to the source of their code cells (see
    ``extract_notebook_source``) so notebooks are chunked and hashed as code rather
    than as raw JSON. All other files are returned verbatim. Returns ``None`` when
    the file can't be read (mirroring ``_safe_read_file``) or when a notebook has no
    extractable code, so callers skip it via their existing ``is None`` guard.
    """
    content = _safe_read_file(file_path, on_error)
    if content is None:
        return None
    if file_path.suffix.lower() == ".ipynb":
        return extract_notebook_source(content) or None
    return content


# Language detection by extension
EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".ipynb": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".cs": "csharp",
    ".vue": "vue",
    ".svelte": "svelte",
    ".md": "markdown",
    ".sql": "sql",
    ".sh": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
}

# Other names for a language, besides its file extensions.
LANGUAGE_ALIASES = {
    **{ext[1:]: language for ext, language in EXTENSION_TO_LANGUAGE.items()},
    "golang": "go",
    "c++": "cpp",
    "c#": "csharp",
    "shell": "bash",
}


# Directories never traversed during discovery (VCS internals, dependencies,
# build artifacts, caches). These are pruned regardless of ignore files.
_ALWAYS_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".pytest_cache",
        ".mypy_cache",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "target",
        "coverage",
    }
)

# Ignore files honored at every directory level, using gitignore syntax.
# ".codesearchignore" lets a project exclude paths from indexing without
# changing git's behavior (which editing ".gitignore" would).
_IGNORE_FILENAMES: tuple[str, ...] = (".gitignore", ".codesearchignore")


class FileInfo(BaseModel):
    """Information about a discovered file."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    path: Path  # Absolute path
    rel_path: str  # Relative to codebase root
    language: str
    size_bytes: int
    content: str
    content_hash: str
    line_count: int
    mtime: float  # Modification time (seconds since epoch)


class FileMetadata(BaseModel):
    """Lightweight file metadata for fast change detection."""

    rel_path: str
    size_bytes: int
    mtime: float
    content_hash: str


# Ignore rules, each with the directory it applies to as a path prefix ("" for the
# root, else "src/app/"), ordered from the root down.
_IgnoreSpecs = list[tuple[str, pathspec.GitIgnoreSpec]]


def _load_ignore_spec(path: str) -> pathspec.GitIgnoreSpec | None:
    """Parse a gitignore-syntax file into a spec, or None if absent/unreadable."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return pathspec.GitIgnoreSpec.from_lines(f.read().splitlines())
    except OSError:
        return None


def _dir_ignore_specs(directory: str, prefix: str) -> _IgnoreSpecs:
    """Rules of the ignore files directly in ``directory`` (e.g. its own .gitignore)."""
    loaded = (_load_ignore_spec(os.path.join(directory, name)) for name in _IGNORE_FILENAMES)
    return [(prefix, spec) for spec in loaded if spec is not None]


def _root_ignore_specs(root: str) -> _IgnoreSpecs:
    """Root-level specs: ``.git/info/exclude`` (lowest precedence), then ignore files.

    The user's global ``core.excludesFile`` is intentionally not consulted, so that
    indexing stays reproducible and independent of per-machine git configuration.
    """
    info_exclude = _load_ignore_spec(os.path.join(root, ".git", "info", "exclude"))
    specs = [("", info_exclude)] if info_exclude is not None else []
    return specs + _dir_ignore_specs(root, "")


def _detect_language(path: Path) -> str | None:
    """Detect language from file extension."""
    return EXTENSION_TO_LANGUAGE.get(path.suffix.lower())


def _is_ignored(
    rel_path: str,
    specs: _IgnoreSpecs,
    exclude_spec: pathspec.GitIgnoreSpec | None = None,
) -> bool:
    """Decide whether a path is excluded by the accumulated ignore specs.

    Mirrors git precedence: the programmatic ``exclude_spec`` wins outright, then
    the deepest matching ignore file decides (``!`` negations re-include the path),
    falling back to shallower files and finally ``.git/info/exclude``. A directory
    needs a trailing slash to match directory-only patterns such as ``build/``.
    """
    if exclude_spec is not None and exclude_spec.match_file(rel_path):
        return True
    for prefix, spec in reversed(specs):
        include = spec.check_file(rel_path[len(prefix) :]).include
        if include is not None:
            # True: an ignore pattern matched. False: a negation re-includes the path.
            return include
    return False


def _is_pruned(name: str, rel_path: str, specs: _IgnoreSpecs) -> bool:
    """Whether the walk leaves out a directory, by its name or an ignore rule.

    Git does not descend into ignored directories either. The programmatic
    ``exclude_patterns`` do not prune: they have always been matched against files,
    so that a later ``!dir/keep.py`` can re-include one.
    """
    return (
        name.startswith(".") or name in _ALWAYS_EXCLUDE_DIRS or _is_ignored(f"{rel_path}/", specs)
    )


def walk_reaches(root: Path, directory: Path) -> bool:
    """Whether indexing ``root`` includes ``directory``, a resolved path below it."""
    path, prefix = str(root), ""
    specs = _root_ignore_specs(path)
    for name in directory.relative_to(root).parts:
        if _is_pruned(name, prefix + name, specs):
            return False
        path, prefix = os.path.join(path, name), f"{prefix}{name}/"
        specs = specs + _dir_ignore_specs(path, prefix)
    return True


def _walk_codebase(  # noqa: PLR0912
    codebase_path: Path,
    extensions: set[str],
    max_size: int,
    exclude_spec: pathspec.GitIgnoreSpec | None = None,
    on_error: OnError | None = None,
) -> Iterator[tuple[str, os.stat_result]]:
    """Walk a codebase, yielding ``(rel_path, stat)`` for indexable files.

    This is the single traversal shared by :func:`discover_files` and
    :func:`scan_file_metadata` so the two cannot drift apart. It handles directory
    pruning (always-excluded dirs, dot directories, symlinks, ignored directories),
    nested ``.gitignore`` / ``.codesearchignore`` accumulation plus
    ``.git/info/exclude``, symlink and hidden-file skipping, extension filtering,
    and size limits. Ignore files are honored at every directory level, matching
    git's "deeper files override shallower" semantics.

    The order is that of a top-down ``os.walk``: a directory's files, then its
    subdirectories. The type of an entry comes with the listing, so only files that
    can be indexed cost a system call.
    """
    # Directories to visit, each with its path prefix and its parent's specs.
    pending: list[tuple[str, str, _IgnoreSpecs]] = [(str(codebase_path), "", [])]
    while pending:
        directory, prefix, specs = pending.pop()
        try:
            with os.scandir(directory) as scan:
                entries = list(scan)
        except OSError as e:
            _report(on_error, prefix, e)
            continue
        if not prefix:
            specs = _root_ignore_specs(directory)
        elif any(entry.name in _IGNORE_FILENAMES for entry in entries):
            specs = specs + _dir_ignore_specs(directory, prefix)

        subdirectories: list[tuple[str, str, _IgnoreSpecs]] = []
        for entry in entries:
            name = entry.name
            rel_path = prefix + name
            try:
                # Not following symlinks prevents infinite loops from links to parents.
                if name.startswith(".") or entry.is_symlink():
                    continue
                is_dir = entry.is_dir()
            except OSError as e:  # possible where a listing does not tell the type
                _report(on_error, rel_path, e)
                continue
            if is_dir:
                if not _is_pruned(name, rel_path, specs):
                    subdirectories.append((entry.path, f"{rel_path}/", specs))
                continue
            extension = os.path.splitext(name)[1].lower()
            if extension not in extensions or _is_ignored(rel_path, specs, exclude_spec):
                continue
            try:
                rel_path.encode("utf-8")  # or it could not be stored
                stat = entry.stat(follow_symlinks=False)
            except UnicodeEncodeError:
                logger.warning("Skipping file %r, whose name is not valid UTF-8", rel_path)
                continue
            except OSError as e:
                _report(on_error, rel_path, e)
                continue
            # Notebooks are indexed by their (typically small) extracted code, not
            # their raw JSON, so cell outputs must not push a notebook past the
            # raw-size limit: that would exclude it from discovery and the metadata
            # scan, and the next incremental pass would then delete it from the
            # index. Empty files are still skipped.
            if stat.st_size == 0 or (stat.st_size > max_size and extension != ".ipynb"):
                continue
            yield rel_path, stat
        pending.extend(reversed(subdirectories))


def discover_files(
    codebase_path: str | Path,
    include_extensions: set[str] | None = None,
    exclude_patterns: list[str] | None = None,
    max_file_size_kb: int | None = None,
) -> Iterator[FileInfo]:
    """
    Discover code files in a codebase.

    Args:
        codebase_path: Root path of codebase
        include_extensions: Extensions to include (default: from settings)
        exclude_patterns: Additional gitignore-style patterns to exclude
        max_file_size_kb: Max file size in KB (default: from settings)

    Yields:
        FileInfo for each discovered file
    """
    codebase_path = Path(codebase_path).resolve()
    extensions = include_extensions or settings.code_extensions
    max_size = (max_file_size_kb or settings.max_file_size_kb) * 1024
    exclude_spec = pathspec.GitIgnoreSpec.from_lines(exclude_patterns) if exclude_patterns else None

    for rel_path, stat in _walk_codebase(codebase_path, extensions, max_size, exclude_spec):
        file_path = codebase_path / rel_path
        # Read content (TOCTOU-safe; notebooks are reduced to their code cells)
        content = _read_indexable_content(file_path)
        if content is None:
            logger.debug(f"Skipping file {rel_path}: could not read (symlink or permission issue)")
            continue
        # Detect language
        language = _detect_language(file_path)
        if not language:
            continue

        yield FileInfo(
            path=file_path,
            rel_path=rel_path,
            language=language,
            size_bytes=stat.st_size,
            content=content,
            content_hash=hash_content(content),
            line_count=content.count("\n") + 1,
            mtime=stat.st_mtime,
        )


def read_specific_files(
    codebase_path: str | Path,
    relative_paths: set[str],
    on_error: OnError | None = None,
) -> Iterator[FileInfo]:
    """
    Read only specific files by their relative paths.

    This is more efficient than discover_files() when you know exactly which
    files need to be read (e.g., during incremental indexing where only
    new/modified files need content loaded).

    Args:
        codebase_path: Root path of codebase
        relative_paths: Set of relative paths to read
        on_error: Gets each path that exists but cannot be read

    Yields:
        FileInfo for each valid file
    """
    codebase_path = Path(codebase_path).resolve()

    for rel_path in relative_paths:
        file_path = codebase_path / rel_path

        # Validate path containment (prevent traversal attacks like "../../../etc/passwd")
        try:
            resolved = file_path.resolve()
            resolved.relative_to(codebase_path)
        except ValueError:
            logger.warning(f"Path traversal attempt blocked: {rel_path}")
            continue

        # Detect language
        language = _detect_language(resolved)
        if not language:
            continue

        # Get stats
        report = partial(_report, on_error, rel_path)
        try:
            stat = resolved.stat()
        except OSError as e:
            report(e)
            continue
        if stat.st_size == 0:
            continue

        # Read content (TOCTOU-safe; notebooks are reduced to their code cells)
        content = _read_indexable_content(resolved, report)
        if content is None:
            logger.debug(f"Skipping file {rel_path}: could not read (symlink or permission issue)")
            continue

        yield FileInfo(
            path=resolved,
            rel_path=rel_path,
            language=language,
            size_bytes=stat.st_size,
            content=content,
            content_hash=hash_content(content),
            line_count=content.count("\n") + 1,
            mtime=stat.st_mtime,
        )


def scan_file_metadata(
    codebase_path: str | Path,
    include_extensions: set[str] | None = None,
    max_file_size_kb: int | None = None,
    on_error: OnError | None = None,
) -> Iterator[tuple[str, float, int]]:
    """
    Fast scan returning only (rel_path, mtime, size) for each file.

    This is much faster than discover_files() as it doesn't read file content.
    Use for quick change detection before committing to full file reads. Honors
    the same directory pruning and ignore rules as discover_files(), so change
    detection and full indexing agree on which files are indexable.

    ``on_error`` gets each path that exists but cannot be read, as no file below it is
    yielded.

    Yields:
        Tuple of (rel_path, mtime, size_bytes)
    """
    codebase_path = Path(codebase_path).resolve()
    extensions = include_extensions or settings.code_extensions
    max_size = (max_file_size_kb or settings.max_file_size_kb) * 1024

    for rel_path, stat in _walk_codebase(codebase_path, extensions, max_size, on_error=on_error):
        yield (rel_path, stat.st_mtime, stat.st_size)
