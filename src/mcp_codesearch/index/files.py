"""The source files of a codebase: which there are, and what is in them."""

from __future__ import annotations

import os
import stat
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from mcp_codesearch import log
from mcp_codesearch.index.languages import language_of
from mcp_codesearch.settings import max_file_bytes

if TYPE_CHECKING:
    import pathspec

IGNORE_FILE = ".codesearchignore"

# Dependencies and caches are left out even where they are under version control.
_NEVER = frozenset(
    ".git .hg .mypy_cache .next .nuxt .pytest_cache .svn .tox .venv __pycache__ node_modules "
    "venv".split()
)
# Without Git, nothing tells the output of a build from the source.
_OUTPUT = frozenset("build coverage dist target".split())
_GENERATED = tuple(
    ".bundle.js .lock.json .min.css .min.js .min.mjs -lock.json -lock.yaml -shrinkwrap.json".split()
)
# How long two changes of a file can have the same time, in nanoseconds
_TICK = 20_000_000
# Longer lines on average are data or generated, and cannot be shown.
_LONGEST_LINES = 500


class Entry(NamedTuple):
    """What tells whether a file has changed."""

    # In nanoseconds. Unlike the time of the last write, no program can set this one back.
    # It is 0 if the file has to be read again, whatever it is by then.
    ctime: int
    size: int


def list_files(root: str) -> dict[str, Entry]:
    """Every file to index by its path relative to the root, with ``/`` between the parts."""
    limit = max_file_bytes()
    recent = time.time_ns() - _TICK
    real: dict[str, bool] = {"": True}

    def is_real(directory: str) -> bool:
        """Whether no part of a path is a symlink. Git still knows what was there before."""
        unknown = []
        while directory not in real:
            unknown.append(directory)
            directory = directory.rpartition("/")[0]
        answer = real[directory]
        for place in reversed(unknown):
            answer = real[place] = answer and not os.path.islink(root + place)
        return answer

    entries = {}
    pending = [""]
    while pending:
        prefix = pending.pop()
        tracked = _git_files(root + prefix)
        for name in _walk(root + prefix) if tracked is None else tracked:
            path = f"{prefix}/{name.rstrip('/')}"
            try:
                path.encode()  # or it could not be stored
                info = os.lstat(root + path)
            except (OSError, UnicodeEncodeError):
                continue
            if not is_real(path.rpartition("/")[0]):
                continue
            if stat.S_ISDIR(info.st_mode):
                # A submodule or another repository, but not a work tree of this one.
                if os.path.exists(f"{root}{path}/.git") and (
                    git_common_dir(root + path) != git_common_dir(root + prefix)
                ):
                    pending.append(path)
            elif stat.S_ISREG(info.st_mode) and _is_wanted(path, info.st_size, limit):
                ctime = info.st_ctime_ns if info.st_ctime_ns < recent else 0
                entries[path[1:]] = Entry(ctime, info.st_size)
    return entries


def _is_wanted(path: str, size: int, limit: int) -> bool:
    # A notebook is indexed by its code, which its outputs can exceed many times.
    most = limit * 50 if path.endswith(".ipynb") else limit
    known = language_of(path) and not path.lower().endswith(_GENERATED)
    return bool(known and 0 < size <= most)


# --------------------------------------------------------------------------- #
# With Git, which applies its own ignore rules in milliseconds
# --------------------------------------------------------------------------- #


def _git(directory: str, *args: str) -> list[str] | None:
    """The paths that ``git ls-files`` prints, or None if it fails."""
    # Reading must not take the lock of a commit the user is making meanwhile.
    command = ["git", "--no-optional-locks", "ls-files", "-z", *args]
    try:
        done = subprocess.run(command, cwd=directory, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        log.info(f"Listing the files without git: {e}")
        return None
    if done.returncode:
        return None
    return os.fsdecode(done.stdout).split("\0")[:-1]


def _git_files(directory: str) -> list[str] | None:
    """Tracked files and those that are not ignored, or None if this is no repository.

    A repository inside of this one is listed as a directory.
    """
    if not os.path.exists(f"{directory}/.git"):
        return None
    names = _git(directory, "--cached", "--others", "--deduplicate", "--exclude-standard")
    if names is None:
        return None
    places = {""}
    for name in names:
        place = name.rpartition("/")[0]
        while place not in places:
            places.add(place)
            place = place.rpartition("/")[0]
    if any(os.path.exists(f"{directory}/{place}/{IGNORE_FILE}") for place in places):
        # Git takes only one name for ignore files at a time. It never ignores what it
        # tracks, but this file is made to leave that out too.
        own = f"--exclude-per-directory={IGNORE_FILE}"
        ignored = _git(directory, "--cached", "--others", "--ignored", own)
        names = sorted({*names} - {*(ignored or ())})
    return [name for name in names if _NEVER.isdisjoint(name.split("/"))]


def git_common_dir(root: str) -> str | None:
    """What all work trees of a repository share, or None if this is the root of none."""
    directory = Path(root, ".git")
    try:
        if not directory.is_dir():  # in a linked work tree or a submodule
            directory = Path(root, directory.read_text().partition("gitdir:")[2].strip())
        if (common := directory / "commondir").exists():  # not in a submodule
            directory /= common.read_text().strip()
        return str(directory.resolve())
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# Without Git
# --------------------------------------------------------------------------- #


def _rules(directory: str) -> pathspec.GitIgnoreSpec | None:
    """The rules of the ignore files in a directory, later ones overriding earlier ones."""
    lines: list[str] = []
    for name in (".gitignore", IGNORE_FILE):
        try:
            with open(f"{directory}/{name}", encoding="utf-8", errors="ignore") as file:
                lines += file.read().splitlines()
        except OSError:
            continue
    if not lines:
        return None
    import pathspec  # noqa: PLC0415 - slow to load, and only needed for such files

    return pathspec.GitIgnoreSpec.from_lines(lines)


def _ignored(path: str, rules: list[tuple[str, pathspec.GitIgnoreSpec]]) -> bool:
    """Whether the deepest rule that matches a path ignores it."""
    for prefix, spec in reversed(rules):
        matched = spec.check_file(path[len(prefix) :]).include
        if matched is not None:
            return matched
    return False


def _walk(root: str) -> Iterator[str]:
    """List the files below a directory, without what its ignore files leave out."""
    pending: list[tuple[str, list[tuple[str, pathspec.GitIgnoreSpec]]]] = [("", [])]
    while pending:
        prefix, rules = pending.pop()
        try:
            with os.scandir(f"{root}/{prefix}") as scan:
                entries = sorted(scan, key=lambda entry: entry.name)
        except OSError as e:
            log.info(f"Cannot read {prefix or root}: {e}")
            continue
        if spec := _rules(f"{root}/{prefix}"):
            rules = [*rules, (prefix, spec)]
        for entry in entries:
            path = prefix + entry.name
            if entry.name.startswith(".") or entry.is_symlink():
                continue
            if not entry.is_dir(follow_symlinks=False):
                if language_of(path) and not _ignored(path, rules):
                    yield path
            elif entry.name not in _NEVER | _OUTPUT and not _ignored(f"{path}/", rules):
                pending.append((f"{path}/", rules))


# --------------------------------------------------------------------------- #
# Content
# --------------------------------------------------------------------------- #


def read_bytes(root: str, path: str) -> bytes:
    """What is in a file, without a byte order mark. Raises OSError if it cannot be read."""
    # A file that has become a symlink since it was listed could lead anywhere.
    descriptor = os.open(f"{root}/{path}", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as file:
        return file.read().removeprefix(b"\xef\xbb\xbf")


def read_source(root: str, path: str) -> str | None:
    """The text of a file, or the code of a notebook; None if there is none to index.

    Raises OSError if it cannot be read.
    """
    data = read_bytes(root, path)
    if b"\0" in data[:8000]:
        return None
    # Bytes that are not UTF-8 are rare enough in source code to lose only themselves.
    text = data.decode("utf-8", errors="replace")
    if path.endswith(".ipynb"):
        from mcp_codesearch.index.notebook import extract_notebook_source  # noqa: PLC0415

        text = extract_notebook_source(text).encode("utf-8", errors="replace").decode()
    if not text.strip() or len(text) / (text.count("\n") + 1) > _LONGEST_LINES:
        return None
    return text
