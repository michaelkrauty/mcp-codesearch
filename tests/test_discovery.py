"""Tests for file discovery in mcp-codesearch."""

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
from vector_core.utils.hashing import hash_content

import mcp_codesearch.indexer.discovery as discovery_module
from mcp_codesearch.indexer.discovery import (
    EXTENSION_TO_LANGUAGE,
    FileInfo,
    FileMetadata,
    _detect_language,
    _load_ignore_spec,
    discover_files,
    read_specific_files,
    scan_file_metadata,
    walk_reaches,
)
from mcp_codesearch.indexer.notebook import extract_notebook_source
from mcp_codesearch.settings import settings


class TestFileInfo:
    """Tests for FileInfo dataclass."""

    def test_creation(self, tmp_path):
        """Create FileInfo with all fields."""
        info = FileInfo(
            path=tmp_path / "test.py",
            rel_path="test.py",
            language="python",
            size_bytes=100,
            content="print('hello')",
            content_hash="abc123",
            line_count=1,
            mtime=1234567890.0,
        )

        assert info.path == tmp_path / "test.py"
        assert info.rel_path == "test.py"
        assert info.language == "python"
        assert info.size_bytes == 100
        assert info.line_count == 1


class TestFileMetadata:
    """Tests for FileMetadata dataclass."""

    def test_creation(self):
        """Create FileMetadata with all fields."""
        meta = FileMetadata(
            rel_path="src/main.py",
            size_bytes=500,
            mtime=1234567890.0,
            content_hash="def456",
        )

        assert meta.rel_path == "src/main.py"
        assert meta.size_bytes == 500
        assert meta.content_hash == "def456"


class TestExtensionToLanguage:
    """Tests for language extension mapping."""

    def test_common_languages(self):
        """Common language extensions are mapped."""
        assert EXTENSION_TO_LANGUAGE[".py"] == "python"
        assert EXTENSION_TO_LANGUAGE[".js"] == "javascript"
        assert EXTENSION_TO_LANGUAGE[".ts"] == "typescript"
        assert EXTENSION_TO_LANGUAGE[".go"] == "go"
        assert EXTENSION_TO_LANGUAGE[".rs"] == "rust"
        assert EXTENSION_TO_LANGUAGE[".java"] == "java"

    def test_typescript_variants(self):
        """TypeScript variants are mapped."""
        assert EXTENSION_TO_LANGUAGE[".ts"] == "typescript"
        assert EXTENSION_TO_LANGUAGE[".tsx"] == "typescript"

    def test_javascript_variants(self):
        """JavaScript variants are mapped."""
        assert EXTENSION_TO_LANGUAGE[".js"] == "javascript"
        assert EXTENSION_TO_LANGUAGE[".jsx"] == "javascript"

    def test_c_cpp_headers(self):
        """C/C++ headers are mapped."""
        assert EXTENSION_TO_LANGUAGE[".c"] == "c"
        assert EXTENSION_TO_LANGUAGE[".h"] == "c"
        assert EXTENSION_TO_LANGUAGE[".cpp"] == "cpp"
        assert EXTENSION_TO_LANGUAGE[".hpp"] == "cpp"


class TestLoadIgnoreSpec:
    """Tests for _load_ignore_spec function."""

    def test_loads_patterns(self, tmp_path):
        """Loads gitignore patterns."""
        (tmp_path / ".gitignore").write_text("*.log\n__pycache__/\n")

        spec = _load_ignore_spec(tmp_path / ".gitignore")

        assert spec is not None
        assert spec.match_file("debug.log")
        assert spec.match_file("__pycache__/cache.pyc")

    def test_no_gitignore(self, tmp_path):
        """Returns None when no .gitignore."""
        spec = _load_ignore_spec(tmp_path / ".gitignore")
        assert spec is None


class TestHashContent:
    """Tests for hash_content function."""

    def test_deterministic(self):
        """Same content produces same hash."""
        assert hash_content("hello") == hash_content("hello")

    def test_different_content(self):
        """Different content produces different hashes."""
        assert hash_content("hello") != hash_content("world")

    def test_sha256_format(self):
        """Hash is 64 character hex string."""
        result = hash_content("test")
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)


class TestDetectLanguage:
    """Tests for _detect_language function."""

    def test_python_file(self, tmp_path):
        """Detects Python files."""
        assert _detect_language(tmp_path / "main.py") == "python"

    def test_javascript_file(self, tmp_path):
        """Detects JavaScript files."""
        assert _detect_language(tmp_path / "app.js") == "javascript"

    def test_unknown_extension(self, tmp_path):
        """Returns None for unknown extensions."""
        assert _detect_language(tmp_path / "data.xyz") is None

    def test_case_insensitive(self, tmp_path):
        """Extension matching is case-insensitive."""
        assert _detect_language(tmp_path / "Main.PY") == "python"


class TestDiscoverFiles:
    """Tests for discover_files function."""

    def test_discovers_python_files(self, tmp_path):
        """Discovers Python files."""
        (tmp_path / "main.py").write_text("print('hello')")
        (tmp_path / "utils.py").write_text("def helper(): pass")

        files = list(discover_files(tmp_path))

        assert len(files) == 2
        rel_paths = [f.rel_path for f in files]
        assert "main.py" in rel_paths
        assert "utils.py" in rel_paths

    def test_recursive_discovery(self, tmp_path):
        """Discovers files in subdirectories."""
        (tmp_path / "root.py").write_text("root")
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "nested.py").write_text("nested")

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert "root.py" in rel_paths
        assert "subdir/nested.py" in rel_paths

    def test_excludes_hidden_files(self, tmp_path):
        """Excludes hidden files."""
        (tmp_path / "visible.py").write_text("visible")
        (tmp_path / ".hidden.py").write_text("hidden")

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert "visible.py" in rel_paths
        assert ".hidden.py" not in rel_paths

    def test_excludes_node_modules(self, tmp_path):
        """Excludes node_modules directory."""
        (tmp_path / "main.js").write_text("main")
        nm = tmp_path / "node_modules"
        nm.mkdir()
        (nm / "lib.js").write_text("lib")

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert not any("node_modules" in p for p in rel_paths)

    def test_excludes_pycache(self, tmp_path):
        """Excludes __pycache__ directory."""
        (tmp_path / "main.py").write_text("main")
        pc = tmp_path / "__pycache__"
        pc.mkdir()
        (pc / "main.cpython-39.pyc").write_text("compiled")

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert not any("__pycache__" in p for p in rel_paths)

    def test_respects_gitignore(self, tmp_path):
        """Respects .gitignore patterns."""
        (tmp_path / ".gitignore").write_text("*.log\nbuild/\n")
        (tmp_path / "main.py").write_text("main")
        (tmp_path / "debug.log").write_text("log")
        build = tmp_path / "build"
        build.mkdir()
        (build / "output.py").write_text("output")

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert "main.py" in rel_paths
        assert "debug.log" not in rel_paths
        assert not any("build" in p for p in rel_paths)

    def test_extension_filter(self, tmp_path):
        """Filters by extension."""
        (tmp_path / "main.py").write_text("python")
        (tmp_path / "app.js").write_text("javascript")
        (tmp_path / "data.txt").write_text("text")

        files = list(discover_files(tmp_path, include_extensions={".py"}))

        rel_paths = [f.rel_path for f in files]
        assert "main.py" in rel_paths
        assert "app.js" not in rel_paths

    def test_exclude_patterns(self, tmp_path):
        """Applies additional exclude patterns."""
        (tmp_path / "main.py").write_text("main")
        (tmp_path / "test_main.py").write_text("test")

        files = list(discover_files(tmp_path, exclude_patterns=["test_*"]))

        rel_paths = [f.rel_path for f in files]
        assert "main.py" in rel_paths
        assert "test_main.py" not in rel_paths

    def test_size_limit(self, tmp_path):
        """Respects file size limit."""
        (tmp_path / "small.py").write_text("small")
        (tmp_path / "large.py").write_text("x" * 10000)

        files = list(discover_files(tmp_path, max_file_size_kb=1))

        rel_paths = [f.rel_path for f in files]
        assert "small.py" in rel_paths
        assert "large.py" not in rel_paths

    def test_skips_empty_files(self, tmp_path):
        """Skips empty files."""
        (tmp_path / "content.py").write_text("content")
        (tmp_path / "empty.py").write_text("")

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert "content.py" in rel_paths
        assert "empty.py" not in rel_paths

    def test_file_info_content(self, tmp_path):
        """FileInfo contains correct content."""
        content = "def hello():\n    print('world')\n"
        (tmp_path / "main.py").write_text(content)

        files = list(discover_files(tmp_path))

        assert len(files) == 1
        assert files[0].content == content
        assert files[0].language == "python"
        assert files[0].line_count == 3

    def test_skips_symlinks(self, tmp_path):
        """Skips symlinked files."""
        real = tmp_path / "real.py"
        real.write_text("real")
        link = tmp_path / "link.py"
        link.symlink_to(real)

        files = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in files]
        assert "real.py" in rel_paths
        assert "link.py" not in rel_paths


class TestScanFileMetadata:
    """Tests for scan_file_metadata function."""

    def test_returns_tuples(self, tmp_path):
        """Returns (rel_path, mtime, size) tuples."""
        (tmp_path / "main.py").write_text("content")

        results = list(scan_file_metadata(tmp_path))

        assert len(results) == 1
        rel_path, mtime, size = results[0]
        assert rel_path == "main.py"
        assert mtime > 0
        assert size == 7

    def test_faster_than_discover(self, tmp_path):
        """Metadata scan doesn't read content."""
        for i in range(5):
            (tmp_path / f"file{i}.py").write_text(f"content {i}")

        # Should work without reading content
        results = list(scan_file_metadata(tmp_path))
        assert len(results) == 5

    def test_respects_gitignore(self, tmp_path):
        """Respects .gitignore patterns."""
        (tmp_path / ".gitignore").write_text("ignored.py\n")
        (tmp_path / "main.py").write_text("main")
        (tmp_path / "ignored.py").write_text("ignored")

        results = list(scan_file_metadata(tmp_path))

        rel_paths = [r[0] for r in results]
        assert "main.py" in rel_paths
        assert "ignored.py" not in rel_paths


class TestDiscoverFilesEdgeCases:
    """Tests for discover_files edge cases."""

    def test_gitignore_pattern_skip(self, tmp_path):
        """Files matching gitignore are skipped (line 161)."""
        # Use .py extension so it passes extension filter but is caught by gitignore
        (tmp_path / ".gitignore").write_text("ignored.py\n")
        (tmp_path / "main.py").write_text("main content")
        (tmp_path / "ignored.py").write_text("should be ignored by gitignore")

        results = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in results]
        assert "main.py" in rel_paths
        assert "ignored.py" not in rel_paths

    def test_read_error_skip(self, tmp_path, monkeypatch):
        """Files that raise Exception on read are skipped (lines 180-181)."""
        (tmp_path / "good.py").write_text("good content")
        (tmp_path / "bad.py").write_text("bad content")

        if sys.platform == "win32":
            # Windows uses Path.read_text
            original_read_text = Path.read_text

            def mock_read_text(self, *args, **kwargs):
                if self.name == "bad.py":
                    raise UnicodeDecodeError("utf-8", b"", 0, 1, "mock error")
                return original_read_text(self, *args, **kwargs)

            monkeypatch.setattr(Path, "read_text", mock_read_text)
        else:
            # Unix uses os.fdopen - mock _safe_read_file directly
            original_safe_read = discovery_module._safe_read_file

            def mock_safe_read(file_path, *args):
                if file_path.name == "bad.py":
                    return None  # Simulate read failure
                return original_safe_read(file_path, *args)

            monkeypatch.setattr(discovery_module, "_safe_read_file", mock_safe_read)

        results = list(discover_files(tmp_path))

        rel_paths = [f.rel_path for f in results]
        assert "good.py" in rel_paths
        assert "bad.py" not in rel_paths

    def test_unknown_language_skip(self, tmp_path):
        """Files with unknown language extension are skipped (line 186)."""
        # .xyz is not in EXTENSION_TO_LANGUAGE, but force it through extension filter
        (tmp_path / "main.py").write_text("python content")
        (tmp_path / "unknown.xyz").write_text("unknown language content")

        # Force .xyz through extension filter - it will be rejected at language detection
        results = list(discover_files(tmp_path, include_extensions={".py", ".xyz"}))

        rel_paths = [f.rel_path for f in results]
        assert "main.py" in rel_paths
        # .xyz passes extension filter but fails language detection (line 186)
        assert "unknown.xyz" not in rel_paths


class TestScanFileMetadataEdgeCases:
    """Tests for scan_file_metadata edge cases."""

    def test_empty_file_skip(self, tmp_path):
        """Empty files are skipped (line 281)."""
        (tmp_path / "content.py").write_text("content")
        (tmp_path / "empty.py").write_text("")

        results = list(scan_file_metadata(tmp_path))

        rel_paths = [r[0] for r in results]
        assert "content.py" in rel_paths
        assert "empty.py" not in rel_paths

    def test_symlink_skip(self, tmp_path):
        """Symlinks are skipped (line 267)."""
        real_file = tmp_path / "real.py"
        real_file.write_text("real content")

        symlink = tmp_path / "link.py"
        symlink.symlink_to(real_file)

        results = list(scan_file_metadata(tmp_path))

        rel_paths = [r[0] for r in results]
        assert "real.py" in rel_paths
        assert "link.py" not in rel_paths

    def test_wrong_extension_skip(self, tmp_path):
        """Files with wrong extension are skipped (line 271)."""
        (tmp_path / "code.py").write_text("python")
        (tmp_path / "data.txt").write_text("text data")

        results = list(scan_file_metadata(tmp_path))

        rel_paths = [r[0] for r in results]
        assert "code.py" in rel_paths
        assert "data.txt" not in rel_paths

    def test_file_that_vanishes_after_the_listing_is_no_error(self, tmp_path, monkeypatch):
        (tmp_path / "good.py").write_text("good content")
        (tmp_path / "gone.py").write_text("gone content")
        scandir = os.scandir

        def vanishing(path):
            entries = list(scandir(path))
            (tmp_path / "gone.py").unlink(missing_ok=True)
            return nullcontext(entries)

        monkeypatch.setattr(discovery_module.os, "scandir", vanishing)

        failed = []
        found = [r[0] for r in scan_file_metadata(tmp_path, on_error=failed.append)]
        assert (found, failed) == (["good.py"], [])

    @pytest.mark.skipif(sys.platform == "darwin", reason="file names are always UTF-8")
    def test_name_that_is_not_utf8_is_skipped(self, tmp_path, caplog):
        """Qdrant cannot store it, and one used to stop everything from being indexed."""
        (tmp_path / "good.py").write_text("x = 1\n")
        for name in (b"bad\xff.py", b"dir\xff/a.py"):
            path = tmp_path / os.fsdecode(name)
            path.parent.mkdir(exist_ok=True)
            path.write_text("x = 1\n")

        assert [r[0] for r in scan_file_metadata(tmp_path)] == ["good.py"]
        assert caplog.text.count("not valid UTF-8") == 2


class TestWalk:
    """The walk must find what ``os.walk`` did, in the same order, as the order of
    files decides which are indexed first."""

    @staticmethod
    def _tree(root: Path) -> None:
        for name in ("b/z.py", "b/a.py", "b/deep/er/x.py", "a/one.py", "top.py", "z/last.rs"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x = 1\n")
        for name in ("node_modules/dep.py", ".hidden/h.py", "b/build/out.py", ".dot.py"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x = 1\n")
        (root / "b" / "link.py").symlink_to(root / "top.py")
        (root / "b" / "up").symlink_to(root)

    def test_order_is_that_of_os_walk(self, tmp_path):
        self._tree(tmp_path)
        skipped = {"node_modules", ".hidden", "build", "up"}
        expected = []
        for directory, dirs, files in os.walk(tmp_path):
            dirs[:] = [d for d in dirs if d not in skipped]
            rel = Path(directory).relative_to(tmp_path)
            expected += [str(rel / f) for f in files if f not in ("link.py", ".dot.py")]

        assert len(expected) == 6
        assert [r[0] for r in scan_file_metadata(tmp_path)] == expected
        assert [f.rel_path for f in discover_files(tmp_path)] == expected

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_unreadable_directory_is_skipped(self, tmp_path):
        self._tree(tmp_path)
        (tmp_path / "b").chmod(0)
        failed = []
        try:
            found = {r[0] for r in scan_file_metadata(tmp_path, on_error=failed.append)}
        finally:
            (tmp_path / "b").chmod(0o700)
        assert found == {"a/one.py", "top.py", "z/last.rs"}
        assert failed == ["b/"]

    def test_ignore_files_are_opened_only_where_there_are_any(self, tmp_path, monkeypatch):
        self._tree(tmp_path)
        (tmp_path / "b" / ".gitignore").write_text("z.py\n")
        opened = []

        def load(path):
            opened.append(Path(path).relative_to(tmp_path).parent.as_posix())
            return _load_ignore_spec(path)

        monkeypatch.setattr(discovery_module, "_load_ignore_spec", load)
        assert "b/z.py" not in {r[0] for r in scan_file_metadata(tmp_path)}
        assert set(opened) == {".git/info", ".", "b"}

    @pytest.mark.parametrize(
        ("directory", "reached"),
        [
            ("src", True),
            ("src/app/deep", True),
            ("src/generated", False),  # .codesearchignore in src
            ("src/generated/sub", False),
            ("vendor", False),  # .gitignore in the root
            ("vendor/kept", False),  # Git does not look into an ignored directory
            ("private", False),  # .git/info/exclude
            ("node_modules/pkg", False),
            (".config/tool", False),
        ],
    )
    def test_walk_reaches(self, directory, reached, tmp_path):
        path = tmp_path / directory
        path.mkdir(parents=True)
        (path / "a.py").write_text("a = 1\n")
        (tmp_path / "src").mkdir(exist_ok=True)
        (tmp_path / "src" / ".codesearchignore").write_text("generated/\n")
        (tmp_path / ".gitignore").write_text("vendor/\n!vendor/kept/\n")
        (tmp_path / ".git" / "info").mkdir(parents=True)
        (tmp_path / ".git" / "info" / "exclude").write_text("private\n")

        assert walk_reaches(tmp_path, path) is reached
        assert (f"{directory}/a.py" in {r[0] for r in scan_file_metadata(tmp_path)}) is reached


class TestNestedGitignore:
    """Tests for nested .gitignore support (rules accumulate down the tree)."""

    def test_subdir_gitignore_excludes_its_files(self, tmp_path):
        """A .gitignore in a subdirectory excludes matching files there."""
        (tmp_path / "keep.py").write_text("keep")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / ".gitignore").write_text("*.generated.py\n")
        (sub / "real.py").write_text("real")
        (sub / "thing.generated.py").write_text("generated")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "keep.py" in rels
        assert "sub/real.py" in rels
        assert "sub/thing.generated.py" not in rels

    def test_subdir_gitignore_scoped_to_its_subtree(self, tmp_path):
        """A subdir .gitignore must not affect siblings with the same filename."""
        a = tmp_path / "a"
        a.mkdir()
        b = tmp_path / "b"
        b.mkdir()
        (a / ".gitignore").write_text("secret.py\n")
        (a / "secret.py").write_text("x")
        (b / "secret.py").write_text("y")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "a/secret.py" not in rels
        assert "b/secret.py" in rels

    def test_nested_gitignore_prunes_directory(self, tmp_path):
        """A directory-only pattern in a nested .gitignore prunes that directory."""
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / ".gitignore").write_text("generated/\n")
        gen = sub / "generated"
        gen.mkdir()
        (gen / "out.py").write_text("x")
        (sub / "keep.py").write_text("y")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "sub/keep.py" in rels
        assert not any("generated" in r for r in rels)

    def test_gitignore_files_not_indexed(self, tmp_path):
        """The ignore files themselves are never indexed."""
        (tmp_path / ".gitignore").write_text("*.log\n")
        (tmp_path / ".codesearchignore").write_text("*.bak\n")
        (tmp_path / "main.py").write_text("x")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert rels == {"main.py"}


class TestCodesearchignore:
    """Tests for .codesearchignore (index-only excludes, gitignore syntax)."""

    def test_root_codesearchignore_respected(self, tmp_path):
        """Root .codesearchignore excludes matching files from indexing."""
        (tmp_path / ".codesearchignore").write_text("vendored.py\n*.gen.py\n")
        (tmp_path / "vendored.py").write_text("x")
        (tmp_path / "a.gen.py").write_text("y")
        (tmp_path / "main.py").write_text("z")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert rels == {"main.py"}

    def test_nested_codesearchignore_respected(self, tmp_path):
        """.codesearchignore is honored at every directory level, like .gitignore."""
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / ".codesearchignore").write_text("*.big.py\n")
        (sub / "data.big.py").write_text("x")
        (sub / "code.py").write_text("y")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "sub/data.big.py" not in rels
        assert "sub/code.py" in rels

    def test_codesearchignore_does_not_require_gitignore(self, tmp_path):
        """.codesearchignore works on its own (no .gitignore present)."""
        (tmp_path / ".codesearchignore").write_text("skip_me.py\n")
        (tmp_path / "skip_me.py").write_text("x")
        (tmp_path / "keep_me.py").write_text("y")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "skip_me.py" not in rels
        assert "keep_me.py" in rels


class TestGitInfoExclude:
    """Tests for repo-local .git/info/exclude support."""

    def test_git_info_exclude_respected(self, tmp_path):
        """Patterns in .git/info/exclude are honored (repo-local, not committed)."""
        info = tmp_path / ".git" / "info"
        info.mkdir(parents=True)
        (info / "exclude").write_text("info_ignored.py\n")
        (tmp_path / "info_ignored.py").write_text("x")
        (tmp_path / "kept.py").write_text("y")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "info_ignored.py" not in rels
        assert "kept.py" in rels


class TestIgnorePrecedence:
    """Tests for ignore precedence: negation and deeper-overrides-shallower."""

    def test_negation_reincludes_within_one_file(self, tmp_path):
        """A '!' pattern re-includes a file excluded by an earlier pattern."""
        (tmp_path / ".gitignore").write_text("gen_*.py\n!gen_keep.py\n")
        (tmp_path / "gen_a.py").write_text("x")
        (tmp_path / "gen_keep.py").write_text("y")
        (tmp_path / "main.py").write_text("z")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "gen_a.py" not in rels
        assert "gen_keep.py" in rels
        assert "main.py" in rels

    def test_deeper_negation_overrides_parent_ignore(self, tmp_path):
        """A child .gitignore '!' re-includes a file ignored by a parent pattern."""
        (tmp_path / ".gitignore").write_text("*.tmp.py\n")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / ".gitignore").write_text("!important.tmp.py\n")
        (sub / "important.tmp.py").write_text("keep")
        (sub / "other.tmp.py").write_text("drop")
        (tmp_path / "root.tmp.py").write_text("drop")

        rels = {f.rel_path for f in discover_files(tmp_path)}

        assert "root.tmp.py" not in rels  # parent rule applies at root
        assert "sub/other.tmp.py" not in rels  # parent rule still applies in subtree
        assert "sub/important.tmp.py" in rels  # child negation wins

    def test_exclude_patterns_stay_file_level(self, tmp_path):
        """exclude_patterns match at file level only (backwards compatible).

        Unlike .gitignore, the programmatic exclude_patterns must not prune
        directories, so a later "!dir/keep.py" can still re-include a child of
        an otherwise-excluded directory.
        """
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "keep.py").write_text("keep")
        (sub / "drop.py").write_text("drop")

        rels = {
            f.rel_path
            for f in discover_files(tmp_path, exclude_patterns=["sub/", "!sub/keep.py"])
        }

        assert "sub/keep.py" in rels
        assert "sub/drop.py" not in rels


class TestDiscoverScanConsistency:
    """discover_files and scan_file_metadata must agree on indexable files."""

    def test_scan_respects_nested_and_codesearchignore(self, tmp_path):
        """scan_file_metadata honors the same nested/.codesearchignore rules."""
        (tmp_path / ".codesearchignore").write_text("ignored.py\n")
        (tmp_path / "ignored.py").write_text("x")
        (tmp_path / "main.py").write_text("y")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / ".gitignore").write_text("*.gen.py\n")
        (sub / "real.py").write_text("r")
        (sub / "x.gen.py").write_text("g")

        rels = {r[0] for r in scan_file_metadata(tmp_path)}

        assert "main.py" in rels
        assert "sub/real.py" in rels
        assert "ignored.py" not in rels
        assert "sub/x.gen.py" not in rels

    def test_discover_and_scan_return_same_paths(self, tmp_path):
        """The full-index walk and the fast metadata scan select identical files."""
        (tmp_path / ".gitignore").write_text("*.log\n")
        (tmp_path / "main.py").write_text("m")
        (tmp_path / "skip.log").write_text("l")
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / ".codesearchignore").write_text("vendor_*.py\n")
        (pkg / "vendor_lib.py").write_text("v")
        (pkg / "app.py").write_text("a")

        discovered = {f.rel_path for f in discover_files(tmp_path)}
        scanned = {r[0] for r in scan_file_metadata(tmp_path)}

        assert discovered == scanned
        assert discovered == {"main.py", "pkg/app.py"}


_SAMPLE_NB = json.dumps(
    {
        "cells": [
            {"cell_type": "markdown", "source": "# Analysis"},
            {"cell_type": "code", "source": "import pandas as pd\n"},
            {"cell_type": "code", "source": "def load():\n    return pd.DataFrame()\n"},
        ],
        "nbformat": 4,
    }
)


class TestNotebookDiscovery:
    """Discovery of Jupyter notebooks (.ipynb reduced to extracted Python code)."""

    def test_ipynb_discovered_as_python_with_extracted_code(self, tmp_path):
        (tmp_path / "analysis.ipynb").write_text(_SAMPLE_NB)

        files = list(discover_files(tmp_path))

        assert len(files) == 1
        info = files[0]
        assert info.rel_path == "analysis.ipynb"
        assert info.language == "python"
        # content is the extracted code, not the raw notebook JSON
        assert "import pandas as pd" in info.content
        assert "def load():" in info.content
        assert "cell_type" not in info.content  # no JSON leaked through
        assert "# Analysis" not in info.content  # markdown cell dropped
        assert info.content_hash == hash_content(extract_notebook_source(_SAMPLE_NB))

    def test_ipynb_registered_in_extension_maps(self):
        assert ".ipynb" in settings.code_extensions
        assert EXTENSION_TO_LANGUAGE[".ipynb"] == "python"
        assert _detect_language(Path("x.ipynb")) == "python"

    def test_codeless_notebook_skipped(self, tmp_path):
        (tmp_path / "prose.ipynb").write_text(
            json.dumps({"cells": [{"cell_type": "markdown", "source": "# hi"}]})
        )
        (tmp_path / "real.py").write_text("x = 1")

        rel_paths = {f.rel_path for f in discover_files(tmp_path)}
        assert rel_paths == {"real.py"}  # code-less notebook is not indexed

    def test_malformed_notebook_skipped_not_fatal(self, tmp_path):
        (tmp_path / "broken.ipynb").write_text("{ not valid json")
        (tmp_path / "ok.py").write_text("y = 2")

        rel_paths = {f.rel_path for f in discover_files(tmp_path)}
        assert rel_paths == {"ok.py"}  # malformed notebook skipped; .py still found

    def test_read_specific_files_hash_matches_discover(self, tmp_path):
        # Both content-read paths must produce the SAME content_hash for a notebook,
        # else incremental change-detection would re-index it on every scan.
        (tmp_path / "nb.ipynb").write_text(_SAMPLE_NB)

        discovered = next(iter(discover_files(tmp_path)))
        specific = next(iter(read_specific_files(tmp_path, {"nb.ipynb"})))

        assert discovered.content_hash == specific.content_hash
        assert discovered.content == specific.content

    def test_oversized_notebook_indexed_by_its_code(self, tmp_path):
        """A notebook's raw size (large outputs) doesn't exclude it; a large
        non-notebook is still excluded by the size limit."""
        nb = json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": "import os\n",
                        "outputs": [{"output_type": "stream", "text": "X" * 5000}],
                    }
                ]
            }
        )
        (tmp_path / "big.ipynb").write_text(nb)  # raw ~5 KB, code tiny
        (tmp_path / "big.py").write_text("# pad\n" * 2000)  # raw ~12 KB

        # max_file_size_kb=1 -> 1024 bytes; both files exceed it
        files = {f.rel_path: f for f in discover_files(tmp_path, max_file_size_kb=1)}

        assert "big.ipynb" in files  # notebook exempted from the raw-size limit
        assert "import os" in files["big.ipynb"].content  # indexed by its code
        assert "big.py" not in files  # non-notebook still excluded

    def test_oversized_notebook_included_in_metadata_scan(self, tmp_path):
        """scan_file_metadata reports an output-heavy notebook, so incremental
        change-detection will not treat it as deleted."""
        nb = json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": "y = 2\n",
                        "outputs": [{"output_type": "stream", "text": "Z" * 5000}],
                    }
                ]
            }
        )
        (tmp_path / "heavy.ipynb").write_text(nb)

        scanned = {r[0] for r in scan_file_metadata(tmp_path, max_file_size_kb=1)}
        assert "heavy.ipynb" in scanned
