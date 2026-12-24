"""Security regression tests for mcp-codesearch.

Tests for:
- TOCTOU safety (symlink handling during file reads)
- Path traversal prevention
"""

import sys

import pytest

from mcp_codesearch.indexer.discovery import (
    _safe_read_file,
    discover_files,
    read_specific_files,
)


class TestTOCTOUSafety:
    """Tests for TOCTOU-safe file reading."""

    @pytest.mark.skipif(sys.platform == "win32", reason="Symlinks require admin on Windows")
    def test_symlink_not_followed_during_read(self, tmp_path):
        """Symlinks should be rejected atomically during read.

        This tests the _safe_read_file function indirectly through read_specific_files.
        """
        # Create a regular file
        regular_file = tmp_path / "regular.txt"
        regular_file.write_text("regular content")

        # Create a symlink
        symlink_file = tmp_path / "symlink.txt"
        symlink_file.symlink_to(regular_file)

        # Regular file should be readable
        content = _safe_read_file(regular_file)
        assert content == "regular content"

        # Symlink should return None (rejected)
        content = _safe_read_file(symlink_file)
        assert content is None

    def test_nonexistent_file_returns_none(self, tmp_path):
        """Non-existent files should return None without raising."""
        nonexistent = tmp_path / "does_not_exist.txt"
        content = _safe_read_file(nonexistent)
        assert content is None

    def test_readable_file_returns_content(self, tmp_path):
        """Regular readable files should return their content."""
        test_file = tmp_path / "test.py"
        test_file.write_text("print('hello')")

        content = _safe_read_file(test_file)
        assert content == "print('hello')"


class TestPathTraversal:
    """Tests for path traversal prevention."""

    def test_read_specific_files_blocks_traversal(self, tmp_path):
        """read_specific_files should block path traversal attempts."""
        # Create a project directory
        project = tmp_path / "project"
        project.mkdir()
        (project / "safe.py").write_text("print('safe')")

        # Create a "secret" file outside project
        secret = tmp_path / "secret.txt"
        secret.write_text("secret data")

        # Attempt to read files with path traversal
        attempts = {"../secret.txt", "../../etc/passwd", "sub/../../secret.txt"}
        results = list(read_specific_files(project, attempts | {"safe.py", "./sub/../safe.py"}))

        # Only safe.py should be readable, by whichever path stays inside
        assert {r.rel_path for r in results} == {"safe.py", "./sub/../safe.py"}


class TestSymlinkDirectoryHandling:
    """Tests for symlink directory handling in discovery."""

    @pytest.mark.skipif(sys.platform == "win32", reason="Symlinks require admin on Windows")
    def test_symlinked_directories_skipped(self, tmp_path):
        """Symlinked directories should be skipped to prevent loops."""
        # Create a directory structure
        project = tmp_path / "project"
        project.mkdir()
        src = project / "src"
        src.mkdir()
        (src / "main.py").write_text("print('main')")

        # Create a symlink that would cause a loop
        loop_link = project / "loop"
        loop_link.symlink_to(project)

        # Discovery should complete without infinite loop
        files = list(discover_files(project))
        paths = [f.rel_path for f in files]

        # Should find main.py but not follow the loop
        assert "src/main.py" in paths
        # Should not have duplicates from following the symlink
        assert paths.count("src/main.py") == 1
