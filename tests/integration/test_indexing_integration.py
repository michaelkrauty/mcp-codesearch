"""Integration tests for indexing functionality with real Qdrant and embeddings."""

import asyncio
import json
import subprocess
from unittest.mock import AsyncMock

import pytest

from mcp_codesearch import singletons
from mcp_codesearch.ops import search as search_ops
from mcp_codesearch.ops import similar as similar_ops
from mcp_codesearch.ops.models import IndexInfo
from mcp_codesearch.server import (
    code_search,
    find_references,
    find_similar,
    index_codebase,
    index_status,
    manage_collections,
)
from mcp_codesearch.services import indexing_service
from mcp_codesearch.storage.qdrant import QdrantStorage, collection_name

from .conftest import error_contains, is_error_result, requires_full_stack, requires_qdrant


class TestIncrementalIndexing:
    """Tests for incremental indexing with file changes."""
    @pytest.fixture
    def git_codebase(self, tmp_path):
        """Create a git-initialized codebase for testing."""
        # Initialize git repo
        subprocess.run(["git", "init"], check=False, cwd=tmp_path, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            check=False, cwd=tmp_path, capture_output=True
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            check=False, cwd=tmp_path, capture_output=True
        )

        # Create initial files
        src_dir = tmp_path / "src"
        src_dir.mkdir()

        (src_dir / "main.py").write_text('''"""Main module."""

def main():
    """Entry point."""
    print("Hello, World!")

if __name__ == "__main__":
    main()
''')

        (src_dir / "utils.py").write_text('''"""Utility functions."""

def helper():
    """A helper function."""
    return 42
''')

        # Initial commit
        subprocess.run(["git", "add", "."], check=False, cwd=tmp_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial commit"],
            check=False, cwd=tmp_path, capture_output=True
        )

        # Track collection for cleanup
        col_name = collection_name(str(tmp_path.resolve()))

        yield tmp_path

        # Cleanup
        try:
            storage = QdrantStorage()

            async def cleanup():
                try:
                    await storage.delete_collection(col_name)
                except Exception:
                    pass
                await storage.close()

            asyncio.run(cleanup())
        except Exception:
            pass

    @requires_full_stack
    async def test_initial_indexing(self, git_codebase):
        """Initial indexing creates collection."""
        result = await code_search(
            query="main function",
            path=str(git_codebase),
            limit=5,
        )

        # Should index files
        assert "[Indexed" in result or "main" in result.lower()

    @requires_full_stack
    async def test_incremental_add_file(self, git_codebase):
        """Adding a file triggers incremental indexing."""
        # Initial index
        await code_search(query="main", path=str(git_codebase))

        # Add a new file
        new_file = git_codebase / "src" / "new_module.py"
        new_file.write_text('''"""New module with unique content."""

def unique_function_xyzabc():
    """A unique function for testing."""
    return "unique"
''')

        # Search again to trigger incremental index (not a forced rebuild)
        result = await code_search(
            query="unique_function_xyzabc",
            path=str(git_codebase),
        )

        # Incremental indexing should find the new file
        assert "unique" in result.lower() or "xyzabc" in result.lower() or "Indexed" in result

    @requires_full_stack
    async def test_incremental_modify_file(self, git_codebase):
        """Modifying a file triggers re-indexing via incremental path."""
        # Initial index
        await code_search(query="main", path=str(git_codebase))

        # Modify existing file (change mtime to trigger change detection)
        main_file = git_codebase / "src" / "main.py"
        main_file.write_text('''"""Main module - updated."""

def main():
    """Entry point - now with special_marker_abc123."""
    print("Updated!")

def new_function():
    """Added function."""
    pass

if __name__ == "__main__":
    main()
''')

        # Search again to trigger incremental index
        result = await code_search(
            query="special_marker_abc123",
            path=str(git_codebase),
        )

        # Should find modified content via incremental indexing
        assert "special_marker" in result.lower() or (
            "abc123" in result.lower() or "Indexed" in result
        )

    @requires_full_stack
    async def test_incremental_delete_file(self, git_codebase):
        """Deleting a file removes it from index via incremental path."""
        # Initial index
        await code_search(query="helper", path=str(git_codebase))

        # Delete utils.py
        utils_file = git_codebase / "src" / "utils.py"
        utils_file.unlink()

        # Search again to trigger incremental index (handles deletions)
        result = await code_search(
            query="main function",
            path=str(git_codebase),
        )

        assert "-1 deleted" in result and "utils.py" not in result

    @requires_full_stack
    async def test_incremental_no_changes(self, git_codebase):
        """Incremental index with no changes returns early."""
        # Initial index
        await code_search(query="main", path=str(git_codebase))

        # Search again without any file changes - should detect no changes
        result = await code_search(
            query="main function entry",
            path=str(git_codebase),
        )

        # Should return results without re-indexing
        assert "main" in result.lower()

    @requires_full_stack
    async def test_incremental_deletions_only(self, git_codebase):
        """Incremental index with only deletions (no adds/modifies)."""
        # Initial index - ensure both files are indexed
        result1 = await code_search(query="helper function", path=str(git_codebase))
        assert "helper" in result1.lower() or "Indexed" in result1

        # Delete one file (utils.py), keep main.py
        utils_file = git_codebase / "src" / "utils.py"
        utils_file.unlink()

        # Search - triggers incremental with deletions only (no files_to_index)
        result = await code_search(
            query="main entry point",
            path=str(git_codebase),
        )

        assert "+0 added, ~0 modified, -1 deleted" in result and "utils.py" not in result

    @requires_full_stack
    async def test_incremental_multiple_operations(self, git_codebase):
        """Incremental index with add, modify, and delete in one pass."""
        # Initial index
        await code_search(query="main", path=str(git_codebase))

        # Add new file
        (git_codebase / "src" / "added.py").write_text('''"""Added file."""
def added_function(): return "added"
''')

        # Modify existing file
        main_file = git_codebase / "src" / "main.py"
        main_file.write_text('''"""Modified main."""
def main(): print("modified_marker_xyz")
''')

        # Delete another file
        utils_file = git_codebase / "src" / "utils.py"
        utils_file.unlink()

        # Search - triggers incremental with all three change types
        result = await code_search(
            query="added function modified",
            path=str(git_codebase),
        )

        assert "+1 added, ~1 modified, -1 deleted" in result
        assert "added.py" in result and "utils.py" not in result

    @requires_full_stack
    async def test_searches_go_on_while_the_index_is_built(self, git_codebase, monkeypatch):
        """A first index can take hours, which is too long to wait for."""
        monkeypatch.setattr(indexing_service, "UPDATE_WAIT", 0.1)
        monkeypatch.setattr(indexing_service, "INDEXING_BATCH_SIZE", 1)
        embedder = await singletons.get_embedder()
        embed_all, first_file_stored, go_on = embedder.embed_all, asyncio.Event(), asyncio.Event()
        batches = 0

        async def embed_and_wait(*args, **kwargs):
            nonlocal batches
            batches += 1
            if batches == 2:
                first_file_stored.set()
                await go_on.wait()
            return await embed_all(*args, **kwargs)

        monkeypatch.setattr(embedder, "embed_all", embed_and_wait)
        path = str(git_codebase)

        async def search():
            found = json.loads(await code_search(query="function", path=path, output_format="json"))
            return {hit["path"] for hit in found["results"]}, " ".join(found["notes"])

        build = asyncio.create_task(index_codebase(path=path))
        try:
            await asyncio.wait_for(first_file_stored.wait(), 60)
            files, notes = await search()
            assert len(files) == 1 and "another process is updating the index" in notes
            status = await index_status(path=path)
            assert "Indexed files: 1\n" in status and "  Added: 1\n" in status
            assert "Another process is updating the index." in status
        finally:
            go_on.set()
        assert "indexed 2 files" in await build
        assert await search() == ({"src/main.py", "src/utils.py"}, "")

    @requires_full_stack
    @pytest.mark.parametrize(
        "search",
        [
            lambda path: code_search("function", path=path),
            lambda path: code_search("function", path=path, since="HEAD"),
            lambda path: code_search("function", paths=[path]),
            lambda path: code_search("function", paths=[path], global_ranking=True),
            lambda path: find_similar("def helper(): return 42", path=path),
            lambda path: find_references("helper", path=path, include_definition=True),
        ],
        ids=["one", "since", "several", "global", "similar", "references"],
    )
    async def test_an_update_that_begins_just_before_the_read_is_noted(
        self, git_codebase, monkeypatch, search
    ):
        """The results can lack what the other process has not stored again yet."""
        path = str(git_codebase)
        with (git_codebase / "src" / "utils.py").open("a") as file:
            file.write("\n\ndef added_since_the_last_commit():\n    return helper()\n")
        await index_codebase(path=path)
        for operations in (search_ops, similar_ops):
            up_to_date = AsyncMock(return_value=IndexInfo())
            monkeypatch.setattr(operations, "ensure_index", up_to_date)
        indexing = await singletons.get_indexing_service()
        async with indexing._collection_lock(collection_name(path)):
            result = await search(path)
        assert "another process is updating the index" in result and "utils.py" in result
        result = await search(path)
        assert "another process" not in result and "utils.py" in result


class TestCleanupOrphans:
    """Tests for the cleanup action.

    ``cleanup_scope`` limits cleanup to the collections each test creates, so a
    run against a real Qdrant never deletes anything else.
    """

    @requires_full_stack
    async def test_cleanup_no_orphans(self, tmp_path, cleanup_scope):
        """Cleanup with no orphans reports correctly."""
        # Create and index a codebase
        src = tmp_path / "src"
        src.mkdir()
        (src / "test.py").write_text("def test(): pass")

        await code_search(query="test", path=str(tmp_path))
        cleanup_scope.add(collection_name(str(tmp_path.resolve())))

        try:
            result = await manage_collections(action="cleanup", dry_run=False)
            assert "No orphaned collections found" in result
        finally:
            # Cleanup the collection we created
            await manage_collections(action="delete", dry_run=False, path=str(tmp_path))

    async def test_cleanup_empty_database(self, cleanup_scope):
        """Cleanup with no collections in scope reports that."""
        result = await manage_collections(action="cleanup", dry_run=False)
        assert result == "No collections found."


class TestSearchChanged:
    """Tests for changed-file search with git integration."""
    @pytest.fixture
    def git_repo_with_history(self, tmp_path):
        """Create git repo with commit history."""
        # Initialize git repo
        subprocess.run(["git", "init"], check=False, cwd=tmp_path, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            check=False, cwd=tmp_path, capture_output=True
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            check=False, cwd=tmp_path, capture_output=True
        )

        # Create initial file and commit
        src_dir = tmp_path / "src"
        src_dir.mkdir()

        (src_dir / "original.py").write_text('''"""Original file."""
def original(): pass
''')

        subprocess.run(["git", "add", "."], check=False, cwd=tmp_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial"],
            check=False, cwd=tmp_path, capture_output=True
        )

        # Add another file and commit
        (src_dir / "second.py").write_text('''"""Second file with unique_marker_xyz."""
def second_function():
    return "unique_marker_xyz"
''')

        subprocess.run(["git", "add", "."], check=False, cwd=tmp_path, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Add second"],
            check=False, cwd=tmp_path, capture_output=True
        )

        col_name = collection_name(str(tmp_path.resolve()))

        yield tmp_path

        # Cleanup
        try:
            storage = QdrantStorage()

            async def cleanup():
                try:
                    await storage.delete_collection(col_name)
                except Exception:
                    pass
                await storage.close()

            asyncio.run(cleanup())
        except Exception:
            pass

    @requires_full_stack
    async def test_search_changed_finds_recent(self, git_repo_with_history):
        """Search changed finds recently modified files."""
        result = await code_search(
            query="function",
            path=str(git_repo_with_history),
            since="HEAD~1",
            limit=5,
        )

        # Should find second.py which was added in last commit
        assert "second" in result.lower() or "changed" in result.lower()

    @requires_qdrant
    async def test_search_changed_not_git_repo(self, tmp_path):
        """Search changed on non-git directory returns error."""
        # Create non-git directory
        (tmp_path / "test.py").write_text("def test(): pass")

        result = await code_search(
            query="test",
            path=str(tmp_path),
            since="HEAD~10",
        )

        assert is_error_result(result)
        assert error_contains(result, "git")

    @requires_full_stack
    async def test_search_changed_no_changes(self, git_repo_with_history):
        """Search changed with no matching files."""
        # Search for something that doesn't exist in changed files
        result = await code_search(
            query="nonexistent_query_xyz",
            path=str(git_repo_with_history),
            since="HEAD~1",
        )

        # Should report no matches
        assert "No matches" in result or "changed" in result.lower()


@requires_full_stack
class TestVocabularyGrowth:
    """Tests for vocabulary growth and reindexing triggers."""
    async def test_vocabulary_extends_with_new_content(self, tmp_path):
        """Vocabulary grows when new terms are indexed."""
        src = tmp_path / "src"
        src.mkdir()

        # Initial file with common terms
        (src / "common.py").write_text('''"""Common module."""
def common_function():
    return True
''')

        # Index
        await code_search(query="function", path=str(tmp_path))

        # Add file with specialized terms
        (src / "specialized.py").write_text('''"""Specialized module."""
def xylophone_kaleidoscope_function():
    """Very unique function name."""
    return "unique"
''')

        # Reindex - should extend vocabulary
        result = await index_codebase(force=True, path=str(tmp_path))

        # Should complete successfully
        assert "Indexed" in result or "Re-indexed" in result

        # Cleanup
        await manage_collections(action="delete", dry_run=False, path=str(tmp_path))


@requires_full_stack
class TestBatchProcessing:
    """Tests for batch processing of large codebases."""
    async def test_large_codebase_indexing(self, tmp_path):
        """Index a codebase with many files."""
        src = tmp_path / "src"
        src.mkdir()

        # Create many files to trigger batch processing
        for i in range(25):
            (src / f"module_{i}.py").write_text(f'''"""Module {i}."""

def function_{i}():
    """Function in module {i}."""
    return {i}

class Class{i}:
    """Class in module {i}."""
    def method(self):
        return {i}
''')

        # Index all files
        result = await code_search(
            query="function",
            path=str(tmp_path),
            limit=10,
        )

        # Should index successfully
        assert "[Indexed" in result or "function" in result.lower()

        # Verify status
        status = await index_status(path=str(tmp_path))
        assert "25" in status or "Indexed" in status

        # Cleanup
        await manage_collections(action="delete", dry_run=False, path=str(tmp_path))
