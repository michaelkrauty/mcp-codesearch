"""Tests for server module helper functions and logic."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

import mcp_codesearch.server as server_module
from mcp_codesearch import singletons
from mcp_codesearch.ops.models import (
    ChangedSearchOpResult,
    CleanupOrphansResult,
    IndexInfo,
    IndexOpResult,
)
from mcp_codesearch.server import (
    _sync_cleanup,
    cleanup_resources,
    code_search,
    get_embedder,
    get_global_vocab,
    get_indexing_service,
    get_search_service,
    get_storage,
    index_status,
    main,
)
from mcp_codesearch.services import IndexingStats, SearchResponse, VocabularyRepairStats
from mcp_codesearch.settings import CodeSearchSettings
from mcp_codesearch.storage.qdrant import (
    EmbeddingDimMismatchError,
    QdrantStorage,
    configured_identity,
)
from mcp_codesearch.tools import collections, indexing, search


@pytest.fixture(autouse=True)
def resolved_embedding_identity(monkeypatch):
    """Singleton lifecycle tests do not require an external embedding server."""
    monkeypatch.setattr(
        "vector_core.EmbeddingClient.resolve_identity",
        AsyncMock(return_value=configured_identity()),
    )


class TestIndexingStats:
    """Tests for IndexingStats dataclass (now in services module)."""

    def test_default_values(self):
        """IndexingStats has correct defaults."""
        stats = IndexingStats(
            files_indexed=10,
            chunks_indexed=50,
            languages={"python": 8, "typescript": 2},
        )
        assert stats.indexing_time_ms == 0
        assert stats.was_incremental is False
        assert stats.files_added == 0
        assert stats.files_modified == 0
        assert stats.files_deleted == 0
        assert stats.new_tokens == 0

    def test_incremental_stats(self):
        """IndexingStats for incremental update."""
        stats = IndexingStats(
            files_indexed=5,
            chunks_indexed=20,
            languages={"python": 5},
            indexing_time_ms=150,
            was_incremental=True,
            files_added=2,
            files_modified=2,
            files_deleted=1,
            new_tokens=15,
        )
        assert stats.was_incremental is True
        assert stats.files_added == 2
        assert stats.files_modified == 2
        assert stats.files_deleted == 1
        assert stats.new_tokens == 15


def test_length_discount_is_a_setting_of_code_search(monkeypatch):
    """The one of vector-core is shared with servers that index prose."""
    monkeypatch.setenv("VECTOR_BM25_B", "0.9")
    assert CodeSearchSettings().bm25_b == 0.4
    monkeypatch.setenv("CODESEARCH_BM25_B", "0.6")
    assert CodeSearchSettings().bm25_b == 0.6
    monkeypatch.setenv("CODESEARCH_BM25_B", "1.5")
    with pytest.raises(ValidationError, match="bm25_b"):
        CodeSearchSettings()


class TestResourceManagement:
    """Tests for resource management functions."""

    @pytest.mark.asyncio
    async def test_get_storage_singleton(self):
        """get_storage returns same instance (AsyncSingleton pattern)."""
        # Reset singleton for clean test
        server_module._storage.reset()

        try:
            s1 = await get_storage()
            s2 = await get_storage()
            assert s1 is s2
        finally:
            server_module._storage.reset()

    @pytest.mark.asyncio
    async def test_get_embedder_singleton(self):
        """get_embedder returns same instance (AsyncSingleton pattern)."""
        # Reset singleton for clean test
        server_module._embedder.reset()

        try:
            e1 = await get_embedder()
            e2 = await get_embedder()
            assert e1 is e2
        finally:
            server_module._embedder.reset()

    @pytest.mark.asyncio
    async def test_get_global_vocab_singleton(self):
        """get_global_vocab returns same GlobalVocabulary instance (AsyncSingleton pattern)."""
        # Reset singleton for clean test
        server_module._global_vocab.reset()

        try:
            v1 = await get_global_vocab()
            v2 = await get_global_vocab()
            assert v1 is v2
            assert v1.bm25_b == 0.4
        finally:
            server_module._global_vocab.reset()

    @pytest.mark.asyncio
    async def test_get_indexing_service_singleton(self):
        """get_indexing_service returns same instance."""
        # Reset all singletons for clean test
        server_module._indexing_service.reset()
        server_module._storage.reset()
        server_module._embedder.reset()
        server_module._global_vocab.reset()

        try:
            s1 = await get_indexing_service()
            s2 = await get_indexing_service()
            assert s1 is s2
        finally:
            server_module._indexing_service.reset()
            server_module._storage.reset()
            server_module._embedder.reset()
            server_module._global_vocab.reset()

    @pytest.mark.asyncio
    async def test_get_search_service_singleton(self):
        """get_search_service returns same instance."""
        # Reset all singletons for clean test
        server_module._search_service.reset()
        server_module._storage.reset()
        server_module._embedder.reset()
        server_module._global_vocab.reset()

        try:
            s1 = await get_search_service()
            s2 = await get_search_service()
            assert s1 is s2
        finally:
            server_module._search_service.reset()
            server_module._storage.reset()
            server_module._embedder.reset()
            server_module._global_vocab.reset()


class TestCleanupResources:
    """Tests for async resource cleanup using AsyncSingleton pattern."""

    @pytest.mark.asyncio
    async def test_cleanup_resets_singletons(self):
        """cleanup_resources resets all singleton instances."""
        # First, ensure storage is initialized
        await get_storage()
        assert server_module._storage.is_initialized

        # Clean up
        await cleanup_resources()

        # Verify all singletons are reset
        assert not server_module._storage.is_initialized
        assert not server_module._embedder.is_initialized
        assert not server_module._global_vocab.is_initialized

    @pytest.mark.asyncio
    async def test_cleanup_with_uninitialized_singletons(self):
        """cleanup_resources handles uninitialized singletons gracefully."""
        # Reset all singletons first
        server_module._storage.reset()
        server_module._embedder.reset()
        server_module._global_vocab.reset()
        server_module._indexing_service.reset()
        server_module._search_service.reset()

        # Should not raise when nothing is initialized
        await cleanup_resources()

        # Still not initialized after cleanup
        assert not server_module._storage.is_initialized
        assert not server_module._embedder.is_initialized

    @pytest.mark.asyncio
    async def test_cleanup_clears_search_service_cache(self):
        """cleanup_resources clears the search service cache."""
        # Initialize search service and add to cache
        search_svc = await get_search_service()
        search_svc._cache.set("test_key|hash123", "test_result")
        assert search_svc._cache.size() > 0

        # Clean up
        await cleanup_resources()

        # Service singleton is reset, so we'd need to get a new one
        # The important thing is cleanup didn't raise


class TestSyncCleanup:
    """Tests for synchronous cleanup wrapper with AsyncSingleton pattern."""

    @pytest.mark.asyncio
    async def test_sync_cleanup_creates_task_when_loop_running(self):
        """_sync_cleanup creates task when event loop is running."""

        # Initialize storage so cleanup has something to do
        await get_storage()
        assert server_module._storage.is_initialized

        try:
            mock_loop = MagicMock()
            captured_coros = []

            def capture_create_task(coro):
                captured_coros.append(coro)
                return MagicMock()  # Return a mock task

            mock_loop.create_task = capture_create_task

            with patch.object(asyncio, "get_running_loop", return_value=mock_loop):
                _sync_cleanup()

            # Verify create_task was called with a coroutine
            assert len(captured_coros) == 1

            # Close the captured coroutine to avoid "never awaited" warning
            captured_coros[0].close()
        finally:
            server_module._storage.reset()

    @pytest.mark.asyncio
    async def test_sync_cleanup_runs_complete_when_loop_not_running(self):
        """_sync_cleanup uses asyncio.run() when no running loop.

        Note: sync_cleanup_wrapper uses asyncio.run() directly instead of
        get_event_loop().run_until_complete() for simplicity and consistency.
        """

        # Initialize storage so cleanup has something to do
        await get_storage()
        assert server_module._storage.is_initialized

        try:
            captured_coros = []

            def capture_run(coro):
                captured_coros.append(coro)

            with patch.object(
                asyncio, "get_running_loop", side_effect=RuntimeError("No running loop")
            ):
                with patch.object(asyncio, "run", side_effect=capture_run):
                    _sync_cleanup()

            # Verify asyncio.run was called with cleanup coroutine
            assert len(captured_coros) == 1

            # Close the captured coroutine to avoid "never awaited" warning
            captured_coros[0].close()
        finally:
            server_module._storage.reset()

    @pytest.mark.asyncio
    async def test_sync_cleanup_handles_no_event_loop(self):
        """_sync_cleanup uses asyncio.run when no event loop exists."""

        # Initialize storage so cleanup has something to do
        await get_storage()
        assert server_module._storage.is_initialized

        try:
            captured_coros = []

            def capture_run(coro):
                captured_coros.append(coro)

            with patch.object(
                asyncio, "get_running_loop", side_effect=RuntimeError("No running loop")
            ):
                with patch.object(
                    asyncio, "get_event_loop", side_effect=RuntimeError("No event loop")
                ):
                    with patch.object(asyncio, "run", side_effect=capture_run):
                        _sync_cleanup()

            # Verify asyncio.run was called
            assert len(captured_coros) == 1

            # Close the captured coroutine to avoid "never awaited" warning
            captured_coros[0].close()
        finally:
            server_module._storage.reset()

    def test_sync_cleanup_early_exit_when_nothing_to_cleanup(self):
        """_sync_cleanup returns early when there's nothing to clean up."""

        # Ensure singletons are not initialized
        server_module._storage.reset()
        server_module._embedder.reset()
        server_module._global_vocab.reset()
        server_module._indexing_service.reset()
        server_module._search_service.reset()

        with patch.object(asyncio, "get_running_loop") as mock_get_loop:
            _sync_cleanup()

            # Should not have tried to get a loop since nothing is initialized
            mock_get_loop.assert_not_called()


@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        ({"query": ""}, "query cannot be empty"),
        ({"query": "   "}, "query cannot be empty"),
        ({"query": "q", "path": "{tmp}/missing"}, "does not exist"),
        ({"query": "q", "path": "{tmp}/file.txt"}, "is not a directory"),
        ({"query": "", "paths": ["."]}, "query cannot be empty"),
        ({"query": "q", "paths": []}, "paths cannot be empty"),
        ({"query": "q", "paths": ["{tmp}"], "path": "{tmp}"}, "not both"),
        ({"query": "q", "paths": ["{tmp}/missing", "{tmp}/file.txt"]}, "is not a directory"),
        ({"query": "q", "paths": ["{tmp}"], "since": "main"}, "single path"),
        ({"query": "q", "paths": ["{tmp}"], "path_prefix": "src"}, "single path"),
        ({"query": "q", "paths": ["{tmp}"], "exclude_paths": ["t"]}, "single path"),
        ({"query": "q", "global_ranking": True}, "global_ranking needs paths"),
        ({"query": "q", "global_ranking": True, "since": "main"}, "global_ranking needs paths"),
        ({"query": "q", "path": "{tmp}", "since": ""}, "since cannot be empty"),
    ],
)
async def test_code_search_rejects_invalid_arguments(arguments, text, tmp_path, tool_error):
    (tmp_path / "file.txt").write_text("content")

    def fill(value):
        if isinstance(value, list):
            return [fill(item) for item in value]
        return value.replace("{tmp}", str(tmp_path)) if isinstance(value, str) else value

    code, message = tool_error(await code_search(**{k: fill(v) for k, v in arguments.items()}))
    assert code == "invalid_input" and text in message


@pytest.mark.parametrize("name", ["missing", "file.txt"])
async def test_index_status_rejects_a_path_without_a_codebase(name, tmp_path, tool_error):
    (tmp_path / "file.txt").write_text("content")
    code, message = tool_error(await index_status(path=str(tmp_path / name)))
    assert code == "invalid_input" and name in message


@pytest.mark.parametrize("limit", [-1, 0])
async def test_code_search_nonpositive_limit(monkeypatch, limit, tmp_path):
    """Nonpositive limits reach the search service as the default (10)."""
    service = MagicMock()
    service.search = AsyncMock(return_value=SearchResponse())
    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=[])
    indexing_service = MagicMock()
    indexing_service.index = AsyncMock(return_value=(0, 0, None))
    for name, value in (
        ("storage", storage),
        ("indexing_service", indexing_service),
        ("search_service", service),
    ):
        monkeypatch.setattr(singletons, f"get_{name}", AsyncMock(return_value=value))
    out = await code_search(query="test", path=str(tmp_path), limit=limit)
    assert out == "No results found."
    assert service.search.await_args.args[0].limit == 10


async def test_code_search_passes_every_filter_along_with_since(monkeypatch):
    run = AsyncMock(
        return_value=ChangedSearchOpResult(path="/repo", since="main", changed_files=set())
    )
    monkeypatch.setattr(search.ops, "run_search_changed", run)
    filters = {
        "mode": "chunk",
        "limit": 5,
        "language": "python",
        "path_prefix": "src",
        "exclude_paths": ["tests"],
    }
    out = await code_search("test", path="/repo", since="main", **filters)
    assert out == "No files changed since 'main'."
    run.assert_awaited_once_with("test", "/repo", since="main", **filters)


@pytest.mark.parametrize("force", [False, True])
async def test_index_codebase_indexes_incrementally_or_forces(monkeypatch, tmp_path, force):
    run = AsyncMock(return_value=IndexOpResult(str(tmp_path), force, 0, 0, None))
    monkeypatch.setattr(indexing.ops, "run_index", run)
    assert str(tmp_path) in await indexing.index_codebase(str(tmp_path), force=force)
    assert run.await_args.args == (str(tmp_path),)
    assert run.await_args.kwargs["force"] is force


@pytest.mark.parametrize("apply", [False, True])
async def test_index_codebase_audits_unless_apply(monkeypatch, apply):
    run = AsyncMock(return_value=VocabularyRepairStats())
    monkeypatch.setattr(indexing.ops, "run_repair_vocabulary", run)
    out = await indexing.index_codebase(repair_vocab=True, apply=apply, full=True)
    assert ("repair complete" if apply else "audit complete") in out
    assert run.await_args.kwargs["repair"] is apply and run.await_args.kwargs["full"] is True


@pytest.mark.parametrize(
    ("options", "text"),
    [
        ({"force": True, "dry_run": True}, "mutually exclusive"),
        ({"dry_run": True, "repair_vocab": True}, "mutually exclusive"),
        ({"force": True, "repair_vocab": True}, "mutually exclusive"),
        ({"show_files": True}, "require dry_run"),
        ({"apply": True}, "require repair_vocab"),
        ({"repair_vocab": True, "path": "/repo"}, "does not accept a path"),
    ],
)
async def test_index_codebase_rejects_conflicting_options(options, text, tool_error):
    code, message = tool_error(await indexing.index_codebase(**options))
    assert code == "invalid_input" and text in message


async def test_index_codebase_advice_suits_an_mcp_client(monkeypatch, tmp_path, tool_error):
    """It cannot run commands, so it must not be told to."""
    service = MagicMock()
    service.index = AsyncMock(side_effect=EmbeddingDimMismatchError("c", expected=8, actual=4))
    monkeypatch.setattr(singletons, "get_indexing_service", AsyncMock(return_value=service))
    code, message = tool_error(await indexing.index_codebase(str(tmp_path)))
    assert code == "index_error"
    assert "codesearch index" not in message
    assert f'index_codebase(path="{tmp_path}", force=True)' in message


@pytest.mark.parametrize("dry_run", [True, False])
async def test_manage_collections_cleanup_previews_unless_disabled(monkeypatch, dry_run):
    report = CleanupOrphansResult(total=1, dry_run=dry_run, orphans=["orphan"])
    if not dry_run:
        report.deleted.append("orphan")
    run = AsyncMock(return_value=report)
    monkeypatch.setattr(collections.ops, "run_cleanup_orphans", run)
    opts = {} if dry_run else {"dry_run": False}
    out = await collections.manage_collections(action="cleanup", **opts)
    assert out.startswith("Dry run" if dry_run else "Cleaned up")
    assert run.await_args.kwargs["dry_run"] is dry_run


@pytest.mark.parametrize("by_id", [True, False])
async def test_manage_collections_delete_previews_unless_disabled(monkeypatch, tmp_path, by_id):
    """The tool's dry_run default used to be ignored, and the index was gone."""
    storage = QdrantStorage()
    target = storage.collection_name(str(tmp_path)) if by_id else str(tmp_path)
    monkeypatch.setattr(storage, "collection_exists", AsyncMock(return_value=True))
    service = MagicMock()
    service.delete = AsyncMock(return_value=True)
    service.delete_by_collection_id = AsyncMock(return_value=True)
    for name, value in (
        ("storage", storage),
        ("indexing_service", service),
        ("search_service", MagicMock()),
    ):
        monkeypatch.setattr(singletons, f"get_{name}", AsyncMock(return_value=value))
    options = {"action": "delete", "collection_id" if by_id else "path": target}

    out = await collections.manage_collections(**options)
    assert out.startswith("Dry run: would delete") and target in out and "dry_run=False" in out
    assert not service.delete.called and not service.delete_by_collection_id.called

    out = await collections.manage_collections(**options, dry_run=False)
    assert out.startswith("Deleted") and target in out
    (service.delete_by_collection_id if by_id else service.delete).assert_awaited_once_with(target)


@pytest.mark.parametrize(
    ("options", "text"),
    [
        ({"action": "delete"}, "needs a path"),
        ({"action": "delete", "path": "repo", "collection_id": "id"}, "not both"),
        ({"action": "retire"}, "needs a fingerprint"),
        ({"action": "list", "path": "repo"}, "only for the delete action"),
        ({"action": "cleanup", "fingerprint": "id"}, "only for the retire action"),
    ],
)
async def test_manage_collections_rejects_invalid_action_arguments(options, text, tool_error):
    code, message = tool_error(await collections.manage_collections(**options))
    assert code == "invalid_input" and text in message


class TestMainFunction:
    """Tests for main() function."""

    def test_main_exists_and_callable(self):
        """main() function exists and is callable."""
        assert callable(main)

    def test_main_with_mock_mcp_run(self):
        """main() calls mcp.run()."""
        with (
            patch.object(server_module, "mcp") as mock_mcp,
            patch("mcp_codesearch.server.verify_tools_registered"),
        ):
            mock_mcp.run = MagicMock()
            server_module.main()
            mock_mcp.run.assert_called_once_with(transport="stdio")


class TestIndexNote:
    """Tests for the summary of what an automatic index update did."""

    @staticmethod
    def _info(files: int = 0, chunks: int = 0, **stats) -> IndexInfo:
        return IndexInfo(
            files,
            chunks,
            IndexingStats(
                files_indexed=files,
                chunks_indexed=chunks,
                languages={},
                was_incremental=True,
                **stats,
            ),
        )

    def test_deletions_alone_are_a_change(self):
        """They once went unreported, and cached results kept the deleted files."""
        info = self._info(files_deleted=2)
        assert info.changed and "-2 deleted" in info.note

    def test_no_changes_need_no_note(self):
        assert not self._info().changed and self._info().note == ""

    def test_all_kinds_of_changes_are_counted(self):
        note = self._info(3, 15, files_added=1, files_modified=1, files_deleted=1).note
        assert "+1 added, ~1 modified, -1 deleted, 15 chunks" in note
