"""Unit tests for the transport-neutral operations layer (``mcp_codesearch.ops``).

Backends are injected through :class:`Deps`, so no Qdrant or embedding service runs.
"""

from __future__ import annotations

import functools
import os
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from vector_core import EmbeddingServiceError
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_codesearch.cli import build_parser, route_argv
from mcp_codesearch.indexer.chunker import chunk_file
from mcp_codesearch.ops import collections as ops_collections
from mcp_codesearch.ops import indexing as ops_indexing
from mcp_codesearch.ops import search as ops_search
from mcp_codesearch.ops import similar as ops_similar
from mcp_codesearch.ops._common import (
    Deps,
    prefix_in,
    resolve_language,
    resolve_root,
    resolve_scope,
)
from mcp_codesearch.ops.models import ChangedSearchOpResult, IndexInfo, OpError, Scope
from mcp_codesearch.search import query as query_module
from mcp_codesearch.services.indexing_service import (
    UPDATE_WAIT,
    ConsistentReadSnapshot,
    IndexBusyError,
    IndexingStats,
    VocabularyRepairStats,
)
from mcp_codesearch.services.search_service import SearchQuery, SearchResponse, SearchService
from mcp_codesearch.settings import settings
from mcp_codesearch.storage.qdrant import (
    EmbeddingDeploymentMismatchError,
    EmbeddingDimMismatchError,
    EmbeddingModelMismatchError,
    QdrantStorage,
    SearchResult,
    VocabularyMismatchError,
)

FINGERPRINT = "a" * 64
COLLECTION_ID = f"csg_{FINGERPRINT}_{'b' * 12}"


def _result(path: str = "a.py", score: float = 0.5, **kwargs: object) -> SearchResult:
    fields: dict[str, object] = {
        "point_type": "chunk",
        "language": "python",
        "chunk_type": "function",
        "name": "f",
        "start_line": 1,
        "end_line": 3,
        "content": "def f(): pass",
    }
    fields.update(kwargs)
    return SearchResult(path=path, score=score, **fields)  # type: ignore[arg-type]


def _stats(**kwargs: object) -> IndexingStats:
    fields: dict[str, object] = {
        "files_indexed": 2,
        "chunks_indexed": 5,
        "languages": {"python": 2},
        "indexing_time_ms": 7,
    }
    fields.update(kwargs)
    return IndexingStats(**fields)  # type: ignore[arg-type]


def _indexing(index_result: tuple = (0, 0, None)) -> MagicMock:
    @asynccontextmanager
    async def consistent_read(_collections=None, prepare=None):
        yield ConsistentReadSnapshot(0, prepare() if prepare else None)

    svc = MagicMock()
    svc.consistent_read = consistent_read
    svc.index = AsyncMock(return_value=index_result)
    return svc


def _storage(*indexed: object) -> MagicMock:
    """Storage that holds an index for each of these codebase roots."""
    storage = MagicMock()
    storage.collection_name = str
    storage.list_collections = AsyncMock(return_value=[str(root) for root in indexed])
    storage._ensure_text_indexes = AsyncMock(return_value=True)
    return storage


def _deps(**overrides: object) -> Deps:
    """Deps whose every provider is a mock; override pieces per test."""
    storage = overrides.pop("storage", _storage())
    embedder = overrides.pop("embedder", MagicMock())
    vocab = overrides.pop("vocab", MagicMock())
    indexing = overrides.pop("indexing", _indexing())
    search = overrides.pop("search", MagicMock())
    return Deps(
        get_storage=AsyncMock(return_value=storage),
        get_embedder=AsyncMock(return_value=embedder),
        get_global_vocab=AsyncMock(return_value=vocab),
        get_indexing_service=AsyncMock(return_value=indexing),
        get_search_service=AsyncMock(return_value=search),
        **overrides,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


def test_op_error_exit_codes_and_mcp_text():
    assert OpError("bad", "invalid_input").exit_code == 2
    assert OpError("down", "qdrant_error").exit_code == 1
    assert OpError("x").mcp_message == "x"
    assert OpError("x", mcp_message="X").mcp_message == "X"


def test_index_info_note_and_changed():
    assert IndexInfo().note == "" and not IndexInfo().changed
    full = IndexInfo(2, 5, _stats())
    assert full.changed
    assert full.note == "indexed 2 files, 5 chunks (python: 2) in 7ms"
    incremental = IndexInfo(0, 0, _stats(was_incremental=True, files_deleted=1))
    assert incremental.changed
    assert incremental.note.startswith("updated index: +0 added, ~0 modified, -1 deleted")


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "error",
    [
        EmbeddingDimMismatchError("c", expected=8, actual=4),
        EmbeddingModelMismatchError("c", expected="new", actual="old"),
        EmbeddingDeploymentMismatchError("c", expected="new", actual="old"),
        VocabularyMismatchError("c"),
    ],
)
async def test_unusable_index_says_how_to_rebuild_it(error, tmp_path):
    """Each frontend names its own way: an MCP client cannot run a command."""
    root = tmp_path / "my repo"
    root.mkdir()
    indexing = _indexing()
    indexing.index.side_effect = error
    for run in (ops_indexing.ensure_index, ops_indexing.run_index):
        with pytest.raises(OpError) as exc:
            await run(str(root), deps=_deps(indexing=indexing))
        assert exc.value.code == "index_error" and str(error) in exc.value.message
        command = f"codesearch index --force -p '{root}'"
        assert exc.value.message.endswith(command)
        assert "codesearch index" not in exc.value.mcp_message
        assert f'index_codebase(path="{root}", force=True)' in exc.value.mcp_message
    # Ensure the recovery command parses cleanly through the CLI.
    parsed = build_parser().parse_args(route_argv(["index", "--force", "-p", str(root)]))
    assert (parsed.command, parsed.force, parsed.path) == ("index", True, str(root))


async def test_only_a_search_gives_up_early_on_the_embedding_service(tmp_path, monkeypatch):
    """vector-core retries documents for ten minutes, which suits an indexing command."""
    monkeypatch.setattr(type(settings), "embedding_query_retry_timeout_seconds", 5.0, raising=False)
    indexing = _indexing()
    await ops_indexing.ensure_index(str(tmp_path), _deps(indexing=indexing))
    assert indexing.index.await_args.kwargs["retry_timeout"] == 5.0
    await ops_indexing.run_index(str(tmp_path), deps=_deps(indexing=indexing))
    assert "retry_timeout" not in indexing.index.await_args.kwargs


async def test_search_uses_an_index_that_another_process_is_updating(tmp_path):
    indexing, storage = _indexing(), _storage()
    indexing.index.side_effect = IndexBusyError("busy")
    storage.collection_exists = AsyncMock(return_value=True)
    deps = _deps(indexing=indexing, storage=storage)
    info = await ops_indexing.ensure_index(str(tmp_path), deps)
    assert indexing.index.await_args.kwargs["lock_timeout"] == UPDATE_WAIT
    assert not info.changed and info.note.startswith("another process is updating the index")

    storage.collection_exists.return_value = False
    with pytest.raises(OpError, match="has just begun to index") as exc:
        await ops_indexing.ensure_index(str(tmp_path), deps)
    assert exc.value.code == "conflict"


async def test_index_command_says_that_it_waits_for_another_process(tmp_path, caplog):
    indexing = _indexing()
    indexing.index.side_effect = [IndexBusyError("busy"), (2, 5, _stats())]
    result = await ops_indexing.run_index(str(tmp_path), deps=_deps(indexing=indexing))
    assert result.files_indexed == 2
    assert f"Another process is updating the index of {tmp_path}. Waiting for it." in caplog.text
    assert "lock_timeout" not in indexing.index.await_args.kwargs


async def test_backend_failures_reach_the_frontend_unchanged(tmp_path):
    """as_op_error() describes them there, for every operation alike."""
    indexing = _indexing()
    for error in (QdrantConnectionError("refused"), EmbeddingServiceError("down")):
        indexing.index.side_effect = error
        with pytest.raises(type(error)):
            await ops_indexing.run_index(str(tmp_path), force=True, deps=_deps(indexing=indexing))


async def test_run_index_incremental_and_force(tmp_path):
    search = MagicMock()
    indexing = _indexing((0, 0, None))
    result = await ops_indexing.run_index(
        str(tmp_path), deps=_deps(indexing=indexing, search=search)
    )
    assert (result.force, result.files_indexed) == (False, 0)
    indexing.index.assert_awaited_once_with(str(tmp_path), force=False, lock_timeout=UPDATE_WAIT)
    search.invalidate_cache.assert_not_called()

    indexing.index = AsyncMock(return_value=(2, 5, _stats()))
    result = await ops_indexing.run_index(
        str(tmp_path), force=True, deps=_deps(indexing=indexing, search=search)
    )
    indexing.index.assert_awaited_once_with(str(tmp_path), force=True, lock_timeout=UPDATE_WAIT)
    search.invalidate_cache.assert_called_once_with(str(tmp_path))
    assert (result.force, result.files_indexed, result.chunks_indexed) == (True, 2, 5)


async def test_run_index_rejects_missing_path(tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_indexing.run_index(str(tmp_path / "missing"), deps=_deps())
    assert exc.value.code == "invalid_input"
    assert exc.value.message.startswith("path does not exist: ")


@pytest.mark.parametrize("repair", [False, True])
async def test_run_repair_vocabulary_full_delegates_without_enabling_repair(repair):
    indexing = _indexing()
    report = VocabularyRepairStats()
    indexing.repair_vocabulary = AsyncMock(return_value=report)
    result = await ops_indexing.run_repair_vocabulary(
        repair=repair, full=True, deps=_deps(indexing=indexing)
    )
    assert result is report
    indexing.repair_vocabulary.assert_awaited_once_with(repair=repair, full=True)


async def test_run_preview_index_groups_by_language(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 2\n")
    (tmp_path / "c.rs").write_text("fn main() {}\n")
    result = await ops_indexing.run_preview_index(str(tmp_path))
    assert result.total_files == 3
    assert sorted(result.files_by_language["python"]) == ["a.py", "b.py"]
    assert result.all_files == ["a.py", "b.py", "c.rs"]


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("query", ["", "   ", '""', '" "'])
async def test_code_search_rejects_empty_query(query, tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_search.run_code_search(query, str(tmp_path), deps=_deps())
    assert exc.value.code == "invalid_input"
    assert exc.value.message.startswith("the query cannot be empty.")


async def test_code_search_returns_structured_results(tmp_path):
    hits = [_result("a.py"), _result("b.py")]
    search = MagicMock()
    search.search = AsyncMock(
        return_value=SearchResponse(
            results=hits, truncated=True, warning="W", inferred_language="typescript"
        )
    )
    indexing = _indexing((2, 5, _stats()))
    result = await ops_search.run_code_search(
        "useEffect hook", str(tmp_path), deps=_deps(search=search, indexing=indexing)
    )
    assert result.results == hits and result.truncated and result.warning == "W"
    assert result.path == str(tmp_path) and result.prefix == ""
    assert result.index.changed and result.inferred_language == "typescript"
    search.invalidate_cache.assert_called_once_with(str(tmp_path))
    assert search.search.await_args.kwargs["skip_cache"] is True


async def test_code_search_uses_cache_by_default_when_unchanged(tmp_path):
    search = MagicMock()
    search.search = AsyncMock(return_value=SearchResponse())
    result = await ops_search.run_code_search(
        "q", str(tmp_path), language="go", deps=_deps(search=search)
    )
    assert search.search.await_args.kwargs["skip_cache"] is False
    assert result.inferred_language is None


async def test_search_multiple_validation(tmp_path):
    with pytest.raises(OpError, match="paths cannot be empty"):
        await ops_search.run_search_multiple("q", [], deps=_deps())
    missing = [str(tmp_path / "nope"), str(tmp_path), str(tmp_path / "neither")]
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_multiple("q", missing, deps=_untouchable_deps())
    assert exc.value.code == "invalid_input"
    assert "nope" in exc.value.message and "neither" in exc.value.message


def _index_that_fails_for(*broken: object) -> MagicMock:
    async def index(path, **_options):
        if path in map(str, broken):
            raise QdrantConnectionError("offline")
        return 0, 0, None

    indexing = _indexing()
    indexing.index = index
    return indexing


async def test_search_multiple_grouped_isolates_failures(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    search = MagicMock()
    search.search = AsyncMock(return_value=SearchResponse(results=[_result()], truncated=True))
    result = await ops_search.run_search_multiple(
        "q",
        [str(good), str(bad)],
        deps=_deps(search=search, indexing=_index_that_fails_for(bad)),
    )
    assert not result.global_ranking and result.truncated
    ok, failed = result.sections
    assert ok.error is None and len(ok.results) == 1
    assert failed.error is not None and failed.error.code == "qdrant_error"
    assert result.failed == [(str(bad), failed.error)]


@pytest.mark.parametrize("global_ranking", [False, True])
async def test_search_multiple_fails_if_every_codebase_does(tmp_path, global_ranking):
    paths = [tmp_path / name for name in "ab"]
    for path in paths:
        path.mkdir()
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_multiple(
            "q",
            [str(path) for path in paths],
            global_ranking=global_ranking,
            deps=_deps(indexing=_index_that_fails_for(*paths)),
        )
    assert exc.value.code == "qdrant_error"
    assert all(f"{path}: Qdrant is unavailable" in exc.value.message for path in paths)


def _embedder(error: Exception | None = None) -> MagicMock:
    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(return_value=[0.1], side_effect=error)
    return embedder


async def test_search_multiple_global_fuses_and_reports_failures(tmp_path, monkeypatch):
    a, b, c = (tmp_path / n for n in "abc")
    for d in (a, b, c):
        d.mkdir()

    async def search_codebase(**kwargs):
        name = "a.py" if kwargs["codebase_path"] == str(a) else "b.py"
        return [_result(name), _result(f"more_{name}")][: kwargs["limit"]]

    monkeypatch.setattr(query_module, "search_codebase", search_codebase)
    run = functools.partial(
        ops_search.run_search_multiple,
        "q",
        [str(a), str(b), str(c)],
        global_ranking=True,
        deps=_deps(embedder=_embedder(), indexing=_index_that_fails_for(c)),
    )
    result = await run()
    assert result.global_ranking and not result.truncated
    assert [h.rank for h in result.hits] == [1, 2, 3, 4]
    assert {h.result.path for h in result.hits[:2]} == {"a.py", "b.py"}
    assert {h.root for h in result.hits} == {str(a), str(b)}
    assert [(source, error.code) for source, error in result.failed] == [(str(c), "qdrant_error")]
    capped = await run(limit=3)
    assert len(capped.hits) == 3 and capped.truncated


async def test_search_multiple_keeps_internal_detail_from_mcp(tmp_path, monkeypatch, caplog):
    other = tmp_path / "other"
    other.mkdir()

    async def search_codebase(**kwargs):
        if kwargs["codebase_path"] == str(other):
            raise RuntimeError("secret detail")
        return [_result()]

    monkeypatch.setattr(query_module, "search_codebase", search_codebase)
    result = await ops_search.run_search_multiple(
        "q", [str(tmp_path), str(other)], global_ranking=True, deps=_deps(embedder=_embedder())
    )
    ((_source, error),) = result.failed
    assert "secret detail" in error.message and "secret detail" in caplog.text
    assert "secret detail" not in error.mcp_message


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def git_repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "old.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


async def test_search_changed_no_changes(git_repo):
    result = await ops_search.run_search_changed("q", str(git_repo), since="HEAD", deps=_deps())
    assert result.changed_files == set() and result.results == []


async def test_search_changed_filters_to_changed_files(git_repo, monkeypatch):
    (git_repo / "new.py").write_text("y = 2\n")
    search_codebase = AsyncMock(return_value=[_result("old.py"), _result("new.py")])
    monkeypatch.setattr(query_module, "search_codebase", search_codebase)
    result = await ops_search.run_search_changed(
        "q", str(git_repo), since="HEAD", deps=_deps(embedder=_embedder())
    )
    assert result.changed_files == {"new.py"}
    assert [r.path for r in result.results] == ["new.py"]
    assert search_codebase.await_args.kwargs["restrict_paths"] == ["new.py"]
    assert result.pushdown and not result.post_filtered


@pytest.mark.parametrize(
    ("query", "options", "expected"),
    [
        ("q", {}, ["app/a.py", "app/b_gen.py", "lib/c.rs", "myapp/d.py"]),
        ("q", {"path_prefix": "app"}, ["app/a.py", "app/b_gen.py"]),
        ("q", {"path_prefix": "./app/", "exclude_paths": ["_gen"]}, ["app/a.py"]),
        ("q path:app", {}, ["app/a.py", "app/b_gen.py", "myapp/d.py"]),
        ("q -path:app", {}, ["lib/c.rs"]),
        ("q file:*.rs", {}, ["lib/c.rs"]),
    ],
)
async def test_search_changed_honors_every_filter(query, options, expected, git_repo, monkeypatch):
    """Path filters select among the changed files, before any candidate is retrieved."""
    for name in ("app/a.py", "app/b_gen.py", "lib/c.rs", "myapp/d.py"):
        (git_repo / name).parent.mkdir(exist_ok=True)
        (git_repo / name).write_text("z = 1\n")
    search_codebase = AsyncMock(return_value=[_result(name) for name in expected])
    monkeypatch.setattr(query_module, "search_codebase", search_codebase)
    result = await ops_search.run_search_changed(
        query,
        str(git_repo),
        since="main",
        mode="chunk",
        language="python",
        **options,
        deps=_deps(embedder=_embedder()),
    )
    passed = search_codebase.await_args.kwargs
    assert passed["restrict_paths"] == expected
    assert (passed["mode"], passed["language"]) == ("chunk", "python")
    assert result.searched_files == len(expected) and len(result.changed_files) == 4
    assert not result.post_filtered


async def test_search_changed_says_when_filters_admit_nothing(git_repo):
    (git_repo / "new.py").write_text("y = 2\n")
    result = await ops_search.run_search_changed(
        "q", str(git_repo), since="main", path_prefix="docs", deps=_deps()
    )
    assert result.results == [] and result.searched_files == 0
    message = ops_search.changed_no_match_message(result, "HINT")
    assert message == "None of the 1 files changed since 'main' match the path filters."


async def test_search_changed_error_codes(git_repo, tmp_path_factory):
    for since in ("a..b", " "):
        with pytest.raises(OpError) as exc:
            await ops_search.run_search_changed("q", str(git_repo), since=since, deps=_deps())
        assert exc.value.code == "invalid_input"
    not_git = tmp_path_factory.mktemp("plain")
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_changed("q", str(not_git), since="HEAD", deps=_deps())
    assert exc.value.code == "git_error"


def test_changed_no_match_message_variants():
    result = ChangedSearchOpResult(path="/r", since="main", changed_files=set(), candidates=4)
    message = functools.partial(ops_search.changed_no_match_message, result, "HINT")
    assert message() == "No files changed since 'main'."
    result.changed_files, result.searched_files = {"a.py"}, 1
    assert message() == (
        "No matches in the 1 files changed since 'main'. Try a broader query, a different "
        "time range, or HINT if the index may be stale."
    )
    result.post_filtered = True
    assert "scope: filters" in message() and "top 4 search results" in message()
    result.pushdown = False
    assert "With more than 500 changed files" in message()


# --------------------------------------------------------------------------- #
# Similar and references
# --------------------------------------------------------------------------- #


async def test_find_similar_falls_back_to_sparse_and_excludes_self(tmp_path):
    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(side_effect=EmbeddingServiceError("down"))
    storage = _storage()
    storage.sparse_only_search = AsyncMock(
        return_value=[_result("same.py", content="CODE"), _result("other.py")]
    )
    storage.hybrid_search = AsyncMock()
    vocab = MagicMock()
    vocab.vectorize_query.return_value = SimpleNamespace(indices=[1], values=[1.0])
    result = await ops_similar.run_find_similar(
        "code",
        str(tmp_path),
        deps=_deps(storage=storage, embedder=embedder, vocab=vocab),
    )
    storage.hybrid_search.assert_not_called()
    assert [r.path for r in result.results] == ["other.py"]
    assert "keyword matching only" in result.warning and "down" in result.warning


async def test_find_similar_rejects_empty_code(tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_similar.run_find_similar(" ", str(tmp_path), deps=_deps())
    assert exc.value.message == "the code snippet cannot be empty"


async def test_find_references_tags_definitions(tmp_path):
    storage = _storage()
    candidates = [
        _result("def.py", name="Widget", content="class Widget: ..."),
        _result("use.py", name="build", content="return Widget()"),
        _result("miss.py", name="other", content="nothing here"),
    ]
    storage.exact_match_search = AsyncMock(return_value=candidates)
    deps = _deps(storage=storage)
    usages = await ops_similar.run_find_references(" Widget ", str(tmp_path), deps=deps)
    assert usages.symbol == "Widget"
    assert [r.path for r in usages.results] == ["use.py"]
    storage.exact_match_search = AsyncMock(
        return_value=[_result("def.py", name="Widget", content="class Widget: ...")]
    )
    with_def = await ops_similar.run_find_references(
        "Widget", str(tmp_path), include_definition=True, deps=deps
    )
    assert with_def.results[0].chunk_type == "[DEFINITION] function"


# --------------------------------------------------------------------------- #
# Collections
# --------------------------------------------------------------------------- #


async def test_list_collections_classifies_entries(tmp_path):
    storage = QdrantStorage()
    valid, missing, orphan = [storage.collection_name(f"/{i}") for i in range(3)]
    old = "codesearch_old"
    storage._core.list_collections = AsyncMock(return_value=[old, valid, "other", missing, orphan])
    paths = {valid: str(tmp_path), missing: str(tmp_path / "gone"), old: "/x"}
    storage.get_metadata = AsyncMock(
        side_effect=lambda name: {"codebase_path": paths[name]} if name in paths else None
    )
    storage.infer_codebase_path = AsyncMock(return_value=None)
    entries = await ops_collections.run_list_collections(deps=_deps(storage=storage))
    storage._core.list_collections.assert_awaited_once_with()
    assert [(e.name, e.path, e.state) for e in entries] == [
        (valid, str(tmp_path), "valid"),
        (missing, paths[missing], "missing"),
        (orphan, None, "orphan"),
        (old, "/x", "retained"),
    ]


@pytest.mark.parametrize(
    ("path", "collection_id", "text"),
    [
        ("p", COLLECTION_ID, "not both"),
        ("", "", "needs a path"),
        (None, None, "needs a path"),
        ("", "csg_bad", "invalid collection ID"),
    ],
)
async def test_delete_collection_validation(path, collection_id, text):
    with pytest.raises(OpError) as exc:
        await ops_collections.run_delete_collection(path, collection_id, deps=_deps())
    assert exc.value.code == "invalid_input"
    assert text in exc.value.mcp_message


async def test_delete_collection_by_path_and_id(tmp_path):
    indexing = _indexing()
    indexing.delete = AsyncMock(return_value=True)
    indexing.delete_by_collection_id = AsyncMock(return_value=False)
    search = MagicMock()
    deps = _deps(indexing=indexing, search=search)
    gone = tmp_path / "deleted"  # its index can still be deleted
    by_path = await ops_collections.run_delete_collection(str(gone), deps=deps)
    assert (by_path.by_id, by_path.deleted, by_path.target) == (False, True, str(gone))
    search.invalidate_cache.assert_called_once_with(str(gone))
    with pytest.raises(OpError) as exc:
        await ops_collections.run_delete_collection(collection_id=COLLECTION_ID, deps=deps)
    assert exc.value.code == "not_found" and COLLECTION_ID in exc.value.message
    indexing.delete_by_collection_id.assert_awaited_once_with(COLLECTION_ID)


@pytest.mark.parametrize("named_by", ["path", "collection_id"])
async def test_delete_collection_dry_run_deletes_nothing(named_by, tmp_path):
    indexing = _indexing()
    storage = _storage()
    storage.collection_exists = AsyncMock(return_value=True)
    deps = _deps(indexing=indexing, storage=storage)
    target = {"path": str(tmp_path), "collection_id": COLLECTION_ID}[named_by]
    result = await ops_collections.run_delete_collection(
        **{named_by: target}, dry_run=True, deps=deps
    )
    assert (result.target, result.deleted) == (target, False)
    assert not indexing.delete.called and not indexing.delete_by_collection_id.called
    storage.collection_exists.return_value = False
    with pytest.raises(OpError, match="no index found"):
        await ops_collections.run_delete_collection(**{named_by: target}, dry_run=True, deps=deps)


async def test_delete_collection_of_another_identity_is_refused():
    storage = _storage()
    storage.owns_collection.return_value = False
    indexing = _indexing()
    with pytest.raises(OpError, match="another embedding identity") as exc:
        await ops_collections.run_delete_collection(
            collection_id=COLLECTION_ID, deps=_deps(storage=storage, indexing=indexing)
        )
    assert exc.value.code == "invalid_input"
    indexing.delete_by_collection_id.assert_not_called()


async def test_cleanup_orphans_deletes_only_confirmed_orphans(tmp_path):
    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=["keep", "gone", "unknown"])
    paths = {"keep": str(tmp_path), "gone": str(tmp_path / "deleted")}
    storage.get_metadata = AsyncMock(
        side_effect=lambda name: {"codebase_path": paths[name]} if name in paths else None
    )
    storage.infer_codebase_path = AsyncMock(return_value=None)
    indexing = _indexing()
    indexing.delete_by_collection_id = AsyncMock(return_value=True)
    result = await ops_collections.run_cleanup_orphans(
        deps=_deps(storage=storage, indexing=indexing)
    )
    assert (result.valid, result.deleted, result.skipped) == (["keep"], ["gone"], ["unknown"])
    indexing.delete_by_collection_id.assert_awaited_once_with("gone")


async def test_retire_generation_value_error_is_validation():
    indexing = _indexing()
    indexing.retire_embedding_generation = AsyncMock(side_effect=ValueError("active"))
    with pytest.raises(OpError) as exc:
        await ops_collections.run_retire_embedding_generation(
            FINGERPRINT, deps=_deps(indexing=indexing)
        )
    assert (exc.value.code, exc.value.message) == ("invalid_input", "active")


def test_ops_do_not_reference_the_mcp_frontend():
    """The operations layer stays importable without the MCP SDK."""
    import ast  # noqa: PLC0415

    import mcp_codesearch.ops as ops_pkg  # noqa: PLC0415

    forbidden = ("mcp", "mcp_codesearch.app", "mcp_codesearch.server", "mcp_codesearch.tools")
    forbidden += ("mcp_codesearch.progress",)
    for source in Path(ops_pkg.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                assert not any(name == f or name.startswith(f + ".") for f in forbidden), (
                    f"{source.name} imports {name}"
                )


# --------------------------------------------------------------------------- #
# Review regressions
# --------------------------------------------------------------------------- #


def _untouchable_deps(**overrides: object) -> Deps:
    """Deps whose providers fail the test if any backend is requested."""
    boom = AsyncMock(side_effect=AssertionError("backend requested"))
    return Deps(
        get_storage=boom,
        get_embedder=boom,
        get_global_vocab=boom,
        get_indexing_service=boom,
        get_search_service=boom,
        **overrides,  # type: ignore[arg-type]
    )


def _cleanup_storage(paths: dict[str, str]) -> MagicMock:
    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=list(paths))
    storage.get_metadata = AsyncMock(side_effect=lambda name: {"codebase_path": paths[name]})
    storage.infer_codebase_path = AsyncMock(return_value=None)
    return storage


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
async def test_cleanup_keeps_unreadable_live_directory(tmp_path):
    locked = tmp_path / "locked"
    (locked / "project").mkdir(parents=True)
    locked.chmod(0)
    try:
        storage = _cleanup_storage({"live": str(locked / "project")})
        indexing = _indexing()
        indexing.delete_by_collection_id = AsyncMock(return_value=True)
        result = await ops_collections.run_cleanup_orphans(
            deps=_deps(storage=storage, indexing=indexing)
        )
    finally:
        locked.chmod(0o700)
    assert result.skipped == ["live"] and result.deleted == []
    indexing.delete_by_collection_id.assert_not_awaited()


async def test_cleanup_classifier_treats_permission_error_as_skip(monkeypatch):
    def stat(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setattr(Path, "stat", stat)
    storage = _cleanup_storage({"c": "/srv/project"})
    assert await ops_collections._classify_for_cleanup(storage, "c") == "skip"


async def test_cleanup_dry_run_deletes_nothing(tmp_path):
    storage = _cleanup_storage({"gone": str(tmp_path / "deleted"), "keep": str(tmp_path)})
    indexing = _indexing()
    indexing.delete_by_collection_id = AsyncMock(return_value=True)
    result = await ops_collections.run_cleanup_orphans(
        dry_run=True, deps=_deps(storage=storage, indexing=indexing)
    )
    assert (result.dry_run, result.orphans, result.valid) == (True, ["gone"], ["keep"])
    indexing.delete_by_collection_id.assert_not_awaited()


async def test_cleanup_reverifies_each_orphan_before_deleting(monkeypatch):
    verdicts = iter(["orphan", "valid"])  # gone at listing, back before deletion
    monkeypatch.setattr(
        ops_collections,
        "_classify_for_cleanup",
        AsyncMock(side_effect=lambda storage, name: next(verdicts)),
    )
    indexing = _indexing()
    indexing.delete_by_collection_id = AsyncMock(return_value=True)
    result = await ops_collections.run_cleanup_orphans(
        deps=_deps(storage=_storage("c"), indexing=indexing)
    )
    assert (result.orphans, result.valid, result.deleted) == ([], ["c"], [])
    indexing.delete_by_collection_id.assert_not_awaited()


@pytest.mark.parametrize("bad_id", [f"{COLLECTION_ID}\n", "csg_x", COLLECTION_ID.upper()])
async def test_delete_collection_validates_id_before_backend(bad_id):
    with pytest.raises(OpError) as exc:
        await ops_collections.run_delete_collection(collection_id=bad_id, deps=_untouchable_deps())
    assert exc.value.exit_code == 2


@pytest.mark.parametrize("bad", [f"{FINGERPRINT}\n", "abc", FINGERPRINT.upper()])
async def test_retire_validates_fingerprint_before_backend(bad):
    with pytest.raises(OpError) as exc:
        await ops_collections.run_retire_embedding_generation(bad, deps=_untouchable_deps())
    assert exc.value.exit_code == 2
    assert exc.value.message == "fingerprint must be 64 lowercase hexadecimal characters"


@pytest.mark.parametrize("query", ['""', '" "', "  "])
async def test_quote_only_queries_rejected_everywhere(query, tmp_path):
    deps = _untouchable_deps()
    for call in (
        ops_search.run_search_multiple(query, [str(tmp_path)], deps=deps),
        ops_search.run_search_changed(query, str(tmp_path), since="HEAD", deps=deps),
    ):
        with pytest.raises(OpError) as exc:
            await call
        assert exc.value.message.startswith("the query cannot be empty")


async def test_search_multiple_rejects_unresolvable_path(tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_multiple(
            "q", [str(tmp_path), "bad\x00path"], deps=_untouchable_deps()
        )
    assert exc.value.code == "invalid_input" and "invalid path" in exc.value.message


async def test_global_search_keeps_per_codebase_index_info(tmp_path, monkeypatch):
    monkeypatch.setattr(query_module, "search_codebase", AsyncMock(return_value=[]))
    result = await ops_search.run_search_multiple(
        "q",
        [str(tmp_path)],
        global_ranking=True,
        deps=_deps(embedder=_embedder(), indexing=_indexing((2, 5, _stats()))),
    )
    assert result.sections[0].index.note.startswith("indexed 2 files")


def test_search_service_carries_inferred_language():
    assert SearchService._infer_language("useEffect hook", None) == "typescript"
    assert SearchService._infer_language("useEffect hook", "go") is None


async def test_cached_results_do_not_cross_exclusion_lists(tmp_path):
    storage = _storage()
    storage.identity.fingerprint = FINGERPRINT
    storage.exact_match_search = AsyncMock(return_value=[_result("tests/f.py")])
    search = SearchService(storage, _embedder(), MagicMock())
    query = SearchQuery('"f"', str(tmp_path), exclude_paths=["tests|vendor"])
    assert (await search.search(query)).results
    query.exclude_paths = ["tests", "vendor"]
    assert not (await search.search(query)).results
    query.exclude_paths.reverse()
    assert (await search.search(query)).was_cached


async def test_failed_deletions_do_not_stop_a_cleanup(tmp_path):
    names = ["busy", "vanished", "broken", "fine"]
    outcomes = {"busy": TimeoutError(), "vanished": False, "broken": OSError(), "fine": True}

    async def delete(name):
        if isinstance(outcomes[name], Exception):
            raise outcomes[name]
        return outcomes[name]

    indexing = _indexing()
    indexing.delete_by_collection_id = AsyncMock(side_effect=delete)
    storage = _cleanup_storage({name: str(tmp_path / name) for name in names})
    with pytest.raises(OpError) as exc:
        await ops_collections.run_cleanup_orphans(deps=_deps(storage=storage, indexing=indexing))
    assert indexing.delete_by_collection_id.await_count == 4
    assert exc.value.code == "index_error"
    assert "failed to delete 3 orphaned collection(s), deleted 1" in exc.value.message
    for reason in ("busy: lock timeout", "vanished: not found", "broken: OSError"):
        assert reason in exc.value.message


async def test_failed_vocabulary_repair_is_an_error():
    indexing = _indexing()
    stats = VocabularyRepairStats(collections_checked=3, failures=["c: boom"])
    indexing.repair_vocabulary = AsyncMock(return_value=stats)
    with pytest.raises(OpError, match=r"repair failed for 1 of 4 collection\(s\): c: boom"):
        await ops_indexing.run_repair_vocabulary(repair=True, deps=_deps(indexing=indexing))


# --------------------------------------------------------------------------- #
# Codebase roots
# --------------------------------------------------------------------------- #


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A repository with subdirectories and a nested repository, and a plain directory."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("repo/.git", "repo/src/app", "repo/vendor", "repo/nested/.git", "repo/nested/lib"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "repo" / ".gitignore").write_text("vendor/\n")
    (tmp_path / "plain" / "sub").mkdir(parents=True)
    # A linked work tree has a file in place of the directory.
    (tmp_path / "linked" / "src").mkdir(parents=True)
    (tmp_path / "linked" / ".git").write_text("gitdir: elsewhere\n")
    return tmp_path


@pytest.mark.parametrize("path", [None, ".", "./"])
@pytest.mark.parametrize(
    ("cwd", "root"),
    [
        ("repo", "repo"),
        ("repo/src/app", "repo"),
        ("repo/nested/lib", "repo/nested"),
        ("linked/src", "linked"),
        ("plain/sub", "plain/sub"),
    ],
)
def test_default_root_is_the_enclosing_repository(cwd, root, path, tree, monkeypatch):
    monkeypatch.chdir(tree / cwd)
    assert resolve_root(path) == str(tree / root)


def test_other_paths_are_taken_as_given(tree, monkeypatch):
    monkeypatch.chdir(tree / "repo")
    assert resolve_root("src") == str(tree / "repo/src")
    assert resolve_root(str(tree / "repo/src/app")) == str(tree / "repo/src/app")
    (tree / "home").mkdir()
    assert resolve_root("~") == str(tree / "home")


def test_repository_in_the_home_directory_is_not_a_codebase(tree, monkeypatch):
    """It holds dotfiles. Indexing it for any directory below would take in everything."""
    project = tree / "home" / "project"
    project.mkdir(parents=True)
    (tree / "home" / ".git").mkdir()
    monkeypatch.chdir(project)
    assert resolve_root(".") == str(project)


async def test_home_directory_within_a_repository_changes_nothing(tree, monkeypatch):
    """Sandboxes and CI jobs can have one there."""
    monkeypatch.setenv("HOME", str(tree / "repo" / ".home"))
    monkeypatch.chdir(tree / "repo" / "src")
    assert resolve_root(".") == str(tree / "repo")
    scope = await resolve_scope("app", _deps(storage=_storage(tree / "repo")))
    assert scope == Scope(str(tree / "repo"), "src/app")


@pytest.mark.parametrize("path", ["", "  ", "missing", "bad\x00path"])
def test_unusable_paths_are_invalid_input(path):
    with pytest.raises(OpError) as exc:
        resolve_root(path)
    assert exc.value.code == "invalid_input"


@pytest.mark.parametrize(
    ("indexed", "path", "root", "prefix"),
    [
        # A plain subdirectory is searched through the index that has it already.
        (["repo"], "repo/src", "repo", "src"),
        (["repo"], "repo/src/app", "repo", "src/app"),
        (["repo", "repo/src"], "repo/src/app", "repo/src", "app"),
        # An index of its own comes first, and without any, one is created as before.
        (["repo", "repo/src"], "repo/src", "repo/src", ""),
        ([], "repo/src", "repo/src", ""),
        (["repo"], "repo", "repo", ""),
        # A nested repository is a codebase of its own, also for what is in it.
        (["repo"], "repo/nested", "repo/nested", ""),
        (["repo"], "repo/nested/lib", "repo/nested/lib", ""),
        (["repo", "repo/nested"], "repo/nested/lib", "repo/nested", "lib"),
        # The index of the repository leaves out what its ignore rules do.
        (["repo"], "repo/vendor", "repo/vendor", ""),
        # Outside of a repository, any indexed parent will do.
        (["plain"], "plain/sub", "plain", "sub"),
        (["linked"], "linked/src", "linked", "src"),
        (["repo"], "plain/sub", "plain/sub", ""),
    ],
)
async def test_scope_reuses_the_index_of_a_parent(indexed, path, root, prefix, tree):
    storage = _storage(*(tree / name for name in indexed))
    scope = await resolve_scope(str(tree / path), _deps(storage=storage))
    assert scope == Scope(str(tree / root), prefix)


async def test_repository_root_needs_no_lookup(tree, monkeypatch):
    monkeypatch.chdir(tree / "repo" / "src")
    assert await resolve_scope(None, _untouchable_deps()) == Scope(str(tree / "repo"))


@pytest.mark.parametrize("user_prefix", [None, "app", "./app/"])
async def test_every_search_is_limited_to_the_subdirectory(user_prefix, tree, monkeypatch):
    storage = _storage(tree / "repo")
    hits = [_result(p, content="uses Widget") for p in ("src/app/a.py", "srcs/b.py", "c.py")]
    storage.hybrid_search = AsyncMock(return_value=hits)
    storage.exact_match_search = AsyncMock(return_value=hits[:1])
    search = MagicMock()
    search.search = AsyncMock(return_value=SearchResponse())
    indexing = _indexing()
    deps = _deps(storage=storage, search=search, indexing=indexing, embedder=_embedder())
    src = str(tree / "repo" / "src")

    found = await ops_search.run_code_search("q", src, path_prefix=user_prefix, deps=deps)
    assert (found.path, found.prefix) == (str(tree / "repo"), "src")
    query = search.search.await_args.args[0]
    assert query.path == str(tree / "repo")
    assert query.path_prefix == ("src/app" if user_prefix else "src")

    similar = await ops_similar.run_find_similar("code", src, deps=deps)
    assert [r.path for r in similar.results] == ["src/app/a.py"] and similar.prefix == "src"
    assert storage.hybrid_search.await_args.kwargs["path_text_tokens"] == ["src"]

    refs = await ops_similar.run_find_references("Widget", src, deps=deps)
    assert refs.prefix == "src"
    admits = storage.exact_match_search.await_args.kwargs["path_predicate"]
    assert admits("src/app/a.py") and not admits("srcs/b.py")

    # Only the index of the repository was updated; none was made for the subdirectory.
    assert {call.args[0] for call in indexing.index.await_args_list} == {str(tree / "repo")}


@pytest.mark.parametrize(
    "prefix",
    [
        "..",
        "../",
        "../tests",
        "/..",
        "/../tests",
        "app/../../tests",
        "{repo}",
        "{repo}/tests",
        "{repo}/src/../tests",
        "{repo}/srcs",
    ],
)
@pytest.mark.parametrize("since", [None, "HEAD"])
async def test_prefix_cannot_lead_out_of_the_searched_directory(prefix, since, tree):
    """It used to widen the search to the whole index of the parent."""
    options = {"path_prefix": prefix.format(repo=tree / "repo")}
    run = ops_search.run_code_search
    if since:
        run, options["since"] = ops_search.run_search_changed, since
    indexing = _indexing()
    deps = _deps(storage=_storage(tree / "repo"), indexing=indexing)
    with pytest.raises(OpError, match=f"leads out of {tree}/repo/src$") as exc:
        await run("q", str(tree / "repo" / "src"), **options, deps=deps)
    assert exc.value.code == "invalid_input"
    assert not indexing.index.called


@pytest.mark.parametrize(
    ("scope", "prefix", "expected"),
    [
        ("", None, ""),
        ("", " ", ""),
        ("", "./", ""),
        ("", "/", ""),
        ("", "{root}", ""),
        ("", "src//app/../lib/", "src/lib"),
        ("", "/src/", "src"),
        ("", "{root}/src/a.py", "src/a.py"),
        ("", "{root}itory/src", "{root}itory/src"),  # not in the codebase
        ("src", None, "src"),
        ("src", "/", "src"),
        ("src", "app", "src/app"),
        ("src", "/app", "src/app"),
        ("src", "src", "src/src"),
        ("src", "app/..", "src"),
        ("src", "{root}/src/app", "src/app"),
        ("src", "{link}/src/app", "src/app"),
    ],
)
def test_prefix_is_relative_to_the_searched_directory(scope, prefix, expected, tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (tmp_path / "link").symlink_to(root)
    names = {"root": root, "link": tmp_path / "link"}
    given = prefix and prefix.format(**names)
    expected = expected.format(**names).lstrip("/")
    assert prefix_in(Scope(str(root), scope), given) == expected


@pytest.mark.parametrize(
    ("indexed", "path", "root", "prefix"),
    [
        (["home"], "home/project", "home/project", ""),
        (["."], "home/project", "home/project", ""),  # above the home directory
        (["home", "home/project"], "home/project/sub", "home/project", "sub"),
        (["home"], "home", "home", ""),  # asked for by name
    ],
)
@pytest.mark.parametrize("linked", [False, True])
async def test_an_index_of_the_home_directory_is_not_reused(
    indexed, path, root, prefix, linked, tmp_path, monkeypatch
):
    """Updating it for one directory would index everything in the home directory."""
    (tmp_path / "home" / "project" / "sub").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "home")
    monkeypatch.setenv("HOME", str(tmp_path / ("link" if linked else "home")))
    storage = _storage(*((tmp_path / name).resolve() for name in indexed))
    scope = await resolve_scope(str(tmp_path / path), _deps(storage=storage))
    assert scope == Scope(str(tmp_path / root), prefix)


async def test_indexing_a_subdirectory_makes_it_a_root(tree):
    """An explicit command decides what the roots are, also inside an indexed codebase."""
    indexing = _indexing()
    deps = _deps(storage=_storage(tree / "repo"), indexing=indexing)
    result = await ops_indexing.run_index(str(tree / "repo" / "src"), deps=deps)
    assert result.path == str(tree / "repo" / "src")
    indexing.get_status = AsyncMock(return_value={})
    await ops_indexing.run_index_status(str(tree / "repo" / "src"), deps=deps)
    indexing.get_status.assert_awaited_once_with(str(tree / "repo"))


async def test_deleting_a_subdirectory_spares_the_index_of_its_parent(tree):
    indexing = _indexing()
    indexing.delete = AsyncMock(return_value=False)
    with pytest.raises(OpError, match="no index found for .*/repo/src$"):
        await ops_collections.run_delete_collection(
            str(tree / "repo/src"), deps=_deps(storage=_storage(tree / "repo"), indexing=indexing)
        )
    indexing.delete.assert_awaited_once_with(str(tree / "repo/src"))


# --------------------------------------------------------------------------- #
# Truncation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("found", "truncated"), [(2, False), (3, False), (4, True)])
async def test_similar_and_references_say_whether_there_is_more(found, truncated, tmp_path):
    storage = _storage()
    hits = [_result(f"{i}.py", content="uses Widget") for i in range(found)]
    storage.hybrid_search = AsyncMock(return_value=hits)
    storage.exact_match_search = AsyncMock(return_value=hits)
    deps = _deps(storage=storage, embedder=_embedder())
    similar = await ops_similar.run_find_similar("code", str(tmp_path), limit=3, deps=deps)
    refs = await ops_similar.run_find_references("Widget", str(tmp_path), limit=3, deps=deps)
    for result in (similar, refs):
        assert len(result.results) == min(found, 3) and result.truncated is truncated


@pytest.mark.parametrize("count", [1, 2, 3])
async def test_copies_and_definitions_do_not_crowd_out_other_matches(count, tmp_path):
    storage = _storage()
    copies = [_result(f"def{i}.py", name="Widget", content="class Widget: ...") for i in range(12)]
    uses = [_result(f"use{i}.py", content="use(Widget)") for i in range(count)]

    async def fetch(limit, **_options):
        return (copies + uses)[:limit]

    storage.hybrid_search = AsyncMock(side_effect=fetch)
    storage.exact_match_search = AsyncMock(side_effect=fetch)
    embedder = _embedder()
    deps = _deps(storage=storage, embedder=embedder)
    similar = await ops_similar.run_find_similar(
        "class Widget: ...", str(tmp_path), limit=2, deps=deps
    )
    refs = await ops_similar.run_find_references("Widget", str(tmp_path), limit=2, deps=deps)
    for found in (similar, refs):
        assert found.results == uses[:2] and found.truncated is (count > 2)
    embedder.embed_single_cached.assert_awaited_once()


async def test_references_are_truncated_if_the_scan_was(tmp_path):
    """If even a wider pool contains only definitions, stop and warn about the bound."""
    storage = _storage()
    definition = _result(name="Widget")

    async def fetch(limit, **_options):
        return [definition] * limit

    storage.exact_match_search = AsyncMock(side_effect=fetch)
    refs = await ops_similar.run_find_references(
        "Widget", str(tmp_path), limit=2, deps=_deps(storage=storage)
    )
    assert storage.exact_match_search.await_args.kwargs["limit"] == 1000
    assert refs.results == [] and refs.truncated


@pytest.mark.parametrize("query", ['"', '"" ""', '"" path:src', 'fn:f " "'])
async def test_search_rejects_empty_quotes(query, tmp_path):
    with pytest.raises(OpError, match="the query cannot be empty"):
        await ops_search.run_code_search(query, str(tmp_path), deps=_untouchable_deps())


@pytest.mark.parametrize(
    "query", ['"a b" "c"', '"a" path:src "b"', '"a path:src" "b"', '"f("a")" "b"']
)
async def test_search_rejects_several_phrases(query, tmp_path):
    with pytest.raises(OpError, match="only one quoted phrase") as exc:
        await ops_search.run_code_search(query, str(tmp_path), deps=_untouchable_deps())
    assert exc.value.code == "invalid_input"


@pytest.mark.parametrize(
    ("given", "language"),
    [
        ("ts", "typescript"),
        ("TSX", "typescript"),
        (".py", "python"),
        ("js", "javascript"),
        ("cs", "csharp"),
        ("C#", "csharp"),
        ("c++", "cpp"),
        ("golang", "go"),
        ("Rust", "rust"),
        ("", None),
        (None, None),
    ],
)
def test_language_aliases(given, language):
    assert resolve_language(given) == language


def test_a_lone_dot_is_no_language():
    with pytest.raises(OpError, match="unknown language"):
        resolve_language(".")


async def test_every_operation_with_a_language_checks_it(tmp_path):
    root, options = str(tmp_path), {"language": "klingon", "deps": _untouchable_deps()}
    for operation in (
        ops_search.run_code_search("q", root, **options),
        ops_search.run_search_multiple("q", [root], **options),
        ops_search.run_search_changed("q", root, since="HEAD", **options),
        ops_similar.run_find_similar("code", root, **options),
    ):
        with pytest.raises(OpError, match="unknown language 'klingon'.*typescript") as exc:
            await operation
        assert exc.value.code == "invalid_input"


async def test_similar_leaves_out_the_source_file_or_the_chunks_of_a_snippet(tmp_path):
    code = "def f(): pass\n\ndef g(): return 1\n"
    (tmp_path / "own.py").write_text(code)
    storage = _storage()
    hits = [
        _result("own.py"),
        _result("own.py", content="def g(): return 1"),
        _result("copy.py"),
        _result("other.py", content="def h(): return 2"),
    ]
    storage.hybrid_search = AsyncMock(return_value=hits)
    deps = _deps(storage=storage, embedder=_embedder())

    async def similar(**options):
        found = await ops_similar.run_find_similar(code, str(tmp_path), deps=deps, **options)
        return [r.path for r in found.results]

    assert await similar(source=tmp_path / "own.py") == ["copy.py", "other.py"]
    assert await similar(source=tmp_path.parent / "elsewhere.py") == ["other.py"]
    assert await similar() == ["other.py"]
    assert len(await similar(source=tmp_path / "own.py", exclude_self=False)) == 4
    await similar(language="PY")
    assert storage.hybrid_search.await_args.kwargs["language"] == "python"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
async def test_similar_leaves_out_every_chunk_of_a_large_class(newline, tmp_path):
    lines = ["class Big:", '    """Doc."""', "    def f(self):", *["        work()"] * 60, ""]
    code = newline.join(lines)
    chunks = chunk_file(code, "python")
    assert "class_overview" in {c.chunk_type for c in chunks}
    hits = [_result("big.py", content=c.content, chunk_type=c.chunk_type) for c in chunks]
    other = _result("other.py", content="class Big: ...", chunk_type="class_overview")
    storage = _storage()
    storage.hybrid_search = AsyncMock(return_value=[*hits, other])
    deps = _deps(storage=storage, embedder=_embedder())
    for snippet in (code, "\n".join(lines)):
        found = await ops_similar.run_find_similar(snippet, str(tmp_path), deps=deps)
        assert [r.path for r in found.results] == ["other.py"]
    overview = next(c.content for c in chunks if c.chunk_type == "class_overview")
    found = await ops_similar.run_find_similar(overview, str(tmp_path), deps=deps)
    assert overview not in [r.content for r in found.results]
