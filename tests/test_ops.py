"""Unit tests for the transport-neutral operations layer (``mcp_codesearch.ops``).

Backends are injected through :class:`Deps`, so no Qdrant or embedding service runs.
"""

from __future__ import annotations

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
from mcp_codesearch.ops import collections as ops_collections
from mcp_codesearch.ops import indexing as ops_indexing
from mcp_codesearch.ops import search as ops_search
from mcp_codesearch.ops import similar as ops_similar
from mcp_codesearch.ops._common import Deps
from mcp_codesearch.ops.models import ChangedSearchOpResult, IndexInfo, OpError
from mcp_codesearch.services.indexing_service import IndexingStats
from mcp_codesearch.services.search_service import SearchResponse
from mcp_codesearch.storage.qdrant import EmbeddingDimMismatchError, SearchResult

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
        yield SimpleNamespace(generation=0, prepared=prepare() if prepare else None)

    svc = MagicMock()
    svc.consistent_read = consistent_read
    svc.index = AsyncMock(return_value=index_result)
    return svc


def _deps(**overrides: object) -> Deps:
    """Deps whose every provider is a mock; override pieces per test."""
    storage = overrides.pop("storage", MagicMock())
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
    assert OpError("bad", "validation").exit_code == 2
    assert OpError("down", "unavailable").exit_code == 1
    assert OpError("x").for_mcp() == "x"
    assert OpError("x", mcp_message="Error: X").for_mcp() == "Error: X"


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


async def test_ensure_index_legacy_auto_index_error_keeps_mcp_text(tmp_path):
    deps = _deps(auto_index=AsyncMock(return_value=(0, 0, None, "Error: boom\nmore")))
    with pytest.raises(OpError) as exc:
        await ops_indexing.ensure_index(str(tmp_path), deps)
    assert exc.value.code == "index"
    assert exc.value.for_mcp() == "Error: boom\nmore"


async def test_ensure_index_maps_identity_mismatch_to_cli_hint(tmp_path):
    indexing = _indexing()
    indexing.index.side_effect = EmbeddingDimMismatchError("c", expected=8, actual=4)
    with pytest.raises(OpError) as exc:
        await ops_indexing.ensure_index(str(tmp_path), _deps(indexing=indexing))
    assert exc.value.code == "index"
    expected_cmd = f"codesearch index --force -p {tmp_path}"
    assert expected_cmd in exc.value.message
    # Ensure the recovery command parses cleanly through the CLI.
    parsed = build_parser().parse_args(route_argv(["index", "--force", "-p", str(tmp_path)]))
    assert parsed.command == "index"
    assert parsed.force is True
    assert parsed.path == str(tmp_path)


async def test_ensure_index_maps_qdrant_outage_to_unavailable(tmp_path):
    indexing = _indexing()
    indexing.index.side_effect = QdrantConnectionError("refused")
    with pytest.raises(OpError) as exc:
        await ops_indexing.ensure_index(str(tmp_path), _deps(indexing=indexing))
    assert exc.value.code == "unavailable" and exc.value.exit_code == 1


async def test_run_index_incremental_and_force(tmp_path):
    search = MagicMock()
    indexing = _indexing((0, 0, None))
    result = await ops_indexing.run_index(
        str(tmp_path), deps=_deps(indexing=indexing, search=search)
    )
    assert (result.force, result.files_indexed) == (False, 0)
    indexing.index.assert_awaited_once_with(str(tmp_path))
    search.invalidate_cache.assert_not_called()

    indexing.index = AsyncMock(return_value=(2, 5, _stats()))
    result = await ops_indexing.run_index(
        str(tmp_path), force=True, deps=_deps(indexing=indexing, search=search)
    )
    indexing.index.assert_awaited_once_with(str(tmp_path), force=True)
    search.invalidate_cache.assert_called_once_with(str(tmp_path))
    assert (result.force, result.files_indexed, result.chunks_indexed) == (True, 2, 5)


async def test_run_index_force_embedding_outage(tmp_path):
    indexing = _indexing()
    indexing.index.side_effect = EmbeddingServiceError("down")
    with pytest.raises(OpError) as exc:
        await ops_indexing.run_index(str(tmp_path), force=True, deps=_deps(indexing=indexing))
    assert exc.value.code == "unavailable"
    assert exc.value.for_mcp().startswith("Error: Embedding service unavailable.")


async def test_run_index_rejects_missing_path(tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_indexing.run_index(str(tmp_path / "missing"), deps=_deps())
    assert exc.value.code == "validation"
    assert exc.value.for_mcp().startswith("Error: Path does not exist")


@pytest.mark.parametrize("repair", [False, True])
async def test_run_repair_vocabulary_full_delegates_without_enabling_repair(repair):
    indexing = _indexing()
    report = object()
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
    assert exc.value.code == "validation"
    assert exc.value.for_mcp().startswith("Error: Query cannot be empty.\n\nExamples")


async def test_code_search_returns_structured_results(tmp_path):
    hits = [_result("a.py"), _result("b.py")]
    search = MagicMock()
    search.search = AsyncMock(
        return_value=SearchResponse(
            formatted_output="x", raw_results=hits, results_count=2, inferred_language="typescript"
        )
    )
    indexing = _indexing((2, 5, _stats()))
    result = await ops_search.run_code_search(
        "useEffect hook",
        str(tmp_path),
        use_cache=False,
        deps=_deps(search=search, indexing=indexing),
    )
    assert result.results == hits
    assert result.index.changed and result.inferred_language == "typescript"
    search.invalidate_cache.assert_called_once_with(str(tmp_path))
    assert search.search.await_args.kwargs["skip_cache"] is True


async def test_code_search_uses_cache_by_default_when_unchanged(tmp_path):
    search = MagicMock()
    search.search = AsyncMock(return_value=SearchResponse(formatted_output="x"))
    result = await ops_search.run_code_search(
        "q", str(tmp_path), language="go", deps=_deps(search=search)
    )
    assert search.search.await_args.kwargs["skip_cache"] is False
    assert result.inferred_language is None


async def test_code_search_embedding_outage(tmp_path):
    search = MagicMock()
    search.search = AsyncMock(side_effect=EmbeddingServiceError("offline"))
    with pytest.raises(OpError) as exc:
        await ops_search.run_code_search("q", str(tmp_path), deps=_deps(search=search))
    assert exc.value.code == "unavailable"
    assert exc.value.for_mcp().startswith("Error: Embedding service unavailable during search.")


async def test_search_multiple_validation(tmp_path):
    with pytest.raises(OpError, match="paths list cannot be empty"):
        await ops_search.run_search_multiple("q", [], deps=_deps())
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_multiple("q", [str(tmp_path / "nope")], deps=_deps())
    assert exc.value.code == "validation"
    assert "(does not exist)" in exc.value.message


async def test_search_multiple_grouped_isolates_failures(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()

    async def auto_index(path):
        return (0, 0, None, "Error: offline") if path == str(bad) else (0, 0, None, "")

    search = MagicMock()
    search.search = AsyncMock(
        return_value=SearchResponse(formatted_output="ok", raw_results=[_result()])
    )
    result = await ops_search.run_search_multiple(
        "q", [str(good), str(bad)], deps=_deps(search=search, auto_index=auto_index)
    )
    assert not result.global_ranking
    ok, failed = result.sections
    assert ok.error is None and len(ok.results) == 1 and ok.formatted == "ok"
    assert failed.error is not None and failed.error.for_mcp() == "Error: offline"


async def test_search_multiple_global_fuses_and_reports_skips(tmp_path):
    a, b, c = (tmp_path / n for n in "abc")
    for d in (a, b, c):
        d.mkdir()

    async def auto_index(path):
        return (0, 0, None, "Error: broken\ndetail") if path == str(c) else (0, 0, None, "")

    async def search_codebase(**kwargs):
        name = "a.py" if kwargs["codebase_path"] == str(a) else "b.py"
        return [_result(name)]

    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(return_value=[0.1])
    result = await ops_search.run_search_multiple(
        "q",
        [str(a), str(b), str(c)],
        global_ranking=True,
        deps=_deps(embedder=embedder, auto_index=auto_index, search_codebase=search_codebase),
    )
    assert result.global_ranking
    assert [h.rank for h in result.hits] == [1, 2]
    assert {h.result.path for h in result.hits} == {"a.py", "b.py"}
    assert result.skipped == [(str(c), "Error: broken")]


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def git_repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "old.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


async def test_search_changed_no_changes(git_repo):
    result = await ops_search.run_search_changed("q", str(git_repo), since="HEAD", deps=_deps())
    assert result.changed_files == set() and result.results == []


async def test_search_changed_filters_to_changed_files(git_repo):
    (git_repo / "new.py").write_text("y = 2\n")
    _git(git_repo, "add", ".")
    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(return_value=[0.1])
    search_codebase = AsyncMock(return_value=[_result("old.py"), _result("new.py")])
    result = await ops_search.run_search_changed(
        "q",
        str(git_repo),
        since="HEAD",
        deps=_deps(
            embedder=embedder,
            auto_index=AsyncMock(return_value=(0, 0, None, "")),
            search_codebase=search_codebase,
        ),
    )
    assert result.changed_files == {"new.py"}
    assert [r.path for r in result.results] == ["new.py"]
    assert search_codebase.await_args.kwargs["restrict_paths"] == ["new.py"]
    assert result.pushdown and not result.post_filtered


async def test_search_changed_error_codes(git_repo, tmp_path_factory):
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_changed("q", str(git_repo), since="a..b", deps=_deps())
    assert exc.value.code == "validation"
    not_git = tmp_path_factory.mktemp("plain")
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_changed("q", str(not_git), deps=_deps())
    assert exc.value.code == "git"
    assert exc.value.for_mcp().endswith("is not within a git repository")


def test_changed_no_match_message_variants():
    base = ChangedSearchOpResult("/r", "main", {"a.py"}, candidates=4)
    assert ops_search.changed_no_match_message(base, "HINT") == (
        "No matches for this query in the 1 files changed since 'main'.\n\n"
        "Try a broader query, a different time range, or HINT if the index may be stale."
    )
    base.post_filtered = True
    assert "structured filters" in ops_search.changed_no_match_message(base, "HINT")
    base.pushdown = False
    message = ops_search.changed_no_match_message(base, "HINT")
    assert "With more than 500 changed files" in message and "top 4 search results" in message


# --------------------------------------------------------------------------- #
# Similar and references
# --------------------------------------------------------------------------- #


async def test_find_similar_falls_back_to_sparse_and_excludes_self(tmp_path):
    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(side_effect=EmbeddingServiceError("down"))
    storage = MagicMock()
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
    assert "keyword matching only" in result.fallback_warning


async def test_find_similar_rejects_empty_code(tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_similar.run_find_similar(" ", str(tmp_path), deps=_deps())
    assert exc.value.for_mcp() == "Error: Code snippet cannot be empty."


async def test_find_references_tags_definitions(tmp_path):
    storage = MagicMock()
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
    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=["valid", "missing", "orphan"])
    storage.list_preserved_collections = AsyncMock(return_value=["old"])
    paths = {"valid": str(tmp_path), "missing": str(tmp_path / "gone"), "old": "/x"}
    storage.get_metadata = AsyncMock(
        side_effect=lambda name: {"codebase_path": paths[name]} if name in paths else None
    )
    storage.infer_codebase_path = AsyncMock(return_value=None)
    result = await ops_collections.run_list_collections(deps=_deps(storage=storage))
    assert [(e.name, e.state) for e in result.collections] == [
        ("valid", "valid"),
        ("missing", "missing"),
        ("orphan", "orphan"),
    ]
    assert [(e.name, e.path, e.state) for e in result.retained] == [("old", "/x", "retained")]


@pytest.mark.parametrize(
    ("path", "collection_id", "mcp_text"),
    [
        ("p", COLLECTION_ID, "not both"),
        ("", "", "Must provide either"),
        ("", "csg_bad", "Invalid collection ID format"),
    ],
)
async def test_delete_collection_validation(path, collection_id, mcp_text):
    with pytest.raises(OpError) as exc:
        await ops_collections.run_delete_collection(path, collection_id, deps=_deps())
    assert exc.value.code == "validation"
    assert mcp_text in exc.value.for_mcp()


async def test_delete_collection_by_path_and_id(tmp_path):
    indexing = _indexing()
    indexing.delete = AsyncMock(return_value=True)
    indexing.delete_by_collection_id = AsyncMock(return_value=False)
    search = MagicMock()
    deps = _deps(indexing=indexing, search=search)
    by_path = await ops_collections.run_delete_collection(str(tmp_path), deps=deps)
    assert (by_path.by_id, by_path.deleted, by_path.target) == (False, True, str(tmp_path))
    search.invalidate_cache.assert_called_once_with(str(tmp_path))
    by_id = await ops_collections.run_delete_collection(collection_id=COLLECTION_ID, deps=deps)
    assert (by_id.by_id, by_id.deleted) == (True, False)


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
    assert (exc.value.code, exc.value.for_mcp()) == ("validation", "Error: active")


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


async def test_cleanup_reverifies_each_orphan_before_deleting():
    verdicts = iter(["orphan", "valid"])  # gone at listing, back before deletion
    classify = AsyncMock(side_effect=lambda storage, name: next(verdicts))
    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=["c"])
    indexing = _indexing()
    indexing.delete_by_collection_id = AsyncMock(return_value=True)
    result = await ops_collections.run_cleanup_orphans(
        deps=_deps(storage=storage, indexing=indexing, classify_for_cleanup=classify)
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
    assert exc.value.for_mcp() == ("Error: fingerprint must be 64 lowercase hexadecimal characters")


@pytest.mark.parametrize("query", ['""', '" "', "  "])
async def test_quote_only_queries_rejected_everywhere(query, tmp_path):
    deps = _untouchable_deps()
    for call in (
        ops_search.run_search_multiple(query, [str(tmp_path)], deps=deps),
        ops_search.run_search_changed(query, str(tmp_path), deps=deps),
    ):
        with pytest.raises(OpError) as exc:
            await call
        assert exc.value.for_mcp() == "Error: Query cannot be empty."


async def test_search_multiple_rejects_unresolvable_path(tmp_path):
    with pytest.raises(OpError) as exc:
        await ops_search.run_search_multiple(
            "q", [str(tmp_path), "bad\x00path"], deps=_untouchable_deps()
        )
    assert exc.value.code == "validation" and "(invalid path)" in exc.value.message


async def test_multi_workers_contain_path_resolution_errors(monkeypatch, tmp_path):
    def explode(path):
        raise OSError("loop in symlinks")

    monkeypatch.setattr(ops_search, "to_abs_path", explode)
    search = MagicMock()
    section = await ops_search._grouped_section(
        "p", "q", "both", 5, None, "text", search, _untouchable_deps(), True
    )
    assert section.error is not None and "loop in symlinks" in section.error.message
    assert (await ops_search._index_one("p", _untouchable_deps()))[2]


async def test_global_search_keeps_per_codebase_index_info(tmp_path):
    async def auto_index(path):
        return (2, 5, _stats(), "")

    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(return_value=[0.1])
    result = await ops_search.run_search_multiple(
        "q",
        [str(tmp_path)],
        global_ranking=True,
        deps=_deps(embedder=embedder, auto_index=auto_index, search_codebase=AsyncMock()),
    )
    assert result.indexes[str(tmp_path)].note.startswith("indexed 2 files")


def test_search_service_carries_inferred_language():
    from mcp_codesearch.services.search_service import SearchService  # noqa: PLC0415

    assert SearchService._infer_language("useEffect hook", None) == "typescript"
    assert SearchService._infer_language("useEffect hook", "go") is None
    assert SearchService._language_hint("go") == (
        "[Tip: Query suggests go code. Add language='go' for targeted results.]\n\n"
    )


async def test_find_similar_fallback_is_not_logged_by_ops(tmp_path, caplog):
    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(side_effect=EmbeddingServiceError("down"))
    storage = MagicMock()
    storage.sparse_only_search = AsyncMock(return_value=[])
    vocab = MagicMock()
    vocab.vectorize_query.return_value = SimpleNamespace(indices=[1], values=[1.0])
    with caplog.at_level("WARNING"):
        result = await ops_similar.run_find_similar(
            "code", str(tmp_path), deps=_deps(storage=storage, embedder=embedder, vocab=vocab)
        )
    assert result.fallback_warning and not caplog.records


async def test_tool_modules_patch_changed_files_seam(monkeypatch, tmp_path):
    from mcp_codesearch.tools import search as search_tools  # noqa: PLC0415

    monkeypatch.setattr(search_tools, "_changed_files_since", lambda *a: (set(), ""))
    out = await search_tools.code_search("q", path=str(tmp_path), since="HEAD~10")  # not a git repo
    assert out == "No files changed since 'HEAD~10'."


async def test_tool_modules_patch_cleanup_classifier_seam(monkeypatch):
    from mcp_codesearch.tools import collections as collection_tools  # noqa: PLC0415

    storage = MagicMock()
    storage.list_collections = AsyncMock(return_value=["c"])
    monkeypatch.setattr(collection_tools, "get_storage", AsyncMock(return_value=storage))
    monkeypatch.setattr(collection_tools, "_classify_for_cleanup", AsyncMock(return_value="skip"))
    out = await collection_tools.manage_collections(action="cleanup", dry_run=False)
    assert out.startswith("No orphaned collections found. 0 collection(s)")
    assert "1 collection(s) skipped" in out
