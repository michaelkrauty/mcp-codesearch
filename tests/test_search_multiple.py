"""Unit tests for ``code_search(paths=...)``: concurrency, per-codebase grouping, and the
cross-codebase ``global_ranking`` path.

These tests mock the heavy boundaries (the services, the codebase search, and the
storage/embedder/vocabulary singletons) so they run with no Qdrant or embedding
service and assert behaviour, ordering, and output shape.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from vector_core.errors import EmbeddingUnavailableError
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_codesearch import singletons
from mcp_codesearch.ops.models import MultiSearchSection
from mcp_codesearch.ops.search import _global_key, _SourcedResult
from mcp_codesearch.search import query as query_module
from mcp_codesearch.services.indexing_service import ConsistentReadSnapshot
from mcp_codesearch.services.search_service import SearchResponse
from mcp_codesearch.storage.qdrant import SearchResult
from mcp_codesearch.tools.search import code_search


def _result(path: str, score: float = 0.9, *, name: str = "f", **fields: object) -> SearchResult:
    values: dict[str, object] = {
        "point_type": "chunk",
        "chunk_type": "function",
        "language": "python",
        "start_line": 1,
        "end_line": 5,
        "content": "code",
    }
    values.update(fields)
    return SearchResult(path=path, score=score, name=name, **values)  # type: ignore[arg-type]


@contextmanager
def _boundaries(
    *,
    search: AsyncMock | None = None,
    search_codebase: AsyncMock | None = None,
    offline: str | None = None,
    embedding_error: Exception | None = None,
    indexed: list[str] | None = None,
) -> Iterator[None]:
    """Patch every external boundary ``code_search(paths=...)`` touches.

    ``search`` stands in for the search service, which the grouped mode uses, and
    ``search_codebase`` for the search itself. Indexing a path that contains
    ``offline`` fails.
    """

    @asynccontextmanager
    async def consistent_read(_collections=None, prepare=None):
        yield ConsistentReadSnapshot(0, prepare() if prepare else None)

    async def index(path, **_options):
        if offline and offline in path:
            raise QdrantConnectionError(f"no route to the index of {path}")
        return 0, 0, None

    storage = MagicMock()
    storage.collection_name = str
    storage.list_collections = AsyncMock(return_value=indexed or [])
    embedder = MagicMock()
    embedder.embed_single_cached = AsyncMock(return_value=[0.1], side_effect=embedding_error)
    services = {
        "storage": storage,
        "embedder": embedder,
        "global_vocab": MagicMock(),
        "indexing_service": MagicMock(consistent_read=consistent_read, index=index),
        "search_service": MagicMock(search=search),
    }
    getters = {f"get_{name}": AsyncMock(return_value=value) for name, value in services.items()}
    with (
        patch.multiple(singletons, **getters),
        patch.object(query_module, "search_codebase", search_codebase or AsyncMock()),
    ):
        yield


def _two_codebases(tmp_path) -> tuple[str, str]:
    a, b = tmp_path / "repo_a", tmp_path / "repo_b"
    a.mkdir()
    b.mkdir()
    return str(a), str(b)


# --------------------------------------------------------------------------- #
# Grouped (default) behaviour
# --------------------------------------------------------------------------- #


async def test_grouped_preserves_input_order_under_concurrency(tmp_path):
    """Sections appear in input order even when an earlier codebase resolves later."""
    a, b = _two_codebases(tmp_path)

    async def search(query, skip_cache=False):
        # Make the FIRST codebase the slowest; gather must still order it first.
        await asyncio.sleep(0.05 if a in query.path else 0.0)
        return SearchResponse(results=[_result("hit_a.py" if a in query.path else "hit_b.py")])

    with _boundaries(search=AsyncMock(side_effect=search)):
        out = await code_search(query="anything", paths=[a, b])
        data = json.loads(await code_search(query="anything", paths=[a, b], output_format="json"))

    parts = [f"=== {a} ===", "hit_a.py", f"=== {b} ===", "hit_b.py"]
    assert sorted(parts, key=out.index) == parts
    assert [(r["source"], r["path"]) for r in data["results"]] == [(a, "hit_a.py"), (b, "hit_b.py")]
    assert data["skipped"] == [] and data["truncated"] is False


async def test_grouped_runs_concurrently(tmp_path):
    """Searches overlap: peak in-flight count equals the number of codebases.

    Structural rather than wall-clock based: each search holds its slot across an
    ``await`` while siblings start, so a sequential implementation would peak at 1.
    """
    paths = []
    for i in range(5):
        d = tmp_path / f"r{i}"
        d.mkdir()
        paths.append(str(d))

    active = peak = 0

    async def search(query, skip_cache=False):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.02)  # hold the slot so siblings overlap
            return SearchResponse(results=[_result("HIT.py")])
        finally:
            active -= 1

    with _boundaries(search=AsyncMock(side_effect=search)):
        out = await code_search(query="anything", paths=paths)

    assert out.count("HIT.py") == 5
    assert peak == 5, f"expected all 5 searches in flight at once, peak was {peak}"


async def test_grouped_error_in_one_codebase_isolated(tmp_path):
    """An indexing error in one codebase surfaces inline without blocking the others."""
    a, b = _two_codebases(tmp_path)
    search = AsyncMock(return_value=SearchResponse(results=[_result("hit_b.py")]))
    with _boundaries(search=search, offline="repo_a"):
        out = await code_search(query="anything", paths=[a, b])
        data = json.loads(await code_search(query="anything", paths=[a, b], output_format="json"))

    assert f"=== {a} ===\nError: Qdrant is unavailable" in out
    assert out.index(f"=== {b} ===") < out.index("hit_b.py")
    assert [r["source"] for r in data["results"]] == [b]
    (skipped,) = data["skipped"]
    assert skipped["path"] == a and "Qdrant is unavailable" in skipped["error"]


async def test_grouped_unexpected_exception_does_not_leak_or_abort(tmp_path):
    """A raised exception becomes a generic per-section error; siblings still run."""
    a, b = _two_codebases(tmp_path)

    async def search(query, skip_cache=False):
        if a in query.path:
            raise RuntimeError("boom-internal-detail")
        return SearchResponse(results=[_result("hit_b.py")])

    with _boundaries(search=AsyncMock(side_effect=search)):
        out = await code_search(query="anything", paths=[a, b])

    assert "Error: search failed; the server log has details" in out
    assert "boom-internal-detail" not in out  # internal detail not leaked to caller
    assert "hit_b.py" in out


async def test_every_codebase_failing_is_an_error(tmp_path, tool_error):
    """It used to look like an ordinary result to the client."""
    a, b = _two_codebases(tmp_path)
    for global_ranking in (False, True):
        with _boundaries(offline="repo_"):
            code, message = tool_error(
                await code_search(query="q", paths=[a, b], global_ranking=global_ranking)
            )
        assert code == "qdrant_error" and a in message and b in message


# --------------------------------------------------------------------------- #
# global_ranking behaviour
# --------------------------------------------------------------------------- #


async def test_global_ranking_merges_and_tags_sources(tmp_path):
    """Results merge into one ranked list, each tagged with its source codebase."""
    a, b = _two_codebases(tmp_path)

    async def search_codebase(codebase_path, **kwargs):
        if a in codebase_path:
            return [_result("a1.py", 0.9, name="alpha"), _result("a2.py", 0.5, name="beta")]
        return [_result("b1.py", 0.8, name="gamma")]

    with _boundaries(search_codebase=AsyncMock(side_effect=search_codebase)):
        out = await code_search(query="anything", paths=[a, b], global_ranking=True)

    assert "=== " not in out  # single global list, not per-codebase sections
    assert "alpha" in out and "beta" in out and "gamma" in out
    assert f"({a})" in out and f"({b})" in out  # source tags
    assert "score" not in out  # scores of different codebases are not comparable
    # Each codebase's rank-1 (alpha, gamma) outranks the rank-2 result (beta).
    assert out.index("alpha") < out.index("beta")
    assert out.index("gamma") < out.index("beta")


@pytest.mark.parametrize("global_ranking", [True, False])
async def test_text_says_when_a_multi_search_is_truncated(global_ranking, tmp_path):
    a, b = _two_codebases(tmp_path)
    hit = _result("f.py")
    search = AsyncMock(return_value=SearchResponse(results=[hit], truncated=True))
    with _boundaries(search=search, search_codebase=AsyncMock(return_value=[hit])):
        out = await code_search("q", paths=[a, b], global_ranking=global_ranking, limit=1)
    assert out.count("increase limit") == (1 if global_ranking else 2)


async def test_global_ranking_dedupes_nested_codebase(tmp_path):
    """The same physical file indexed under a parent and a nested repo collapses to one."""
    parent = tmp_path / "parent"
    sub = parent / "sub"
    sub.mkdir(parents=True)

    async def search_codebase(codebase_path, **kwargs):
        if codebase_path == str(sub):
            return [_result("x.py", 0.9, name="dup")]
        return [_result("sub/x.py", 0.7, name="dup")]

    with _boundaries(search_codebase=AsyncMock(side_effect=search_codebase)):
        out = await code_search(
            query="anything",
            paths=[str(parent), str(sub)],
            global_ranking=True,
            output_format="json",
        )
    assert len(json.loads(out)["results"]) == 1  # deduped: parent/sub/x.py appears once


async def test_global_file_ranking_dedupes_different_winning_spans(tmp_path):
    parent = tmp_path / "repo"
    nested = parent / "nested"
    nested.mkdir(parents=True)

    async def search_codebase(codebase_path, **kwargs):
        if codebase_path == str(nested):
            return [_result("a.py", point_type="file", start_byte=100)]
        return [_result("nested/a.py", point_type="file", start_byte=0)]

    with _boundaries(search_codebase=AsyncMock(side_effect=search_codebase)):
        out = await code_search(
            "q",
            paths=[str(parent), str(nested)],
            mode="file",
            limit=1,
            global_ranking=True,
            output_format="json",
        )
    data = json.loads(out)
    assert not data["truncated"]
    assert data["results"][0]["rrf_score"] == round(2 / 61, 6)


async def test_global_ranking_keeps_segments_that_share_a_line(tmp_path):
    """Minified or one-line code has many, and only their byte offsets differ."""
    a, b = _two_codebases(tmp_path)
    segments = [
        _result("one.py", name=f"part{i}", end_line=1, start_byte=i * 40, end_byte=i * 40 + 39)
        for i in range(3)
    ]
    found = {a: segments, b: []}

    async def search_codebase(codebase_path, **kwargs):
        return found[codebase_path]

    with _boundaries(search_codebase=AsyncMock(side_effect=search_codebase)):
        out = await code_search(
            query="anything", paths=[a, b], global_ranking=True, output_format="json"
        )
    assert [hit["name"] for hit in json.loads(out)["results"]] == ["part0", "part1", "part2"]


@pytest.mark.parametrize("global_ranking", [False, True])
async def test_json_tells_what_the_paths_are_relative_to(tmp_path, global_ranking):
    """The named directory can be part of a codebase, whose index the paths belong to."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    sources = {str(root / "src"): str(root), str(tmp_path / "other"): str(tmp_path / "other")}
    hit = AsyncMock(return_value=[_result("src/f.py")])
    search = AsyncMock(return_value=SearchResponse(results=[_result("src/f.py")]))
    with _boundaries(search=search, search_codebase=hit, indexed=[str(root)]):
        out = await code_search(
            query="q", paths=list(sources), global_ranking=global_ranking, output_format="json"
        )
    results = json.loads(out)["results"]
    assert {hit["source"]: hit["root"] for hit in results} == sources


async def test_global_ranking_json_shape_and_skipped(tmp_path):
    """JSON output carries rank/source/scores and lists skipped codebases."""
    a, b = _two_codebases(tmp_path)
    search_codebase = AsyncMock(return_value=[_result("a1.py", name="alpha")])
    with _boundaries(search_codebase=search_codebase, offline="repo_b"):
        out = await code_search(
            query="anything", paths=[a, b], global_ranking=True, output_format="json"
        )
        text = await code_search(query="anything", paths=[a, b], global_ranking=True)

    data = json.loads(out)
    (top,) = data["results"]
    assert top["source"] == a and top["rank"] == 1
    assert "rrf_score" in top and "score" in top
    assert [s["path"] for s in data["skipped"]] == [b]
    assert f"[skipped {b}: Qdrant is unavailable" in text


async def test_global_ranking_failures_keep_input_order(tmp_path):
    """``a`` indexes fine but fails in the search phase; ``b`` fails in the index phase."""
    a, b = _two_codebases(tmp_path)
    c = tmp_path / "other"
    c.mkdir()

    async def search_codebase(codebase_path, **kwargs):
        if codebase_path == a:
            raise RuntimeError("internal detail")
        return []

    with _boundaries(search_codebase=AsyncMock(side_effect=search_codebase), offline="repo_b"):
        out = await code_search(
            query="anything", paths=[a, b, str(c)], global_ranking=True, output_format="json"
        )
    data = json.loads(out)
    assert [s["path"] for s in data["skipped"]] == [a, b]  # input order, not phase order
    assert "internal detail" not in out  # raw exception detail not leaked


async def test_global_ranking_warns_once_about_keyword_only_results(tmp_path):
    a, b = _two_codebases(tmp_path)
    with _boundaries(
        search_codebase=AsyncMock(return_value=[_result("x.py", degraded=True)]),
        embedding_error=EmbeddingUnavailableError("http://e", 1.0),
    ):
        text = await code_search(query="q", paths=[a, b], global_ranking=True)
        data = json.loads(
            await code_search(query="q", paths=[a, b], global_ranking=True, output_format="json")
        )
    assert text.startswith("[results use keyword matching only") and text.count("[results") == 1
    assert [note for note in data["notes"] if "keyword matching only" in note] == data["notes"]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #


def test_global_key_collapses_same_physical_file():
    parent = MultiSearchSection(path="/a/b", source="parent")
    sub = MultiSearchSection(path="/a/b/sub", source="sub")
    in_parent = _SourcedResult(parent, _result("sub/x.py"))
    in_sub = _SourcedResult(sub, _result("x.py"))
    assert _global_key(in_parent) == _global_key(in_sub)
    for different in (
        _result("y.py"),
        _result("x.py", point_type="file"),
        _result("x.py", end_line=6),
        _result("x.py", start_byte=9),
        _result("x.py", end_byte=9),
    ):
        assert _global_key(in_sub) != _global_key(_SourcedResult(sub, different))
