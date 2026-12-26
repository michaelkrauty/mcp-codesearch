"""Tests for what the MCP tools return: valid JSON, intact code, and visible warnings."""

from __future__ import annotations

import json
import re
from unittest.mock import AsyncMock

import pytest

from mcp_codesearch.ops.models import (
    ChangedSearchOpResult,
    IndexInfo,
    ReferencesOpResult,
    SearchOpResult,
)
from mcp_codesearch.ops.reports import code_fence
from mcp_codesearch.services.indexing_service import IndexingStats
from mcp_codesearch.storage.qdrant import SearchResult
from mcp_codesearch.tools import search, similar
from mcp_codesearch.tools._format import format_results

INDEX = IndexInfo(2, 5, IndexingStats(files_indexed=2, chunks_indexed=5, languages={"python": 2}))
WARNING = "results use keyword matching only, as the embedding service is unavailable: down"
CODE = "def handle():\n    if ready:\n        return 1\n"


def _hit(**fields: object) -> SearchResult:
    values: dict[str, object] = {
        "path": "src/a.py",
        "score": 0.9,
        "point_type": "chunk",
        "language": "python",
        "chunk_type": "function",
        "name": "handle",
        "start_line": 3,
        "end_line": 5,
        "content": CODE,
    }
    values.update(fields)
    return SearchResult(**values)  # type: ignore[arg-type]


async def _call(monkeypatch, tool: str, output_format: str, path: str, hits, **fields) -> str:
    """Call one tool on a mocked operation whose result has everything there is to report."""
    common = {
        "path": path,
        "index": INDEX,
        "results": hits,
        "truncated": bool(hits),
        "warning": WARNING,
        **fields,
    }
    if tool == "code_search":
        run = AsyncMock(return_value=SearchOpResult(inferred_language="typescript", **common))
        monkeypatch.setattr(search.ops, "run_code_search", run)
        return await search.code_search("q", path, output_format=output_format)
    if tool == "since":
        run = AsyncMock(
            return_value=ChangedSearchOpResult(
                since="main", changed_files={"src/a.py", "b.py"}, searched_files=2, **common
            )
        )
        monkeypatch.setattr(search.ops, "run_search_changed", run)
        return await search.code_search("q", path, since="main", output_format=output_format)
    if tool == "find_similar":
        monkeypatch.setattr(
            similar.ops, "run_find_similar", AsyncMock(return_value=SearchOpResult(**common))
        )
        return await similar.find_similar("x", path, output_format=output_format)
    run = AsyncMock(return_value=ReferencesOpResult(symbol="handle", **common))
    monkeypatch.setattr(similar.ops, "run_find_references", run)
    return await similar.find_references("handle", path, output_format=output_format)


TOOLS = ["code_search", "since", "find_similar", "find_references"]


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("found", [True, False])
async def test_json_output_is_one_envelope(tool, found, monkeypatch, tmp_path):
    """Index notes, counts and tips used to precede the JSON, which then failed to parse."""
    hits = [_hit(), _hit(path="src/b.py")] if found else []
    data = json.loads(await _call(monkeypatch, tool, "json", str(tmp_path), hits))

    assert [r["path"] for r in data["results"]] == [hit.path for hit in hits]
    assert data["truncated"] is found
    assert data["path"] == str(tmp_path)
    assert WARNING in data["notes"]
    assert INDEX.note in data["notes"]
    if tool == "code_search":
        assert any("typescript" in note for note in data["notes"])
    if tool == "since":
        assert (data["since"], data["changed_files"]) == ("main", 2)
    if tool == "find_references":
        assert data["symbol"] == "handle"
    if not found:  # an empty list explains itself, as the text does
        assert data["notes"][-1].startswith("No ")


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("output_format", ["text", "markdown"])
@pytest.mark.parametrize("found", [True, False])
async def test_keyword_only_results_say_so(tool, output_format, found, monkeypatch, tmp_path):
    out = await _call(monkeypatch, tool, output_format, str(tmp_path), [_hit()] if found else [])
    assert out.startswith(f"[{WARNING}]\n")
    assert f"[{INDEX.note}]\n" in out
    assert ("src/a.py" in out) is found
    assert ("increase limit" in out) is found


@pytest.mark.parametrize(
    ("prefix", "note"),
    [
        ("", "[paths are relative to {root}]\n\n"),
        ("src", "[searched src/ in {root}, which paths are relative to]\n\n"),
    ],
)
async def test_paths_of_another_root_are_explained(prefix, note, monkeypatch, tmp_path):
    """Result paths are relative to the index, which can be that of a parent."""
    result = SearchOpResult(path=str(tmp_path), prefix=prefix, results=[_hit()])
    monkeypatch.setattr(similar.ops, "run_find_similar", AsyncMock(return_value=result))
    out = await similar.find_similar("x", str(tmp_path / "src"))
    assert out.startswith(note.format(root=tmp_path) + "1. ")
    if not prefix:
        assert (await similar.find_similar("x", str(tmp_path))).startswith("1. ")


def test_markdown_keeps_code_as_it_is():
    """Each line but the first used to get "> " in front, inside the fence."""
    out = format_results([_hit()], "markdown")
    assert f"```python\n{CODE}\n```" in out
    assert "> " not in out


@pytest.mark.parametrize(
    ("code", "fence"),
    [
        ("plain", "```"),
        ("inline `code`", "```"),
        ("```sh\nls\n```", "````"),
        ("`````\nx\n`````", "``````"),
    ],
)
def test_code_cannot_close_its_own_fence(code, fence):
    assert code_fence(code, "markdown") == f"{fence}markdown\n{code}\n{fence}"


def test_text_and_markdown_describe_the_same_hits():
    summary = "About a.\n\n# Usage\n" + "word " * 50
    file_hit = _hit(point_type="file", summary=summary, line_count=9, content=None)
    for output_format in ("text", "markdown"):
        out = format_results([file_hit, _hit(name=None)], output_format)
        assert "9 lines, score: 0.900" in out
        # On one line, or it would end the Markdown quote and start a heading.
        assert re.search(r"^(   |> )About a\. # Usage [word ]+\.\.\.$", out, re.M)
        assert re.search(r"2\. .*src/a\.py:3-5", out) and "unnamed" in out
    assert format_results([], "markdown") == "No results found."
