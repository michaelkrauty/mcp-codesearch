"""Core search operations.

Tools:
- code_search: Semantic code search with auto-indexing
- search_multiple: Search across multiple codebases
- search_changed: Search only in files changed since a commit

Thin MCP wrappers over :mod:`mcp_codesearch.ops.search`; output text is unchanged.
"""

from __future__ import annotations

import json
from typing import Literal

from mcp_codesearch.app import mcp
from mcp_codesearch.helpers import (
    auto_index,
    brief_index_message,
    format_index_message,
)
from mcp_codesearch.ops import search as ops
from mcp_codesearch.ops._common import Deps
from mcp_codesearch.ops.models import GlobalSearchHit, MultiSearchSection, OpError
from mcp_codesearch.ops.search import (  # noqa: F401 - re-exported for compatibility
    _changed_files_since,
    _first_line,
    _global_key,
    _SourcedResult,
)
from mcp_codesearch.search.query import format_results, search_codebase
from mcp_codesearch.singletons import (
    get_embedder,
    get_global_vocab,
    get_indexing_service,
    get_search_service,
    get_storage,
)
from mcp_codesearch.tools._errors import tool_error_handler


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_storage=get_storage,
        get_embedder=get_embedder,
        get_global_vocab=get_global_vocab,
        get_indexing_service=get_indexing_service,
        get_search_service=get_search_service,
        auto_index=auto_index,
        search_codebase=search_codebase,
        changed_files_since=_changed_files_since,
    )


@mcp.tool()
@tool_error_handler
async def code_search(
    query: str,
    path: str = ".",
    mode: Literal["file", "chunk", "both"] = "both",
    limit: int = 10,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_paths: list[str] | None = None,
    output_format: Literal["text", "json", "markdown"] = "text",
) -> str:
    """
    Semantic code search. Auto-indexes on first use, incrementally updates thereafter.

    Args:
        query: Natural language description of what you're looking for.
               Supports special syntax:
               - function:name or fn:name - search for specific function
               - class:name or cls:name - search for specific class
               - struct:name - search for specific struct (Rust, C, Go)
               - path:prefix - filter to paths starting with prefix
               - -path:pattern - exclude paths containing pattern
        path: Root path of codebase (defaults to current directory)
        mode: "file", "chunk" (function/class level), or "both" (combined)
        limit: Max results to return (default 10)
        language: Filter by language (python, typescript, etc.)
        path_prefix: Only return results from paths starting with prefix (e.g., "src/")
        exclude_paths: Exclude paths containing these strings (e.g., ["test", "vendor"])
        output_format: Output format - "text", "json", or "markdown"

    Returns:
        Formatted search results with file paths and relevant code
    """
    try:
        result = await ops.run_code_search(
            query,
            path,
            mode=mode,
            limit=limit,
            language=language,
            path_prefix=path_prefix,
            exclude_paths=exclude_paths,
            output_format=output_format,
            deps=_deps(),
        )
    except OpError as e:
        return e.for_mcp()
    index = result.index
    index_msg = format_index_message(index.files_indexed, index.chunks_indexed, index.stats)
    return index_msg + result.response.to_output()


@mcp.tool()
@tool_error_handler
async def search_multiple(
    query: str,
    paths: list[str],
    mode: Literal["file", "chunk", "both"] = "both",
    limit: int = 10,
    language: str | None = None,
    output_format: Literal["text", "json", "markdown"] = "text",
    global_ranking: bool = False,
) -> str:
    """
    Search across multiple codebases concurrently.

    Each codebase is indexed (incrementally, when needed) and searched in parallel, so
    overall latency is bounded by the slowest codebase rather than the sum of them all.

    Args:
        query: Natural language description of what you're looking for
        paths: List of codebase paths to search (e.g., ["./repo1", "./repo2"])
        mode: "file" for file-level, "chunk" for function/class level, "both" for combined
        limit: Max results per codebase (also the cap on fused results when
            global_ranking is True)
        language: Filter by language (python, typescript, etc.)
        output_format: Output format - "text", "json", or "markdown"
        global_ranking: When False (default), results are grouped under one
            "=== path ===" section per codebase. When True, results from every codebase
            are merged into a single list ranked across codebases with Reciprocal Rank
            Fusion and tagged by their source codebase — answering "across all my repos,
            where is the best match?". RRF fuses by rank position, so it is robust to the
            fact that raw similarity scores from different collections are not directly
            comparable.

    Returns:
        Results grouped per codebase (default) or a single globally-ranked list.
    """
    try:
        result = await ops.run_search_multiple(
            query,
            paths,
            mode=mode,
            limit=limit,
            language=language,
            output_format=output_format,
            global_ranking=global_ranking,
            deps=_deps(),
        )
    except OpError as e:
        return e.for_mcp()
    if global_ranking:
        return _format_global(result.hits, output_format, result.skipped)
    return "\n\n".join(_format_section(section) for section in result.sections)


def _format_section(section: MultiSearchSection) -> str:
    """Render one codebase's ``=== path ===`` block."""
    if section.error is not None:
        return f"=== {section.path} ===\n{section.error.for_mcp()}\n"
    head = f"=== {section.path} ==="
    index = section.index
    if index.changed and index.stats:
        head += (
            f" [Indexed {index.files_indexed} files, {index.chunks_indexed} chunks "
            f"in {index.stats.indexing_time_ms}ms]"
        )
    # ``formatted`` reads "No results found." for an empty result set and, unlike
    # ``results``, is populated for cache hits too.
    return f"{head}\n{section.formatted}"


def _format_global(
    hits: list[GlobalSearchHit],
    output_format: str,
    errors: list[tuple[str, str]],
) -> str:
    """Render globally-ranked results, each tagged with its source codebase."""
    if output_format == "json":
        return _format_global_json(hits, errors)

    if not hits:
        body = "No results found."
    elif output_format == "markdown":
        body = _format_global_markdown(hits)
    else:
        body = _format_global_text(hits)

    if errors:
        skipped = "\n".join(f"  \u2022 {path}: {reason}" for path, reason in errors)
        body += f"\n\n[Skipped {len(errors)} codebase(s):\n{skipped}\n]"
    return body


def _format_global_json(hits: list[GlobalSearchHit], errors: list[tuple[str, str]]) -> str:
    payload: dict[str, object] = {
        "results": [
            {
                "rank": h.rank,
                "source": h.source,
                "path": h.result.path,
                "score": round(h.result.score, 4),
                "rrf_score": round(h.rrf_score, 6),
                "type": h.result.point_type,
                "language": h.result.language,
                "name": h.result.name,
                "start_line": h.result.start_line,
                "end_line": h.result.end_line,
                "content": h.result.content,
            }
            for h in hits
        ]
    }
    if errors:
        payload["skipped"] = [{"path": path, "error": reason} for path, reason in errors]
    return json.dumps(payload, indent=2)


def _format_global_text(
    hits: list[GlobalSearchHit],
    summary_length: int = 150,
    content_length: int = 300,
) -> str:
    lines: list[str] = []
    for h in hits:
        r, rank, src = h.result, h.rank, h.source
        if r.point_type == "file":
            lines.append(f"{rank}. [{r.language}] ({src}) {r.path}")
            if r.summary:
                lines.append(f"   {r.summary[:summary_length]}...")
            if r.line_count is not None:
                lines.append(f"   ({r.line_count} lines)")
        else:
            name = r.name or "unnamed"
            lines.append(f"{rank}. [{r.language}] ({src}) {r.path}:{r.start_line}-{r.end_line}")
            lines.append(f"   {r.chunk_type}: {name}")
            if r.content:
                preview = r.content[:content_length].replace("\n", " ")
                lines.append(f"   {preview}...")
        lines.append("")
    return "\n".join(lines)


def _format_global_markdown(
    hits: list[GlobalSearchHit],
    summary_length: int = 150,
    content_length: int = 300,
) -> str:
    lines: list[str] = []
    for h in hits:
        r, rank, src = h.result, h.rank, h.source
        if r.point_type == "file":
            lines.append(f"### {rank}. `{r.path}` [{r.language}] \u2014 _{src}_")
            if r.summary:
                lines.append(f"> {r.summary[:summary_length]}...")
            if r.line_count is not None:
                lines.append(f"*{r.line_count} lines*")
        else:
            name = r.name or "unnamed"
            lines.append(
                f"### {rank}. `{r.path}:{r.start_line}-{r.end_line}` [{r.language}] \u2014 _{src}_"
            )
            lines.append(f"**{r.chunk_type}**: `{name}`")
            if r.content:
                preview = r.content[:content_length].replace("\n", "\n> ")
                lines.append(f"```{r.language}\n{preview}\n```")
        lines.append("")
    return "\n".join(lines)


@mcp.tool()
@tool_error_handler
async def search_changed(
    query: str,
    path: str = ".",
    since: str = "HEAD~10",
    limit: int = 10,
    output_format: Literal["text", "json", "markdown"] = "text",
) -> str:
    """
    Search only in files that have changed since a given commit or time.

    The changed-file set is pushed into the retrieval layer as a Qdrant
    payload filter, so ranking happens within the changed files only and
    a match cannot be lost below a candidate pool. For very large change
    sets (over 500 files) the tool falls back to post-filtering a
    bounded candidate pool to keep filter payloads small.

    Args:
        query: Natural language description of what you're looking for
        path: Root path of git repository (defaults to current directory)
        since: Git revision or time to compare against (e.g., "HEAD~10", "main", "3.days.ago")
        limit: Max results to return (default 10)
        output_format: Output format - "text" (default), "json", or "markdown"

    Returns:
        Search results filtered to changed files
    """
    try:
        result = await ops.run_search_changed(query, path, since=since, limit=limit, deps=_deps())
    except OpError as e:
        return e.for_mcp()
    if not result.changed_files:
        return f"No files changed since '{since}'."
    index_msg = brief_index_message(result.index)
    if not result.results:
        return index_msg + ops.changed_no_match_message(result, "force_reindex")
    header = (
        f"Found {len(result.results)} result(s) in {len(result.changed_files)} "
        f"changed files (since '{since}'):\n\n"
    )
    return index_msg + header + format_results(result.results, output_format=output_format)
