"""MCP adapter for semantic search."""

from __future__ import annotations

from typing import Literal

from vector_core.mcp import wrap_mcp_error_envelope

from mcp_codesearch.app import READ_ONLY, mcp
from mcp_codesearch.ops import search as ops
from mcp_codesearch.ops.models import MultiSearchOpResult, OpError
from mcp_codesearch.ops.reports import hit_fields, multiple_hits
from mcp_codesearch.tools._errors import tool_error_handler
from mcp_codesearch.tools._format import (
    TRUNCATED,
    OutputFormat,
    format_results,
    notes_for,
    render_json,
    render_result,
    with_notes,
)


@mcp.tool(structured_output=False, annotations=READ_ONLY)
@wrap_mcp_error_envelope
@tool_error_handler
async def code_search(
    query: str,
    path: str = ".",
    paths: list[str] | None = None,
    global_ranking: bool = False,
    since: str | None = None,
    mode: Literal["file", "chunk", "both"] = "both",
    limit: int = 10,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_paths: list[str] | None = None,
    output_format: OutputFormat = "text",
) -> str:
    """Search code by meaning, automatically updating the index.

    A query can include fn:NAME, class:NAME, path:PART, -path:PART, file:GLOB and
    scope:function|class|test|impl. A phrase in double quotes, alone or with these
    filters, matches exactly. language is a name or file extension: python or ts.

    path defaults to the Git root. Use paths for several codebases, with
    global_ranking for one ranking of them all. since limits the search to files
    changed since a revision (main, HEAD~10, @{u}), a date (2026-12-01) or a time
    (3.days.ago), uncommitted and untracked ones included. path_prefix is a
    directory or file below path.
    """
    if paths is not None:
        if path != ".":
            raise OpError("give either path or paths, not both", "invalid_input")
        if since is not None or path_prefix is not None or exclude_paths is not None:
            raise OpError(
                "since, path_prefix and exclude_paths need a single path, not paths",
                "invalid_input",
            )
        found = await ops.run_search_multiple(
            query, paths, mode=mode, limit=limit, language=language, global_ranking=global_ranking
        )
        return _render_multiple(found, output_format)
    if global_ranking:
        raise OpError("global_ranking needs paths", "invalid_input")

    if since is None:
        result = await ops.run_code_search(
            query,
            path,
            mode=mode,
            limit=limit,
            language=language,
            path_prefix=path_prefix,
            exclude_paths=exclude_paths,
        )
        return render_result(path, result, output_format)

    changed = await ops.run_search_changed(
        query,
        path,
        since=since,
        mode=mode,
        limit=limit,
        language=language,
        path_prefix=path_prefix,
        exclude_paths=exclude_paths,
    )
    n_files = len(changed.changed_files)
    return render_result(
        path,
        changed,
        output_format,
        heading=f"Found {len(changed.results)} result(s) in {n_files} changed files "
        f"(since {since!r}):",
        empty=ops.changed_no_match_message(changed, "index_codebase(force=True)"),
        since=since,
        changed_files=n_files,
    )


def _render_multiple(found: MultiSearchOpResult, output_format: OutputFormat) -> str:
    """Render hits in several codebases, one after the other or in a single ranking."""
    if output_format != "json" and not found.global_ranking:
        return "\n\n".join(
            f"=== {s.source} ===\n"
            + (
                f"Error: {s.error.mcp_message}\n"
                if s.error
                else render_result(s.source, s, output_format)
            )
            for s in found.sections
        )

    failed = [(source, error.mcp_message) for source, error in found.failed]
    notes = [found.warning] if found.warning else []
    notes += [
        f"{s.source}: {note}"
        for s in found.sections
        if s.error is None
        for note in notes_for(s.source, s)
        if note != found.warning
    ]
    if output_format == "json":
        return render_json(
            [hit_fields(result, **extra) for _root, result, extra in multiple_hits(found)],
            truncated=found.truncated,
            notes=notes,
            skipped=[{"path": source, "error": message} for source, message in failed],
        )
    notes += [f"skipped {source}: {message}" for source, message in failed]
    if found.truncated:
        notes.append(TRUNCATED)
    body = format_results(
        [h.result for h in found.hits], output_format, sources=[h.source for h in found.hits]
    )
    return with_notes(notes, body)
