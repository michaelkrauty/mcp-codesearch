"""Rendering of search results for MCP clients: text, Markdown, or one JSON object."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from vector_core.cli_utils import make_list_envelope

from mcp_codesearch.ops.reports import code_fence, hit_fields

if TYPE_CHECKING:
    from mcp_codesearch.ops.models import SearchOpResult
    from mcp_codesearch.storage.qdrant import SearchResult

OutputFormat = Literal["text", "json", "markdown"]
TRUNCATED = "results truncated; increase limit for more"


def notes_for(path: str, result: SearchOpResult) -> list[str]:
    """What a reader of the results should know, most important first."""
    scope = ""
    if result.prefix:
        scope = f"searched {result.prefix}/ in {result.path}, which paths are relative to"
    elif os.path.realpath(os.path.expanduser(path)) != result.path:
        scope = f"paths are relative to {result.path}"
    language = result.inferred_language
    hint = f"query suggests {language} code; add language={language!r} to filter"
    notes = (result.warning, scope, result.index.note, hint if language else "")
    return [note for note in notes if note]


def with_notes(notes: Sequence[str], body: str) -> str:
    """Put notes in brackets above a text."""
    return "\n".join([*(f"[{note}]" for note in notes), *([""] if notes else []), body])


def render_json(
    results: list[dict[str, Any]], *, truncated: bool, notes: Sequence[str], **details: Any
) -> str:
    """Render an envelope that is always valid JSON, whatever is in the notes and paths."""
    envelope = make_list_envelope(results, truncated=truncated, notes=list(notes), **details)
    return json.dumps(envelope, ensure_ascii=False, allow_nan=False)


def render_result(
    path: str,
    result: SearchOpResult,
    output_format: OutputFormat,
    *,
    heading: str = "",
    empty: str = "No results found.",
    **details: Any,
) -> str:
    """Render the hits in one codebase. ``details`` are further fields of the JSON object."""
    notes = notes_for(path, result)
    if output_format == "json":
        if not result.results:
            notes.append(empty)
        hits = [hit_fields(r) for r in result.results]
        return render_json(
            hits, truncated=result.truncated, notes=notes, path=result.path, **details
        )
    if result.truncated:
        notes.append(TRUNCATED)
    if not result.results:
        return with_notes(notes, empty)
    body = format_results(result.results, output_format)
    return with_notes(notes, f"{heading}\n\n{body}" if heading else body)


def _preview(text: str, length: int) -> str:
    """The beginning of a text on one line."""
    line = " ".join(text.split())
    return line if len(line) <= length else f"{line[:length]}..."


def format_results(
    results: list[SearchResult],
    output_format: str = "text",
    *,
    sources: Sequence[str] | None = None,
    summary_length: int = 150,
    content_length: int = 300,
) -> str:
    """
    Format hits as a numbered list.

    Args:
        results: Hits, best first
        output_format: "text" (default) or "markdown"
        sources: Codebase of each hit, for a ranking across several
        summary_length: Max chars for file summaries
        content_length: Max chars for chunk content previews
    """
    if not results:
        return "No results found."
    markdown = output_format == "markdown"
    lines = []
    for i, r in enumerate(results):
        source = f"({sources[i]}) " if sources else ""
        span = "" if r.point_type == "file" else f":{r.start_line}-{r.end_line}"
        name = r.name or "unnamed"
        if markdown:
            lines.append(f"### {i + 1}. {source}`{r.path}{span}` [{r.language}]")
        else:
            lines.append(f"{i + 1}. [{r.language}] {source}{r.path}{span}")

        # Scores of different codebases are not comparable.
        details = [] if sources else [f"score: {r.score:.3f}"]
        if r.point_type == "file":
            if r.summary:
                summary = _preview(r.summary, summary_length)
                lines.append(f"> {summary}" if markdown else f"   {summary}")
            if r.line_count is not None:
                details.insert(0, f"{r.line_count} lines")
        else:
            lines.append(
                f"**{r.chunk_type}**: `{name}`" if markdown else f"   {r.chunk_type}: {name}"
            )
            if r.content and markdown:
                lines.append(code_fence(r.content[:content_length], r.language))
            elif r.content:
                lines.append(f"   {_preview(r.content, content_length)}")
        if details:
            text = ", ".join(details)
            lines.append(f"*{text}*" if markdown else f"   ({text})")
        lines.append("")
    return "\n".join(lines)
