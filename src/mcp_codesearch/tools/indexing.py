"""MCP adapters for index status and maintenance."""

from __future__ import annotations

from mcp.types import ToolAnnotations
from vector_core import validate_limit
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_codesearch.app import READ_ONLY, mcp
from mcp_codesearch.ops import indexing as ops
from mcp_codesearch.ops.models import IndexInfo, OpError
from mcp_codesearch.ops.reports import format_preview, format_status, format_vocab_report
from mcp_codesearch.tools._errors import tool_error_handler


@mcp.tool(structured_output=False, annotations=READ_ONLY)
@wrap_mcp_error_envelope
@tool_error_handler
async def index_status(path: str = ".") -> str:
    """Show a codebase's file count, pending changes, and embedding identity."""
    status = await ops.run_index_status(path)
    return format_status(status, "Run index_codebase or code_search to index it.")


# Everything it replaces is derived from the source files, which it never changes.
@mcp.tool(
    structured_output=False,
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@wrap_mcp_error_envelope
@tool_error_handler
async def index_codebase(
    path: str = ".",
    force: bool = False,
    dry_run: bool = False,
    show_files: bool = False,
    limit: int = 50,
    repair_vocab: bool = False,
    apply: bool = False,
    full: bool = False,
) -> str:
    """Update an index, rebuild with force, or preview with dry_run.

    Preview can list up to limit files with show_files. Alternatively, use
    repair_vocab for a global vocabulary audit, apply to fix mismatches, and
    full with apply to rebuild all contributions.
    """
    if sum((force, dry_run, repair_vocab)) > 1:
        raise OpError("force, dry_run, and repair_vocab are mutually exclusive", "invalid_input")
    if not dry_run and (show_files or limit != 50):
        raise OpError("show_files and limit require dry_run", "invalid_input")
    if not repair_vocab and (apply or full):
        raise OpError("apply and full require repair_vocab", "invalid_input")
    if repair_vocab:
        if path != ".":
            raise OpError("repair_vocab is global and does not accept a path", "invalid_input")
        stats = await ops.run_repair_vocabulary(repair=apply, full=full)
        return format_vocab_report(stats, apply)
    if dry_run:
        preview = await ops.run_preview_index(path)
        return format_preview(preview, show_files, validate_limit(limit, default=50))

    result = await ops.run_index(path, force=force)
    if not force:
        info = IndexInfo(result.files_indexed, result.chunks_indexed, result.stats)
        return f"{result.path}: {info.note}" if info.changed else f"Index up to date: {result.path}"
    head = (
        f"Re-indexed {result.path}:\n"
        f"  Files: {result.files_indexed}\n"
        f"  Chunks: {result.chunks_indexed}"
    )
    if not result.stats:
        return head
    langs = sorted(result.stats.languages.items())
    lang_lines = "\n".join(f"    {lang}: {count} files" for lang, count in langs)
    return f"{head}\n  Time: {result.stats.indexing_time_ms}ms\n  Languages:\n{lang_lines}"
