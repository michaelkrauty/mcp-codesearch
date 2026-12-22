"""Index management operations.

Tools:
- index_status: Check indexing status for a codebase
- force_reindex: Force complete re-indexing of a codebase
- preview_index: Preview what would be indexed without actually indexing
- repair_vocabulary: Audit or repair sparse-vocabulary consistency

Thin MCP wrappers over :mod:`mcp_codesearch.ops.indexing`; output text is unchanged.
"""

from __future__ import annotations

from vector_core import validate_limit

from mcp_codesearch.app import mcp
from mcp_codesearch.ops import indexing as ops
from mcp_codesearch.ops._common import Deps
from mcp_codesearch.ops.models import OpError
from mcp_codesearch.ops.reports import format_preview, format_status, format_vocab_report
from mcp_codesearch.singletons import get_indexing_service, get_search_service
from mcp_codesearch.tools._errors import tool_error_handler


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(get_indexing_service=get_indexing_service, get_search_service=get_search_service)


@mcp.tool()
@tool_error_handler
async def index_status(path: str = ".") -> str:
    """
    Check indexing status for a codebase.

    Args:
        path: Root path of codebase

    Returns:
        Status info: file count, last indexed, pending changes, embedding identity
    """
    try:
        status = await ops.run_index_status(path, deps=_deps())
    except OpError as e:
        return e.for_mcp()
    return format_status(status, "Run code_search to auto-index.")


@mcp.tool()
@tool_error_handler
async def force_reindex(path: str = ".") -> str:
    """
    Force complete re-indexing of a codebase.

    Args:
        path: Root path of codebase

    Returns:
        Indexing result summary
    """
    try:
        result = await ops.run_index(path, force=True, deps=_deps())
    except OpError as e:
        return e.for_mcp()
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


@mcp.tool()
@tool_error_handler
async def repair_vocabulary(repair: bool = False, full: bool = False) -> str:
    """Audit or repair codesearch's global sparse vocabulary.

    Qdrant file and chunk points are authoritative. The audit compares their
    counts with each collection's registered vocabulary contribution and finds
    registrations whose Qdrant collection no longer exists. With ``repair``
    enabled, mismatched contributions are reconstructed from stored sparse
    vectors and stale registrations are removed. Vocabulary reconstruction does
    not rewrite Qdrant; recovery of a pending interrupted operation may finish
    its recorded deletion or clear an ambiguously partial path before rebuilding
    the contribution.
    ``full`` re-registers every live collection and also requires ``repair``;
    use it to correct token-frequency drift that happens to preserve the count.
    Collections are processed safely one at a time; if indexing changes the
    collection set concurrently, run the audit again for a point-in-time report.
    """
    try:
        stats = await ops.run_repair_vocabulary(repair=repair, full=full, deps=_deps())
    except OpError as e:
        return e.for_mcp()
    return format_vocab_report(stats, repair)


@mcp.tool()
@tool_error_handler
async def preview_index(
    path: str = ".",
    show_files: bool = False,
    limit: int = 50,
) -> str:
    """
    Preview what would be indexed without actually indexing.

    Args:
        path: Root path of codebase
        show_files: If True, list individual file paths
        limit: Max files to show when show_files=True

    Returns:
        Summary of what would be indexed
    """
    limit = validate_limit(limit, default=50)
    try:
        result = await ops.run_preview_index(path)
    except OpError as e:
        return e.for_mcp()
    return format_preview(result, show_files, limit)
