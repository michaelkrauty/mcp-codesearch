"""MCP adapter for collection management."""

from __future__ import annotations

from typing import Literal

from mcp_codesearch.app import mcp
from mcp_codesearch.ops import collections as ops
from mcp_codesearch.ops._common import Deps
from mcp_codesearch.ops.collections import (  # noqa: F401 - re-exported for compatibility
    _COLLECTION_ID_PATTERN,
    _classify_for_cleanup,
)
from mcp_codesearch.ops.models import OpError
from mcp_codesearch.ops.reports import format_cleanup, format_collections, format_retire
from mcp_codesearch.singletons import (
    get_indexing_service,
    get_search_service,
    get_storage,
)
from mcp_codesearch.tools._errors import tool_error_handler


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_storage=get_storage,
        get_indexing_service=get_indexing_service,
        get_search_service=get_search_service,
        classify_for_cleanup=_classify_for_cleanup,
    )


@mcp.tool()
@tool_error_handler
async def manage_collections(
    action: Literal["list", "delete", "cleanup", "retire"] = "list",
    path: str = "",
    collection_id: str = "",
    fingerprint: str = "",
    dry_run: bool = True,
) -> str:
    """List indexes, delete one by path or collection_id, or clean up orphans.

    Retire an inactive generation by fingerprint. Cleanup and retire preview
    by default; use dry_run=False to apply. Delete acts immediately.
    """
    try:
        if action != "delete" and (path or collection_id):
            raise OpError(
                "Error: path and collection_id are only for the delete action.", "validation"
            )
        if action != "retire" and fingerprint:
            raise OpError("Error: fingerprint is only for the retire action.", "validation")
        if action == "list":
            result = await ops.run_list_collections(deps=_deps())
            return format_collections(result, 'manage_collections(action="cleanup")')
        if action == "delete":
            return await _delete(path, collection_id)
        if action == "cleanup":
            cleanup = await ops.run_cleanup_orphans(dry_run=dry_run, deps=_deps())
            return format_cleanup(cleanup, "Run again with dry_run=False to delete.")
        if action == "retire":
            if not fingerprint:
                raise OpError("Error: retire requires a fingerprint.", "validation")
            plan = await ops.run_retire_embedding_generation(
                fingerprint, dry_run=dry_run, deps=_deps()
            )
            return format_retire(
                plan, fingerprint, dry_run, "Run again with dry_run=False to delete."
            )
        return f"Error: unknown collection action {action!r}."
    except OpError as e:
        return e.for_mcp()


async def _delete(path: str, collection_id: str) -> str:
    result = await ops.run_delete_collection(path, collection_id, deps=_deps())
    if result.by_id:
        verdict = "Deleted collection" if result.deleted else "Collection not found"
    else:
        verdict = "Deleted index for" if result.deleted else "No index found for"
    return f"{verdict}: {result.target}"
