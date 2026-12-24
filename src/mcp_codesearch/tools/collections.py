"""MCP adapter for collection management."""

from __future__ import annotations

from typing import Literal

from mcp.types import ToolAnnotations
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_codesearch.app import mcp
from mcp_codesearch.ops import collections as ops
from mcp_codesearch.ops.models import OpError
from mcp_codesearch.ops.reports import format_cleanup, format_collections, format_retire
from mcp_codesearch.tools._errors import tool_error_handler

_APPLY_HINT = "Run again with dry_run=False to delete."


@mcp.tool(
    structured_output=False,
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
@wrap_mcp_error_envelope
@tool_error_handler
async def manage_collections(
    action: Literal["list", "delete", "cleanup", "retire"] = "list",
    path: str = "",
    collection_id: str = "",
    fingerprint: str = "",
    dry_run: bool = True,
) -> str:
    """List indexes, delete one by path or collection_id, or clean up orphans.

    Retire an inactive generation by fingerprint. Delete, cleanup and retire only
    preview by default; use dry_run=False to apply.
    """
    if action != "delete" and (path or collection_id):
        raise OpError("path and collection_id are only for the delete action", "invalid_input")
    if action != "retire" and fingerprint:
        raise OpError("fingerprint is only for the retire action", "invalid_input")
    if action == "list":
        entries = await ops.run_list_collections()
        return format_collections(entries, 'manage_collections(action="cleanup")')
    if action == "delete":
        index = await ops.run_delete_collection(path, collection_id, dry_run=dry_run)
        what = f"the index of {index.target}" if not index.by_id else f"collection {index.target}"
        return (
            f"Deleted {what}" if index.deleted else f"Dry run: would delete {what}. {_APPLY_HINT}"
        )
    if action == "cleanup":
        return format_cleanup(await ops.run_cleanup_orphans(dry_run=dry_run), _APPLY_HINT)
    if action == "retire":
        if not fingerprint:
            raise OpError("the retire action needs a fingerprint", "invalid_input")
        plan = await ops.run_retire_embedding_generation(fingerprint, dry_run=dry_run)
        return format_retire(plan, fingerprint, dry_run, _APPLY_HINT)
    raise OpError(f"unknown action {action!r}", "invalid_input")
