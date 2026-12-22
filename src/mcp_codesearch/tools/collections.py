"""Collection management operations.

Tools:
- list_collections: List all indexed codebases
- delete_collection: Delete index for a codebase
- cleanup_orphans: Find and delete orphaned collections
- retire_embedding_generation: Remove a retained embedding generation

Thin MCP wrappers over :mod:`mcp_codesearch.ops.collections`; output text is unchanged.
"""

from __future__ import annotations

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
async def list_collections() -> str:
    """
    List all indexed codebases.

    Returns:
        List of collection names and their codebase paths
    """
    result = await ops.run_list_collections(deps=_deps())
    return format_collections(result, "cleanup_orphans()")


@mcp.tool()
@tool_error_handler
async def delete_collection(
    path: str = "", collection_id: str = ""
) -> str:
    """
    Delete index for a codebase.

    Args:
        path: Root path of codebase to remove from index
        collection_id: Direct collection ID ("csg_<fingerprint>_<hash>") for orphan cleanup

    Returns:
        Confirmation message

    Note:
        Use collection_id to delete orphaned collections that show as "unknown" in list_collections.
        Either path or collection_id must be provided, but not both.
    """
    try:
        result = await ops.run_delete_collection(path, collection_id, deps=_deps())
    except OpError as e:
        return e.for_mcp()
    if result.by_id:
        verdict = "Deleted collection" if result.deleted else "Collection not found"
    else:
        verdict = "Deleted index for" if result.deleted else "No index found for"
    return f"{verdict}: {result.target}"


@mcp.tool()
@tool_error_handler
async def cleanup_orphans() -> str:
    """
    Find and delete orphaned collections whose codebase directory is gone.

    A collection is deleted only when its codebase path is known and confirmed
    absent on disk. Collections whose path cannot be determined (no stored or
    inferable path, or a backend error reading it) or whose path is currently
    inaccessible (for example on an unmounted removable or network volume) are
    kept and reported as skipped, never deleted, so a temporarily unavailable
    codebase is not mistaken for a deleted one. Run this while any removable or
    network volumes holding indexed codebases are mounted.

    Returns:
        Summary of cleaned up, skipped, and remaining collections
    """
    return format_cleanup(await ops.run_cleanup_orphans(deps=_deps()))


@mcp.tool()
@tool_error_handler
async def retire_embedding_generation(fingerprint: str, dry_run: bool = True) -> str:
    """
    Remove all data of an embedding generation that is no longer used.

    Deletes its collections, sparse vocabulary, and journal entries. The active
    generation is refused, and if any collection or lock in the generation is
    in use, nothing is deleted so collections and vocabulary stay consistent.
    Stop servers still configured for the generation first.

    Args:
        fingerprint: 64-character identity from a "csg_<fingerprint>_<hash>" collection name
        dry_run: Only report what would be removed (default)

    Returns:
        Summary of what was, or would be, removed
    """
    try:
        result = await ops.run_retire_embedding_generation(
            fingerprint, dry_run=dry_run, deps=_deps()
        )
    except OpError as e:
        return e.for_mcp()
    return format_retire(result, fingerprint, dry_run, "Run again with dry_run=False to delete.")
