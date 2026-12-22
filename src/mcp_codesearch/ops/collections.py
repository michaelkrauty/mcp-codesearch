"""Collection operations: list, delete, orphan cleanup, embedding generation retirement."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp_codesearch.helpers import to_abs_path
from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps
from mcp_codesearch.ops.models import (
    CleanupOrphansResult,
    CollectionEntry,
    CollectionsListResult,
    DeleteCollectionResult,
    OpError,
)

if TYPE_CHECKING:
    from mcp_codesearch.storage.qdrant import QdrantStorage

logger = logging.getLogger(__name__)

# Strict collection ID and generation fingerprint formats, checked with
# fullmatch so a trailing newline cannot slip through.
_COLLECTION_ID_PATTERN = re.compile(r"csg_[a-f0-9]{64}_[a-f0-9]{12}")
_FINGERPRINT_PATTERN = re.compile(r"[0-9a-f]{64}")


async def run_list_collections(*, deps: Deps = DEFAULT_DEPS) -> CollectionsListResult:
    """List indexed codebases for the current embedding identity and retained ones."""
    storage = await deps.storage()
    result = CollectionsListResult()
    for name in await storage.list_collections():
        metadata = await storage.get_metadata(name)
        path = metadata.get("codebase_path") if metadata else None
        if not path:
            path = await storage.infer_codebase_path(name)
        state: Literal["valid", "missing", "orphan"]
        if not path:
            state = "orphan"
        else:
            state = "valid" if Path(path).exists() else "missing"
        result.collections.append(CollectionEntry(name, path or None, state))
    for name in await storage.list_preserved_collections():
        metadata = await storage.get_metadata(name)
        path = metadata.get("codebase_path") if metadata else None
        result.retained.append(CollectionEntry(name, path or None, "retained"))
    return result


async def run_delete_collection(
    path: str = "", collection_id: str = "", *, deps: Deps = DEFAULT_DEPS
) -> DeleteCollectionResult:
    """Delete one codebase's index, by codebase path or by collection ID."""
    if path and collection_id:
        raise OpError(
            "provide either a path or a collection ID, not both",
            "validation",
            mcp_message="Error: Provide either 'path' or 'collection_id', not both.",
        )
    if not path and not collection_id:
        raise OpError(
            "provide a codebase path or a collection ID",
            "validation",
            mcp_message=(
                "Error: Must provide either 'path' (codebase root) or "
                "'collection_id' (for orphans)."
            ),
        )

    if collection_id and not _COLLECTION_ID_PATTERN.fullmatch(collection_id):
        expected = "Invalid collection ID format. Expected 'csg_<64 hex identity>_<12 hex path>'"
        raise OpError(
            f"{expected} but got {collection_id!r}",
            "validation",
            mcp_message=f"Error: {expected} but got '{collection_id}'",
        )

    indexing = await deps.indexing_service()
    search = await deps.search_service()
    if collection_id:
        deleted = await indexing.delete_by_collection_id(collection_id)
        return DeleteCollectionResult(collection_id, by_id=True, deleted=deleted)

    abs_path = to_abs_path(path)
    deleted = await indexing.delete(abs_path)
    if deleted:
        search.invalidate_cache(abs_path)
    return DeleteCollectionResult(abs_path, by_id=False, deleted=deleted)


async def _classify_for_cleanup(storage: QdrantStorage, col_name: str) -> str:
    """Classify a collection for cleanup as "valid", "orphan", or "skip".

    Returns "orphan" only on positive confirmation that the codebase is gone:
    a path was determined and is confirmed absent on disk. Any uncertainty (an
    undeterminable path, a backend error reading it, or an inaccessible
    location) returns "skip", so a still-valid index is never deleted.
    """
    try:
        metadata = await storage.get_metadata(col_name)
        path = metadata.get("codebase_path") if metadata else None
        if not path:
            path = await storage.infer_codebase_path(col_name)
    except Exception as e:
        logger.warning(
            "cleanup_orphans: skipping %s, could not read its codebase path: %s",
            col_name,
            e,
        )
        return "skip"

    if not path:
        # No stored path and none inferable: absence cannot be confirmed.
        return "skip"

    try:
        # exists() reports False for any OSError, including a permission error
        # on a live directory, so a False is confirmed with stat(): only a
        # missing entry counts as absent.
        if Path(path).exists():
            return "valid"
        Path(path).stat()
    except (FileNotFoundError, NotADirectoryError):
        return "orphan"
    except OSError as e:
        # An inaccessible location (stale NFS handle, permission error) cannot
        # confirm absence either.
        logger.warning(
            "cleanup_orphans: skipping %s, path %s is inaccessible: %s",
            col_name,
            path,
            e,
        )
        return "skip"
    return "valid"  # appeared between the two checks


async def run_cleanup_orphans(
    *, dry_run: bool = False, deps: Deps = DEFAULT_DEPS
) -> CleanupOrphansResult:
    """Delete, or with ``dry_run`` only report, collections whose codebase is gone.

    Collections whose path cannot be determined or is currently inaccessible are
    skipped, never deleted. Each orphan is classified again immediately before
    its deletion, so a codebase that reappeared in the meantime is kept.
    """
    classify = deps.classify_for_cleanup or _classify_for_cleanup
    storage = await deps.storage()
    collections = await storage.list_collections()
    result = CleanupOrphansResult(total=len(collections), dry_run=dry_run)
    buckets = {"valid": result.valid, "orphan": result.orphans, "skip": result.skipped}
    for name in collections:
        buckets[await classify(storage, name)].append(name)
    if dry_run or not result.orphans:
        return result

    indexing = await deps.indexing_service()
    for name in list(result.orphans):
        verdict = await classify(storage, name)
        if verdict != "orphan":
            result.orphans.remove(name)
            buckets[verdict].append(name)
            continue
        try:
            if await indexing.delete_by_collection_id(name):
                result.deleted.append(name)
            else:
                result.failed.append(f"{name}: not found")
        except TimeoutError:
            result.failed.append(f"{name}: lock timeout (another process may be using it)")
        except Exception as e:
            result.failed.append(f"{name}: {e}")
    return result


async def run_retire_embedding_generation(
    fingerprint: str, *, dry_run: bool = True, deps: Deps = DEFAULT_DEPS
) -> dict[str, Any]:
    """Remove, or with ``dry_run`` report, all data of an unused embedding generation."""
    if not _FINGERPRINT_PATTERN.fullmatch(fingerprint):
        message = "fingerprint must be 64 lowercase hexadecimal characters"
        raise OpError(message, "validation", mcp_message=f"Error: {message}")
    indexing = await deps.indexing_service()
    try:
        return await indexing.retire_embedding_generation(fingerprint, dry_run=dry_run)
    except ValueError as e:
        raise OpError(str(e), "validation", mcp_message=f"Error: {e}") from e
