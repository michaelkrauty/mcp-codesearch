"""Collection operations: list, delete, orphan cleanup, embedding generation retirement."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, describe_exception, resolve_root
from mcp_codesearch.ops.models import (
    CleanupOrphansResult,
    CollectionEntry,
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


async def run_list_collections(*, deps: Deps = DEFAULT_DEPS) -> list[CollectionEntry]:
    """List indexed codebases for the current embedding identity, then retained ones."""
    storage = await deps.storage()
    entries = []
    current, preserved = await storage.collection_inventory()
    for name in current:
        metadata = await storage.get_metadata(name)
        path = metadata.get("codebase_path") if metadata else None
        if not path:
            path = await storage.infer_codebase_path(name)
        state: Literal["valid", "missing", "orphan"]
        if not path:
            state = "orphan"
        else:
            state = "valid" if Path(path).exists() else "missing"
        entries.append(CollectionEntry(name, path or None, state))
    for name in preserved:
        metadata = await storage.get_metadata(name)
        path = metadata.get("codebase_path") if metadata else None
        entries.append(CollectionEntry(name, path or None, "retained"))
    return entries


async def run_delete_collection(
    path: str | None = None,
    collection_id: str | None = None,
    *,
    dry_run: bool = False,
    deps: Deps = DEFAULT_DEPS,
) -> DeleteCollectionResult:
    """Delete, or with ``dry_run`` only look up, the index of one codebase.

    It is named by the root of the codebase, which need not exist any more, or by
    its collection ID. An index of a parent directory is never meant.
    """
    if path and collection_id:
        raise OpError(
            "give either a path or a collection ID, not both",
            "invalid_input",
            mcp_message="give either path or collection_id, not both",
        )
    if not path and not collection_id:
        raise OpError(
            "give the path of a codebase or a collection ID",
            "invalid_input",
            mcp_message="the delete action needs a path (codebase root) or a collection_id",
        )
    if collection_id and not _COLLECTION_ID_PATTERN.fullmatch(collection_id):
        raise OpError(
            f"invalid collection ID {collection_id!r}, "
            "expected 'csg_<64 hex identity>_<12 hex path>'",
            "invalid_input",
        )

    root = "" if collection_id else resolve_root(path, must_exist=False)
    storage = await deps.storage()
    name = collection_id or storage.collection_name(root)
    target = collection_id or root
    if not storage.owns_collection(name):
        raise OpError(
            f"collection {name} belongs to another embedding identity; "
            "retire that generation instead",
            "invalid_input",
        )

    if dry_run:
        found = await storage.collection_exists(name)
    else:
        indexing = await deps.indexing_service()
        found = await (indexing.delete(root) if root else indexing.delete_by_collection_id(name))
    if not found:
        raise OpError(f"no index found for {target}", "not_found")
    if root and not dry_run:
        search = await deps.search_service()
        search.invalidate_cache(root)
    return DeleteCollectionResult(target, name, by_id=not root, deleted=not dry_run)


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
            "Collection cleanup skips %s, whose codebase path could not be read: %s",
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
            "Collection cleanup skips %s, whose path %s is inaccessible: %s",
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
    its deletion, so a codebase that reappeared in the meantime is kept. If some
    cannot be deleted, the others still are.
    """
    storage = await deps.storage()
    collections = await storage.list_collections()
    result = CleanupOrphansResult(total=len(collections), dry_run=dry_run)
    buckets = {"valid": result.valid, "orphan": result.orphans, "skip": result.skipped}
    for name in collections:
        buckets[await _classify_for_cleanup(storage, name)].append(name)
    if dry_run or not result.orphans:
        return result

    indexing = await deps.indexing_service()
    failed = []
    for name in list(result.orphans):
        verdict = await _classify_for_cleanup(storage, name)
        if verdict != "orphan":
            result.orphans.remove(name)
            buckets[verdict].append(name)
            continue
        try:
            if await indexing.delete_by_collection_id(name):
                result.deleted.append(name)
            else:
                failed.append(f"{name}: not found")
        except TimeoutError:
            failed.append(f"{name}: lock timeout (another process may be using it)")
        except Exception as e:
            failed.append(f"{name}: {describe_exception(e)}")
    if failed:
        raise OpError(
            f"failed to delete {len(failed)} orphaned collection(s), deleted "
            f"{len(result.deleted)}: " + "; ".join(failed),
            "index_error",
        )
    return result


async def run_retire_embedding_generation(
    fingerprint: str, *, dry_run: bool = True, deps: Deps = DEFAULT_DEPS
) -> dict[str, Any]:
    """Remove, or with ``dry_run`` report, all data of an unused embedding generation."""
    if not _FINGERPRINT_PATTERN.fullmatch(fingerprint):
        raise OpError("fingerprint must be 64 lowercase hexadecimal characters", "invalid_input")
    indexing = await deps.indexing_service()
    try:
        result = await indexing.retire_embedding_generation(fingerprint, dry_run=dry_run)
    except ValueError as e:
        raise OpError(str(e), "invalid_input") from e
    if not dry_run and not result["complete"]:
        busy = ", ".join(result["skipped_collections"]) or "its vocabulary"
        raise OpError(
            f"generation {fingerprint} is in use (busy: {busy}); nothing deleted", "conflict"
        )
    return result
