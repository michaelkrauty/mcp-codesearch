"""Index operations: incremental and full indexing, status, preview, vocabulary repair."""

from __future__ import annotations

import asyncio
import json
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, resolve_root, resolve_scope
from mcp_codesearch.ops.models import IndexInfo, IndexOpResult, OpError, PreviewOpResult

if TYPE_CHECKING:
    from mcp_codesearch.services.indexing_service import VocabularyRepairStats


async def _index(root: str, deps: Deps, **options: Any) -> IndexInfo:
    """Index a codebase root, explaining how to recover if its index is unusable."""
    from mcp_codesearch.storage.qdrant import (  # noqa: PLC0415
        EmbeddingDeploymentMismatchError,
        EmbeddingDimMismatchError,
        EmbeddingModelMismatchError,
        VocabularyMismatchError,
    )

    indexing = await deps.indexing_service()
    try:
        return IndexInfo(*await indexing.index(root, **options))
    except (
        EmbeddingDeploymentMismatchError,
        EmbeddingDimMismatchError,
        EmbeddingModelMismatchError,
        VocabularyMismatchError,
    ) as e:
        reason = f"the index of {root} is unusable: {e}. Rebuild it with"
        raise OpError(
            f"{reason}: codesearch index --force -p {shlex.quote(root)}",
            "index_error",
            mcp_message=f"{reason} index_codebase(path={json.dumps(root)}, force=True).",
        ) from e


async def ensure_index(root: str, deps: Deps = DEFAULT_DEPS) -> IndexInfo:
    """Bring the index of a codebase up to date before a search, building it on first use.

    Whoever waits for the search should not also wait for the embedding service to
    come back, as an indexing command does.
    """
    from mcp_codesearch.settings import settings  # noqa: PLC0415

    return await _index(root, deps, retry_timeout=settings.embedding_query_retry_timeout_seconds)


async def run_index_status(path: str | None = None, *, deps: Deps = DEFAULT_DEPS) -> dict[str, Any]:
    """Return the status of the index that a search for ``path`` would use."""
    scope = await resolve_scope(path, deps)
    indexing = await deps.indexing_service()
    return await indexing.get_status(scope.root)


async def run_index(
    path: str | None = None, *, force: bool = False, deps: Deps = DEFAULT_DEPS
) -> IndexOpResult:
    """Index a codebase: incrementally by default, from scratch with ``force``.

    The path becomes the root of an index, also inside a codebase that has one.
    """
    root = resolve_root(path)
    info = await _index(root, deps, force=force)
    if info.changed or force:
        search = await deps.search_service()
        search.invalidate_cache(root)
    return IndexOpResult(root, force, info.files_indexed, info.chunks_indexed, info.stats)


async def run_repair_vocabulary(
    *, repair: bool = False, full: bool = False, deps: Deps = DEFAULT_DEPS
) -> VocabularyRepairStats:
    """Audit all collections; with ``repair``, rebuild all if ``full`` or only mismatches."""
    indexing = await deps.indexing_service()
    stats = await indexing.repair_vocabulary(repair=repair, full=full)
    if stats.failures:
        raise OpError(
            f"vocabulary {'repair' if repair else 'audit'} failed for {len(stats.failures)} of "
            f"{stats.collections_checked + len(stats.failures)} collection(s): "
            + "; ".join(stats.failures),
            "index_error",
        )
    return stats


async def run_preview_index(path: str | None = None) -> PreviewOpResult:
    """List what indexing would pick up, without reading file contents."""
    from mcp_codesearch.indexer.discovery import (  # noqa: PLC0415
        EXTENSION_TO_LANGUAGE,
        scan_file_metadata,
    )

    root = resolve_root(path)
    metadata = await asyncio.to_thread(lambda: list(scan_file_metadata(root)))
    files_by_language: dict[str, list[str]] = {}
    total_bytes = 0
    for rel_path, _mtime, size in metadata:
        total_bytes += size
        lang = EXTENSION_TO_LANGUAGE.get(Path(rel_path).suffix.lower(), "unknown")
        files_by_language.setdefault(lang, []).append(rel_path)
    return PreviewOpResult(root, len(metadata), total_bytes, files_by_language)
