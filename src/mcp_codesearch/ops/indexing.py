"""Index operations: incremental and full indexing, status, preview, vocabulary repair."""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vector_core import EmbeddingServiceError
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_codesearch.indexer.discovery import EXTENSION_TO_LANGUAGE, scan_file_metadata
from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, validate_dir
from mcp_codesearch.ops.models import IndexInfo, IndexOpResult, OpError, PreviewOpResult
from mcp_codesearch.storage.qdrant import (
    EmbeddingDeploymentMismatchError,
    EmbeddingDimMismatchError,
    EmbeddingModelMismatchError,
)

if TYPE_CHECKING:
    from mcp_codesearch.services.indexing_service import VocabularyRepairStats

_EMBEDDING_REINDEX_MCP = """Error: Embedding service unavailable.

{error}

Cannot re-index without the embedding service. Ensure your OpenAI-compatible
embedding server is running."""


async def ensure_index(path: str, deps: Deps = DEFAULT_DEPS) -> IndexInfo:
    """Bring the index for ``path`` up to date (indexing it on first use).

    ``path`` must already be resolved. Backend and identity failures become an
    :class:`OpError`; anything else propagates.
    """
    if deps.auto_index is not None:
        files, chunks, stats, error = await deps.auto_index(path)
        if error:
            raise OpError(error, "index", mcp_message=error)
        return IndexInfo(files, chunks, stats)

    rebuild = f"codesearch index --force {shlex.quote(path)}"
    try:
        indexing = await deps.indexing_service()
        files, chunks, stats = await indexing.index(path)
    except (
        EmbeddingDimMismatchError,
        EmbeddingModelMismatchError,
        EmbeddingDeploymentMismatchError,
    ) as e:
        raise OpError(
            f"this codebase was indexed with a different embedding identity: {e}. "
            f"Indexing was skipped; rebuild this codebase's index with: {rebuild}",
            "index",
        ) from e
    except QdrantConnectionError as e:
        raise OpError(
            f"Qdrant is unavailable: {e}. Check that it is running and that "
            "VECTOR_QDRANT_URL points at it.",
            "unavailable",
        ) from e
    except EmbeddingServiceError as e:
        embedder = await deps.embedder()
        raise OpError(
            f"embedding service unavailable at {embedder.base_url}: {e}",
            "unavailable",
        ) from e
    return IndexInfo(files, chunks, stats)


async def run_index_status(path: str = ".", *, deps: Deps = DEFAULT_DEPS) -> dict[str, Any]:
    """Return the indexing status dictionary for a codebase."""
    abs_path = validate_dir(path)
    indexing = await deps.indexing_service()
    return await indexing.get_status(abs_path)


async def run_index(
    path: str = ".", *, force: bool = False, deps: Deps = DEFAULT_DEPS
) -> IndexOpResult:
    """Index a codebase: incrementally by default, from scratch with ``force``."""
    abs_path = validate_dir(path)
    if force:
        try:
            indexing = await deps.indexing_service()
            files, chunks, stats = await indexing.index(abs_path, force=True)
        except EmbeddingServiceError as e:
            raise OpError(
                f"embedding service unavailable; cannot re-index: {e}",
                "unavailable",
                mcp_message=_EMBEDDING_REINDEX_MCP.format(error=e),
            ) from e
        changed = True
    else:
        info = await ensure_index(abs_path, deps)
        files, chunks, stats = info.files_indexed, info.chunks_indexed, info.stats
        changed = info.changed

    if changed:
        search = await deps.search_service()
        search.invalidate_cache(abs_path)
    return IndexOpResult(abs_path, force, files, chunks, stats)


async def run_repair_vocabulary(
    *, repair: bool = False, full: bool = False, deps: Deps = DEFAULT_DEPS
) -> VocabularyRepairStats:
    """Audit, or with ``repair`` reconstruct, the global sparse vocabulary."""
    if full and not repair:
        raise OpError(
            "a full rebuild requires repair",
            "validation",
            mcp_message="Error: full=True requires repair=True.",
        )
    indexing = await deps.indexing_service()
    return await indexing.repair_vocabulary(repair=repair, full=full)


async def run_preview_index(path: str = ".") -> PreviewOpResult:
    """List what indexing would pick up, without reading file contents."""
    abs_path = validate_dir(path)
    metadata = await asyncio.to_thread(lambda: list(scan_file_metadata(abs_path)))
    files_by_language: dict[str, list[str]] = {}
    total_bytes = 0
    for rel_path, _mtime, size in metadata:
        total_bytes += size
        lang = EXTENSION_TO_LANGUAGE.get(Path(rel_path).suffix.lower(), "unknown")
        files_by_language.setdefault(lang, []).append(rel_path)
    return PreviewOpResult(abs_path, len(metadata), total_bytes, files_by_language)
