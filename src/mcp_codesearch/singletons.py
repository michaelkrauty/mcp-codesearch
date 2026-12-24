"""Process-wide instances of the backend services, created on first use.

The services and their clients are imported where they are created, so a command
that needs no backend does not load one.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from vector_core import AsyncSingleton

if TYPE_CHECKING:
    from vector_core import EmbeddingClient, GlobalVocabulary

    from mcp_codesearch.services import IndexingService, SearchService
    from mcp_codesearch.storage.qdrant import QdrantStorage

logger = logging.getLogger(__name__)

_storage: AsyncSingleton[QdrantStorage] = AsyncSingleton("storage")
_embedder: AsyncSingleton[EmbeddingClient] = AsyncSingleton("embedder")
_global_vocab: AsyncSingleton[GlobalVocabulary] = AsyncSingleton("global_vocab")
_indexing_service: AsyncSingleton[IndexingService] = AsyncSingleton("indexing_service")
_search_service: AsyncSingleton[SearchService] = AsyncSingleton("search_service")


async def get_storage() -> QdrantStorage:
    """Get or create the Qdrant storage for the configured embedding identity."""

    async def create() -> QdrantStorage:
        from mcp_codesearch.storage.qdrant import QdrantStorage  # noqa: PLC0415

        embedder = await get_embedder()
        # Explicit dimensions identify an existing generation without inference.
        # Dense requests still validate their returned width in EmbeddingClient;
        # inventory and sparse/exact fallback must work during backend outages.
        identity = (
            embedder.configured_identity()
            if embedder.dim > 0
            else await embedder.resolve_identity()
        )
        return QdrantStorage(identity=identity)

    return await _storage.get(create)


async def get_embedder() -> EmbeddingClient:
    """Get or create the embedding client."""

    async def create() -> EmbeddingClient:
        from vector_core import EmbeddingClient  # noqa: PLC0415

        from mcp_codesearch.settings import settings  # noqa: PLC0415

        return EmbeddingClient.from_settings(settings)

    return await _embedder.get(create)


async def get_global_vocab() -> GlobalVocabulary:
    """Get or create the keyword vocabulary, which belongs to code search alone."""

    async def create() -> GlobalVocabulary:
        from vector_core import GlobalVocabulary  # noqa: PLC0415

        from mcp_codesearch.settings import settings  # noqa: PLC0415

        storage = await get_storage()
        return GlobalVocabulary(
            db_path=settings.cache_dir / f"codesearch_vocabulary_{storage.identity.fingerprint}.db",
            # The durable index journal clears only after vocabulary and Qdrant
            # agree, so a reported SQLite commit must survive the same power loss.
            synchronous="FULL",
            bm25_b=settings.bm25_b,
        )

    return await _global_vocab.get(create)


async def get_indexing_service() -> IndexingService:
    """Get or create the indexing service."""

    async def create() -> IndexingService:
        from mcp_codesearch.services import IndexingService  # noqa: PLC0415

        return IndexingService(await get_storage(), await get_embedder(), await get_global_vocab())

    return await _indexing_service.get(create)


async def get_search_service() -> SearchService:
    """Get or create the search service."""

    async def create() -> SearchService:
        from mcp_codesearch.services import SearchService  # noqa: PLC0415

        return SearchService(
            await get_storage(),
            await get_embedder(),
            await get_global_vocab(),
            indexing_service=await get_indexing_service(),
        )

    return await _search_service.get(create)


async def _safe_embedder_close(embedder: EmbeddingClient) -> None:
    """Safely close embedder, suppressing event loop errors during shutdown.

    httpx clients are tied to the event loop they were created in. If cleanup
    runs from a different loop (e.g., via asyncio.run() in atexit handler),
    the close will fail with "Event loop is closed". This is harmless - the
    client will be garbage collected anyway.
    """
    try:
        if hasattr(embedder, "close"):
            await embedder.close()
    except (RuntimeError, OSError, ValueError, AttributeError) as e:
        # Suppress expected shutdown errors
        error_str = str(e).lower()
        expected_patterns = ["event loop", "closing transport", "reset", "closed"]
        if not any(p in error_str for p in expected_patterns):
            logger.warning(f"Embedder close error: {type(e).__name__}: {e}")


async def cleanup_resources() -> None:
    """Cleanup async resources on shutdown using AsyncSingleton's cleanup."""
    # Close services first (they don't own the resources)
    await _search_service.close(lambda s: s.clear_cache())
    await _indexing_service.close(lambda _: None)

    # Close singletons using AsyncSingleton's proper cleanup
    # Note: These may silently fail if called from a different event loop than
    # where the resources were created (e.g., during pytest cleanup). This is
    # expected - the resources will be garbage collected anyway.
    await _storage.close(lambda s: s.close())
    await _embedder.close(_safe_embedder_close)
    await _global_vocab.close(lambda v: v.close())
