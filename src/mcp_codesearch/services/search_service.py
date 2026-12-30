"""Search service for mcp-codesearch.

Handles search orchestration and caching.
The actual search algorithm is in mcp_codesearch.search.query.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from vector_core import CacheConfig, TTLCache

from mcp_codesearch.search.preprocess import infer_language
from mcp_codesearch.search.query import (
    DenseQueryPreparation,
    prepare_dense_query,
    prepare_sparse_query,
    search_codebase,
)
from mcp_codesearch.settings import settings

if TYPE_CHECKING:
    from vector_core import EmbeddingClient, GlobalVocabulary, SparseVector

    from mcp_codesearch.services.indexing_service import IndexingService
    from mcp_codesearch.storage.qdrant import QdrantStorage, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class SearchQuery:
    """Parameters for a search request."""

    query: str
    path: str
    mode: Literal["file", "chunk", "both"] = "both"
    limit: int = 10
    language: str | None = None
    path_prefix: str | None = None
    exclude_paths: list[str] | None = None


@dataclass
class SearchResponse:
    """Response from a search operation."""

    results: list[SearchResult] = field(default_factory=list)
    truncated: bool = False  # more was found than the limit admits
    warning: str = ""  # why these are keyword matches only
    inferred_language: str | None = None  # language the query suggests, if unfiltered
    was_cached: bool = False
    updating: bool = False  # another process had not finished updating the index


class SearchService:
    """Orchestrates search operations with caching.

    This service wraps the search algorithm from mcp_codesearch.search.query
    and adds:
    - Result caching with TTL and LRU eviction
    - Cache invalidation on index updates
    - Language inference hints
    - Integration with auto-indexing
    """

    def __init__(
        self,
        storage: QdrantStorage,
        embedder: EmbeddingClient,
        global_vocab: GlobalVocabulary,
        cache_config: CacheConfig | None = None,
        indexing_service: IndexingService | None = None,
    ):
        """Initialize the search service.

        Args:
            storage: Qdrant storage instance
            embedder: Embedding client instance
            global_vocab: Global vocabulary for sparse vectors
            cache_config: Optional custom cache configuration
        """
        self._storage = storage
        self._embedder = embedder
        self._global_vocab = global_vocab
        self._indexing_service = indexing_service

        # Initialize cache with provided or default config
        if cache_config is None:
            cache_config = CacheConfig(
                max_size=settings.search_cache_max_size,
                ttl_seconds=settings.search_cache_ttl_seconds,
                eviction_ratio=settings.search_cache_eviction_ratio,
            )
        # Results and whether they are truncated. Readers must not modify them.
        self._cache: TTLCache[tuple[list[SearchResult], bool]] = TTLCache(cache_config)

    @property
    def cache(self) -> TTLCache[tuple[list[SearchResult], bool]]:
        """Expose cache for testing/inspection."""
        return self._cache

    async def search(
        self,
        query: SearchQuery,
        skip_cache: bool = False,
    ) -> SearchResponse:
        """Execute a search query.

        Args:
            query: The search query parameters
            skip_cache: If True, bypass cache check (e.g., after indexing)

        Returns:
            SearchResponse with results and metadata
        """
        abs_path = str(Path(query.path).resolve())
        col_name = self._storage.collection_name(abs_path)

        if self._indexing_service is None:
            return await self._search_consistent(
                query,
                abs_path,
                0,
                skip_cache,
                dense_preparation=await prepare_dense_query(query.query, self._embedder),
            )

        if not skip_cache:
            async with self._indexing_service.consistent_read([col_name]) as snapshot:
                cached = self._cached_response(
                    query,
                    abs_path,
                    snapshot.generation,
                )
                if cached is not None:
                    cached.updating = bool(snapshot.updating)
                    return cached

        # Dense inference is independent of the mutable sparse vocabulary and
        # Qdrant collection. Do it outside the shared snapshot so a slow backend
        # cannot starve index commits or deletion recovery.
        dense_preparation = await prepare_dense_query(query.query, self._embedder)

        async with self._indexing_service.consistent_read(
            [col_name],
            prepare=lambda: prepare_sparse_query(query.query, self._global_vocab),
        ) as snapshot:
            response = await self._search_consistent(
                query,
                abs_path,
                snapshot.generation,
                skip_cache,
                dense_preparation=dense_preparation,
                sparse_preparation=snapshot.prepared,
            )
            response.updating = bool(snapshot.updating)
            return response

    def _cached_response(
        self,
        query: SearchQuery,
        abs_path: str,
        generation: int,
    ) -> SearchResponse | None:
        cached = self._cache.get(self._cache_key(query, abs_path, generation))
        if cached is None:
            return None
        results, truncated = cached
        return SearchResponse(
            results=list(results),
            truncated=truncated,
            inferred_language=self._infer_language(query.query, query.language),
            was_cached=True,
        )

    async def _search_consistent(
        self,
        query: SearchQuery,
        abs_path: str,
        generation: int,
        skip_cache: bool,
        dense_preparation: DenseQueryPreparation,
        sparse_preparation: SparseVector | None = None,
    ) -> SearchResponse:
        """Search and publish a cache entry under one shared index generation."""

        # Check cache first (unless skip_cache is True)
        if not skip_cache:
            cached = self._cached_response(query, abs_path, generation)
            if cached is not None:
                return cached

        found = await search_codebase(
            query=query.query,
            codebase_path=abs_path,
            storage=self._storage,
            embedder=self._embedder,
            global_vocab=self._global_vocab,
            mode=query.mode,
            language=query.language,
            limit=query.limit + 1,  # to know whether there are more
            path_prefix=query.path_prefix,
            exclude_paths=query.exclude_paths,
            dense_preparation=dense_preparation,
            sparse_preparation=sparse_preparation,
        )
        results, truncated = found[: query.limit], len(found) > query.limit

        # Keyword matches stand in for an outage, which the next search may find over.
        if not dense_preparation.degraded_reason:
            self._cache.set(self._cache_key(query, abs_path, generation), (results, truncated))

        return SearchResponse(
            results=list(results),
            truncated=truncated,
            warning=dense_preparation.warning,
            inferred_language=self._infer_language(query.query, query.language),
        )

    def invalidate_cache(self, path: str) -> int:
        """Invalidate cache entries for a specific codebase path.

        Called after indexing operations to ensure fresh results.

        Args:
            path: The codebase path to invalidate

        Returns:
            Number of cache entries removed
        """
        abs_path = str(Path(path).resolve())
        removed = self._cache.invalidate_prefix(f"{abs_path}|")
        if removed > 0:
            logger.debug(f"Invalidated {removed} cache entries for {abs_path}")
        return removed

    def clear_cache(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()

    def _cache_key(
        self,
        query: SearchQuery,
        abs_path: str,
        generation: int = 0,
    ) -> str:
        """Generate deterministic cache key from search parameters.

        The key includes the path as a prefix (before hash) to enable
        path-specific invalidation.
        """
        # A delimiter can itself occur in a query, prefix or exclusion pattern.
        key_parts = json.dumps(
            (
                query.query,
                query.mode,
                query.language,
                query.limit,
                query.path_prefix,
                sorted(query.exclude_paths or []),
                generation,
                str(self._storage.identity.fingerprint),
            )
        )
        key_hash = hashlib.sha256(key_parts.encode()).hexdigest()[:16]
        # Include path prefix for targeted invalidation
        return f"{abs_path}|{key_hash}"

    @staticmethod
    def _infer_language(query: str, language: str | None) -> str | None:
        """Language the query suggests; ``None`` when a filter is already set."""
        return None if language else infer_language(query)
