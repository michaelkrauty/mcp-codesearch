"""Qdrant storage layer with hybrid search support for code search.

This module uses vector-core for shared infrastructure (client lifecycle,
collection management, point ID generation) while providing code-search-specific
functionality (hybrid search with RRF, file/chunk indexing, exact match search).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from functools import lru_cache
from itertools import batched
from typing import Any, Literal

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchText,
    MatchValue,
    PointStruct,
    Record,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
    WriteOrdering,
)
from qdrant_client.models import (
    SparseVector as QdrantSparseVector,
)
from vector_core import EmbeddingClient
from vector_core.embeddings.identity import EmbeddingIdentity
from vector_core.embeddings.sparse import SparseVector
from vector_core.storage.hybrid import HybridSearcher
from vector_core.storage.qdrant import (
    QdrantStorage as VectorCoreStorage,
)
from vector_core.storage.qdrant import generate_point_id, sparse_indices

from mcp_codesearch.indexer.chunker import build_chunk_vocabulary_text
from mcp_codesearch.settings import settings

logger = logging.getLogger(__name__)

SOURCE_POLICY_VERSION = "v1"


def index_identity(identity: EmbeddingIdentity) -> EmbeddingIdentity:
    """Scope source representations without changing embedding or cache identity."""
    if re.search(r":codesearch-source-v\d+$", identity.preprocessing):
        return identity
    return replace(
        identity,
        preprocessing=f"{identity.preprocessing}:codesearch-source-{SOURCE_POLICY_VERSION}",
    )


# File and chunk points, the documents of the vocabulary; not the metadata point.
_DOCUMENTS = FieldCondition(key="type", match=MatchAny(any=["file", "chunk"]))


def _stored_indices(record: Record, collection: str) -> list[int]:
    """The sparse vector indices of a document, without which it cannot be accounted for."""
    indices = sparse_indices(record)
    if indices is None:
        raise RuntimeError(f"Point {record.id!r} in {collection} has no named sparse vector")
    return indices


async def _finish_qdrant_write(awaitable: Any) -> Any:
    """Do not let local cancellation abandon a remotely accepted write."""
    worker = asyncio.create_task(awaitable)
    cancellation: asyncio.CancelledError | None = None
    while True:
        try:
            result = await asyncio.shield(worker)
            break
        except asyncio.CancelledError as exc:
            cancellation = exc
            if worker.done():
                result = worker.result()
                break
    if cancellation is not None:
        raise cancellation
    return result


async def _quiesce_tasks(tasks: list[asyncio.Task[Any]]) -> None:
    """Wait through repeated caller cancellation until every write task stops."""
    waiter = asyncio.gather(*tasks, return_exceptions=True)
    while True:
        try:
            await asyncio.shield(waiter)
            return
        except asyncio.CancelledError:
            if waiter.done():
                waiter.result()
                return


class EmbeddingDimMismatchError(Exception):
    """Raised when an existing collection's stored vectors were indexed with a
    different embedding dimension than the one currently configured.

    Changing the embedding model so its output dimension differs makes a stored
    index unusable: Qdrant rejects every query and upsert because the vector
    sizes no longer match. Rather than surfacing that cryptic dimension error
    deep inside a search, indexing refuses to touch the collection and points
    the user at ``index_codebase(force=True)`` to rebuild it with the current model.
    """

    def __init__(self, collection: str, expected: int, actual: int) -> None:
        self.collection = collection
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"collection {collection!r} was indexed with {actual}-dimensional "
            f"dense vectors, but the configured embedding model now produces "
            f"{expected}-dimensional vectors"
        )


class EmbeddingModelMismatchError(Exception):
    """Raised when an existing collection's metadata records a different
    embedding model than the one currently configured.

    This is the silent sibling of :class:`EmbeddingDimMismatchError`: a model
    swap that keeps the same output dimension passes the dimension guard, and
    every Qdrant upsert and query succeeds — but query vectors and stored
    vectors come from incompatible embedding spaces, so search results are
    quietly meaningless. The model name recorded in collection metadata lets
    indexing refuse the reuse and point the user at ``index_codebase(force=True)`` instead.
    """

    def __init__(self, collection: str, expected: str, actual: Any) -> None:
        self.collection = collection
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"collection {collection!r} was indexed with embedding model "
            f"{actual!r}, but the configured embedding model is now {expected!r}"
        )


class EmbeddingDeploymentMismatchError(Exception):
    """Raised when a collection belongs to another embedding deployment."""

    def __init__(self, collection: str, expected: str | None, actual: Any) -> None:
        self.collection = collection
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"collection {collection!r} was indexed with embedding deployment "
            f"{actual!r}, but the configured deployment is {expected!r}"
        )


class VocabularyMismatchError(Exception):
    """Raised when an index refers to words the keyword vocabulary does not have.

    Its database lies in the cache directory. If that was deleted, the word
    numbers stored in Qdrant mean nothing any more, or later something else.
    """

    def __init__(self, collection: str) -> None:
        self.collection = collection
        super().__init__(
            f"the keyword vocabulary of collection {collection!r} is missing or was replaced, "
            "for example because the cache directory was deleted"
        )


def configured_identity() -> EmbeddingIdentity:
    """Describe a resolved configuration; unresolved dimensions must be probed first."""
    if not settings.embedding_dim:
        raise RuntimeError("Resolve the embedding identity before accessing an index")
    return EmbeddingClient.from_settings(settings).configured_identity()


def collection_name(codebase_path: str, identity: EmbeddingIdentity | None = None) -> str:
    """Name one codebase inside an immutable embedding space.

    The separate prefix keeps legacy binaries from repairing or deleting these
    collections with their incompatible vocabulary database.
    """
    identity = identity or configured_identity()
    identity = index_identity(identity)
    path_hash = hashlib.sha256(codebase_path.rstrip("/").encode()).hexdigest()[:12]
    return f"csg_{identity.fingerprint}_{path_hash}"


# Point ID cache size - eliminates ~11,000+ redundant SHA256 operations per index
_POINT_ID_CACHE_SIZE = 10000


@lru_cache(maxsize=_POINT_ID_CACHE_SIZE)
def _cached_point_id(key: str) -> str:
    """Cached point ID generation to avoid redundant SHA256 operations."""
    return generate_point_id(key)


class SearchResult(BaseModel):
    """Search result with score and metadata."""

    path: str
    score: float
    point_type: str  # file or chunk
    language: str
    # File-specific
    summary: str | None = None
    line_count: int | None = None
    # Chunk-specific
    chunk_type: str | None = None
    name: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    content: str | None = None
    context: str | None = None  # enclosing definitions, such as class:Outer.class:Inner
    start_byte: int | None = None
    end_byte: int | None = None
    # Degraded mode indicator (sparse-only fallback)
    degraded: bool = False

    @property
    def span(self) -> tuple[str, int | None, int | None, int | None, int | None]:
        """What tells hits in one file apart. Several segments can share a line."""
        return (self.point_type, self.start_line, self.end_line, self.start_byte, self.end_byte)


_RESULT_FIELDS = {
    "file": ("summary", "line_count"),
    "chunk": (
        "chunk_type",
        "name",
        "start_line",
        "end_line",
        "content",
        "context",
        "start_byte",
        "end_byte",
    ),
}


def _search_result(
    payload: dict[str, Any] | None, score: float, *, degraded: bool = False
) -> SearchResult | None:
    """Build a hit from a stored payload, or None if that lacks its path."""
    payload = payload or {}
    path = payload.get("path")
    if not path:
        # In a small codebase, the point that holds the metadata is found as well.
        if payload.get("type") != "__metadata__":
            logger.warning(f"Skipping search result with missing path: score={score}")
        return None
    point_type = payload.get("type", "unknown")
    return SearchResult(
        path=path,
        score=score,
        point_type=point_type,
        language=payload.get("language", ""),
        degraded=degraded,
        **{field: payload.get(field) for field in _RESULT_FIELDS.get(point_type, ())},
    )


class QdrantStorage:
    """
    Qdrant storage with hybrid dense+sparse vectors for code search.

    Uses vector-core for shared infrastructure:
    - Client lifecycle management
    - Collection operations (create, delete, exists)

    Provides code-search-specific functionality:
    - String point IDs (full SHA256 for collision resistance)
    - File/chunk indexing with domain-specific payloads
    - Hybrid search with weighted RRF fusion
    - Exact substring search fallback
    """

    def __init__(self, url: str | None = None, *, identity: EmbeddingIdentity | None = None):
        self.url = url or settings.qdrant_url
        self.identity = index_identity(identity or configured_identity())
        # Use vector-core for shared infrastructure
        self._core = VectorCoreStorage(
            url=self.url,
            embedding_dim=self.identity.dimension,
        )
        # Collections whose full-text payload indexes were successfully
        # ensured by this process, and those whose creation failed (one
        # creation attempt per collection per process).
        self._text_indexed_collections: set[str] = set()
        self._text_index_failed_collections: set[str] = set()

    async def _get_client(self) -> AsyncQdrantClient:
        """Get the underlying Qdrant client."""
        return await self._core.get_client()

    async def close(self) -> None:
        """Close the Qdrant client."""
        await self._core.close()

    # =========================================================================
    # Collection Management - Delegated to vector-core
    # =========================================================================

    async def collection_exists(self, name: str) -> bool:
        """Check if collection exists."""
        return await self._core.collection_exists(name)

    def collection_name(self, codebase_path: str) -> str:
        """Route using this client's frozen identity, never mutable settings."""
        return collection_name(codebase_path, self.identity)

    def owns_collection(self, name: str) -> bool:
        """Whether this collection belongs to this vocabulary and embedding space."""
        return name.startswith(f"csg_{self.identity.fingerprint}_")

    async def create_collection(self, name: str) -> None:
        """Create collection with hybrid vector config and text indexes."""
        await self._core.create_collection(name, dense_dim=self.identity.dimension)
        await self._ensure_text_indexes(name)

    async def delete_collection(self, name: str) -> None:
        """Delete collection."""
        # Qdrant drops payload indexes with the collection; forget the
        # cached state so a same-process recreate (e.g. a forced rebuild)
        # re-creates the text indexes instead of skipping them.
        self._text_indexed_collections.discard(name)
        self._text_index_failed_collections.discard(name)
        await _finish_qdrant_write(self._core.delete_collection(name))

    async def list_collections(self) -> list[str]:
        """List current-identity collections; retained generations are read-only."""
        return await self._core.list_collections(prefix=f"csg_{self.identity.fingerprint}_")

    async def list_preserved_collections(self) -> list[str]:
        """Discover retained generations without enrolling them in maintenance."""
        _, preserved = await self.collection_inventory()
        return preserved

    async def collection_inventory(self) -> tuple[list[str], list[str]]:
        """Partition one snapshot into current and retained code indexes."""
        current, preserved = [], []
        for name in await self._core.list_collections():
            if self.owns_collection(name):
                current.append(name)
            elif name.startswith(("codesearch_", "csg_")):
                preserved.append(name)
        return current, preserved

    async def get_dense_dim(self, name: str) -> int | None:
        """Return the dense-vector dimension recorded for an existing collection.

        Reads the collection's stored vector configuration from Qdrant. Returns
        ``None`` when the config has no named ``dense`` vector (for example a
        collection created by some other tool), so a caller can treat that as
        "cannot verify" rather than a mismatch. A genuine read failure (Qdrant
        unreachable, collection vanished) is not masked here: it propagates and
        is handled by the caller's existing Qdrant error handling.
        """
        client = await self._get_client()
        info = await client.get_collection(name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            dense = vectors.get("dense")
            if dense is not None:
                return dense.size
        return None

    # =========================================================================
    # Point ID Generation - Code-search-specific (string IDs)
    # =========================================================================

    def _point_id(
        self,
        point_type: str,
        path: str,
        start_line: int | None = None,
        ordinal: int | None = None,
    ) -> str:
        """
        Generate deterministic point ID for a file or chunk.

        Uses UUID format for Qdrant compatibility (Qdrant only accepts UUIDs or integers).
        Point IDs are cached to eliminate redundant SHA256 operations during batch upserts.

        Qdrant is keyed on point ID, so two points with the same ID cannot
        coexist and the later upsert silently replaces the earlier one. Path and
        start line do not identify a chunk on their own: the chunker emits a
        chunk for a container and one for each definition inside it, so a
        one-line declaration such as ``struct W { void render() {} };`` yields
        several chunks that all start on the same line. Callers indexing a
        file's chunks must therefore pass each chunk's position within that
        file, which is unique by construction. Every path is re-indexed by
        delete-then-upsert, so positions shifting between runs strands nothing.

        Args:
            point_type: "file" or "chunk"
            path: Relative file path
            start_line: Starting line number (for chunks)
            ordinal: Position of the chunk within its file (for chunks)

        Returns:
            UUID-formatted string derived from SHA256 hash
        """
        key = f"{point_type}:{path}"
        if start_line is not None:
            key += f":{start_line}"
        if ordinal is not None:
            key += f"#{ordinal}"
        return _cached_point_id(key)

    # =========================================================================
    # Point Operations - Code-search-specific (domain payloads, string IDs)
    # =========================================================================

    async def upsert_batch(
        self,
        collection: str,
        points: list[PointStruct],
        batch_size: int = 100,  # Reduced from 500 for stability
        concurrency: int | None = None,
        max_retries: int = 3,
    ) -> None:
        """
        Batch upsert points with concurrent batch processing and retry logic.

        Args:
            collection: Collection name
            points: Points to upsert
            batch_size: Size of each batch
            concurrency: Max concurrent upserts (default from settings)
            max_retries: Max retry attempts per batch on transient failures
        """
        if not points:
            return

        client = await self._get_client()
        concurrency = concurrency or settings.upsert_concurrency

        # Split into batches
        batches = [points[i : i + batch_size] for i in range(0, len(points), batch_size)]

        # Use semaphore to limit concurrent upserts
        semaphore = asyncio.Semaphore(concurrency)

        async def upsert_with_retry(batch: list[PointStruct]) -> None:
            """Upsert a batch with exponential backoff retry."""
            async with semaphore:
                last_error = None
                for attempt in range(max_retries):
                    try:
                        await _finish_qdrant_write(
                            client.upsert(
                                collection,
                                batch,
                                wait=True,
                                ordering=WriteOrdering.STRONG,
                            )
                        )
                        return
                    except Exception as e:
                        last_error = e
                        if attempt < max_retries - 1:
                            # Exponential backoff: 1s, 2s, 4s
                            await asyncio.sleep(2**attempt)
                if last_error:
                    raise last_error

        # Run all batches concurrently (limited by semaphore) with timeout
        # Create explicit tasks for proper cancellation handling on timeout
        tasks = [asyncio.create_task(upsert_with_retry(batch)) for batch in batches]
        try:
            async with asyncio.timeout(settings.upsert_batch_timeout):
                await asyncio.gather(*tasks)
        except TimeoutError as e:
            # Cancel all pending tasks to prevent resource leak
            for task in tasks:
                if not task.done():
                    task.cancel()
            await _quiesce_tasks(tasks)
            msg = (
                f"Batch upsert timed out after {settings.upsert_batch_timeout}s "
                f"({len(batches)} batches, {len(points)} points)"
            )
            logger.error(msg)
            # Raise with a message so the MCP tool layer doesn't surface an
            # empty-string TimeoutError to the client.
            raise TimeoutError(msg) from e
        except BaseException:
            # gather() re-raises the first failure without stopping the others,
            # so a sibling task can still be writing after this returns. The
            # caller treats a raised upsert as "this batch did not land" and
            # removes the batch's points; a task that outlives that cleanup
            # puts some of them back, leaving points the vocabulary no longer
            # accounts for and a file that looks indexed to the next run.
            for task in tasks:
                if not task.done():
                    task.cancel()
            await _quiesce_tasks(tasks)
            raise

    async def delete_by_paths_batch(
        self,
        collection: str,
        paths: list[str],
        batch_size: int = 100,
    ) -> int:
        """
        Delete all points for multiple file paths in batched operations.

        Uses OR filter to delete multiple paths per Qdrant call, reducing
        network overhead for incremental indexing with many deletions.

        Args:
            collection: Collection name
            paths: List of file paths to delete
            batch_size: Max paths per Qdrant delete call (default 100)

        Returns:
            Number of paths processed
        """
        if not paths:
            return 0

        client = await self._get_client()
        processed = 0

        # Process paths in batches to avoid too-large filter conditions
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]

            # Build OR filter for all paths in this batch
            filter_conditions = [
                FieldCondition(key="path", match=MatchValue(value=p)) for p in batch_paths
            ]

            delete_filter = Filter(should=filter_conditions)  # type: ignore[arg-type]

            await _finish_qdrant_write(
                client.delete(
                    collection_name=collection,
                    points_selector=delete_filter,
                    wait=True,
                    ordering=WriteOrdering.STRONG,
                )
            )

            processed += len(batch_paths)

        return processed

    async def count_index_documents(self, collection: str) -> int:
        """Count file and chunk points that contribute vocabulary documents."""
        client = await self._get_client()
        result = await client.count(
            collection_name=collection,
            count_filter=Filter(must=[_DOCUMENTS]),
            exact=True,
        )
        return result.count

    async def sample_documents(
        self, collection: str, limit: int = 10
    ) -> list[tuple[str, list[int]]]:
        """Return the text and sparse indices of a few documents.

        The text is what the vector was made from, or "" for a chunk stored by an
        early release, which kept neither its imports nor all of its content.
        """
        client = await self._get_client()
        records, _ = await client.scroll(
            collection,
            scroll_filter=Filter(must=[_DOCUMENTS]),
            limit=limit,
            with_payload=["type", "summary", "content", "imports"],
            with_vectors=["sparse"],
        )
        documents = []
        for record in records:
            payload = record.payload or {}
            text = ""
            if payload.get("type") == "file":
                text = payload.get("summary") or ""
            elif "imports" in payload:
                text = build_chunk_vocabulary_text(payload.get("content") or "", payload["imports"])
            documents.append((text, _stored_indices(record, collection)))
        return documents

    async def get_stored_sparse_indices_by_paths(
        self,
        collection: str,
        paths: list[str],
        path_batch_size: int = 100,
    ) -> dict[str, list[list[int]]]:
        """Return exact sparse token indices for many paths in bounded scans."""
        result: dict[str, list[list[int]]] = {path: [] for path in paths}
        for batch in batched(sorted(result), path_batch_size):
            async for record in self._core.scroll_records(
                collection,
                [FieldCondition(key="path", match=MatchAny(any=list(batch)))],
                payload_fields=["path"],
                with_vectors=["sparse"],
            ):
                path = (record.payload or {}).get("path")
                if path in result:
                    result[path].append(_stored_indices(record, collection))
        return result

    async def iter_stored_sparse_indices(
        self,
        collection: str,
        batch_size: int = 1000,
    ) -> AsyncIterator[list[list[int]]]:
        """Stream each indexed document's exact sparse vocabulary indices."""
        batch: list[list[int]] = []
        async for record in self._core.scroll_records(
            collection,
            [_DOCUMENTS],
            payload_fields=["type"],
            with_vectors=["sparse"],
            limit=batch_size,
        ):
            batch.append(_stored_indices(record, collection))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    # =========================================================================
    # Indexed Files Queries - Code-search-specific
    # =========================================================================

    async def get_indexed_files_metadata(self, collection: str) -> dict[str, dict[str, Any]]:
        """
        Get full metadata for all indexed files.

        Returns:
            Dict mapping rel_path to file_hash, mtime, size_bytes and chunk_policy.
        """
        result: dict[str, dict[str, Any]] = {}
        async for record in self._core.scroll_records(
            collection,
            [FieldCondition(key="type", match=MatchValue(value="file"))],
            payload_fields=["path", "file_hash", "mtime", "size_bytes", "chunk_policy"],
            limit=5000,
        ):
            payload = record.payload or {}
            path = payload.get("path")
            if path is None:
                logger.warning(f"Point missing 'path' in payload: {record.id}")
                continue
            result[path] = {
                "file_hash": payload.get("file_hash", ""),
                "mtime": payload.get("mtime", 0.0),
                "size_bytes": payload.get("size_bytes", 0),
                "chunk_policy": payload.get("chunk_policy"),
            }
        return result

    # =========================================================================
    # Hybrid Search - Uses vector-core HybridSearcher for RRF fusion
    # =========================================================================

    @staticmethod
    def _path_pushdown_conditions(
        restrict_paths: list[str] | None,
        path_text_tokens: list[str] | None,
    ) -> list[FieldCondition]:
        """Build must-conditions that push path constraints into retrieval.

        ``restrict_paths`` is an exact set constraint: MatchAny on the
        ``path`` payload field matches full stored values and needs no
        index (verified against Qdrant on both indexed and unindexed
        fields). ``path_text_tokens`` is a whole-token AND constraint:
        MatchText against the text-indexed ``path`` field. Callers must
        only pass tokens when the text indexes are known to exist
        (_ensure_text_indexes returned True): an unindexed MatchText is
        evaluated with Qdrant's default tokenization and is not trusted.
        """
        conditions: list[FieldCondition] = []
        if restrict_paths:
            conditions.append(FieldCondition(key="path", match=MatchAny(any=restrict_paths)))
        if path_text_tokens:
            conditions.append(
                FieldCondition(key="path", match=MatchText(text=" ".join(path_text_tokens)))
            )
        return conditions

    @classmethod
    def _conditions(
        cls,
        mode: Literal["file", "chunk", "both"],
        language: str | None,
        restrict_paths: list[str] | None,
        path_text_tokens: list[str] | None,
    ) -> list[FieldCondition]:
        """Build the must-conditions every kind of search shares."""
        conditions: list[FieldCondition] = []
        if mode != "both":
            conditions.append(FieldCondition(key="type", match=MatchValue(value=mode)))
        if language:
            conditions.append(FieldCondition(key="language", match=MatchValue(value=language)))
        return conditions + cls._path_pushdown_conditions(restrict_paths, path_text_tokens)

    async def hybrid_search(
        self,
        collection: str,
        dense_query: list[float],
        sparse_query: SparseVector,
        mode: Literal["file", "chunk", "both"] = "both",
        language: str | None = None,
        limit: int = 10,
        prefetch_limit: int | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
        restrict_paths: list[str] | None = None,
        path_text_tokens: list[str] | None = None,
    ) -> list[SearchResult]:
        """
        Hybrid search using RRF fusion of dense and sparse results.

        Delegates RRF computation to vector-core's HybridSearcher while handling
        code-search-specific filtering (mode, language) and result conversion.
        Scores are sums of ``weight / (rrf_k + rank)``: at most 0.03 by default,
        and meaningful only relative to each other.

        Args:
            prefetch_limit: How many candidates to fetch from each search type.
                           Higher = better quality but slower. Default from settings.
            dense_weight: Weight for dense (semantic) vectors in RRF. Default from settings.
            sparse_weight: Weight for sparse (keyword) vectors in RRF. Default from settings.
            restrict_paths: Exact path set to constrain retrieval to (MatchAny).
            path_text_tokens: Whole tokens that must appear in the path
                (MatchText; requires the text indexes, see
                _path_pushdown_conditions).
        """
        searcher = HybridSearcher(
            storage=self._core,
            dense_weight=dense_weight if dense_weight is not None else settings.dense_weight,
            sparse_weight=sparse_weight if sparse_weight is not None else settings.sparse_weight,
            rrf_k=settings.rrf_k,
        )
        found = await searcher.search(
            collection=collection,
            dense_query=dense_query,
            sparse_query=sparse_query,
            limit=limit,
            prefetch_limit=max(prefetch_limit or settings.rrf_prefetch_limit, limit),
            filter_conditions=self._conditions(mode, language, restrict_paths, path_text_tokens)
            or None,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        results = (_search_result(hit.payload, hit.score) for hit in found)
        return [result for result in results if result is not None]

    # =========================================================================
    # Sparse-Only Search - Fallback when embedding service is unavailable
    # =========================================================================

    async def sparse_only_search(
        self,
        collection: str,
        sparse_query: SparseVector,
        mode: Literal["file", "chunk", "both"] = "both",
        language: str | None = None,
        limit: int = 10,
        restrict_paths: list[str] | None = None,
        path_text_tokens: list[str] | None = None,
    ) -> list[SearchResult]:
        """
        Keyword search with sparse vectors alone, when the embedding service is unavailable.

        This is a degraded fallback, so its results are marked with degraded=True.

        Args:
            collection: Collection name
            sparse_query: Sparse vector from GlobalVocabulary.vectorize_query()
            mode: "file", "chunk", or "both"
            language: Optional language filter
            limit: Max results
            restrict_paths: Exact path set to constrain retrieval to (MatchAny)
            path_text_tokens: Whole tokens that must appear in the path
                (MatchText; requires the text indexes)

        Returns:
            List of SearchResult with degraded=True
        """
        client = await self._get_client()
        conditions = self._conditions(mode, language, restrict_paths, path_text_tokens)
        response = await client.query_points(
            collection,
            query=QdrantSparseVector(
                indices=sparse_query.indices,
                values=sparse_query.values,
            ),
            using="sparse",
            limit=limit,
            query_filter=Filter(must=conditions) if conditions else None,  # type: ignore[arg-type]
        )
        results = (
            _search_result(point.payload, point.score or 0.0, degraded=True)
            for point in response.points
        )
        return [result for result in results if result is not None]

    # =========================================================================
    # Exact Match Search - Code-search-specific (fallback for semantic failures)
    # =========================================================================

    async def rollup_files(
        self, collection: str, results: list[SearchResult]
    ) -> list[SearchResult]:
        """Return the strongest summary or source match for each canonical file."""
        best: dict[str, SearchResult] = {}
        for result in results:
            if result.path not in best or result.score > best[result.path].score:
                best[result.path] = result
        if not best:
            return []
        client = await self._get_client()
        files = await client.retrieve(
            collection,
            ids=[self._point_id("file", path) for path in best],
            with_payload=True,
            with_vectors=False,
        )
        payloads = {point.payload["path"]: point.payload for point in files if point.payload}
        return sorted(
            [
                result.model_copy(
                    update={
                        "point_type": "file",
                        "summary": payloads[path].get("summary"),
                        "line_count": payloads[path].get("line_count"),
                    }
                )
                for path, result in best.items()
                if path in payloads
            ],
            key=lambda result: result.score,
            reverse=True,
        )

    # Safety limit for scroll loops to prevent runaway resource consumption
    _MAX_SCROLL_ITERATIONS = 1000  # 1000 * 1000 = 1M points max

    # Candidate pool size for exact-match ranking. The scan collects matches
    # up to max(limit, this) and then returns the highest-scored `limit` of
    # them, rather than the first `limit` encountered in scroll order. Scroll
    # order is point-id order, unrelated to match quality, so a high-value
    # name match (score 3.0) for a widely-referenced symbol could otherwise be
    # crowded out by lower-value content matches (1.0) that happen to scroll
    # first — e.g. `cls:Foo` returning test files that mention Foo but never
    # the definition of Foo itself. A pool well above any realistic
    # per-symbol match count keeps that from happening while bounding both the
    # scan cost and the memory held during ranking.
    _EXACT_MATCH_RANK_POOL = 500

    # Score of an exact match in a symbol's name; summaries score 2.0, content 1.0.
    _NAME_SCORE = 3.0

    # Payload fields needed for exact match search (avoiding full content load)
    # This reduces payload size significantly (2-10x faster for large codebases)
    _EXACT_MATCH_PAYLOAD_FIELDS = [
        "type",
        "path",
        "name",
        "summary",
        "content",
        "context",
        "source_coverage",
        "language",
        "chunk_type",
        "start_line",
        "end_line",
        "start_byte",
        "end_byte",
        "line_count",
    ]

    # Fields covered by the full-text payload indexes that pre-filter
    # exact-match scans; must stay in sync with the fields scanned in
    # _exact_match_scan. Deliberately excludes "path": these fields feed
    # the should-conditions of the exact-match fast path, and including
    # path there would admit path-token candidates into content scans.
    _TEXT_INDEX_FIELDS = ("content", "name", "summary")

    # All fields that get a full-text payload index. Includes "path" for
    # retrieval-layer pushdown of filename constraints (file: patterns),
    # which is applied as a must-condition, never a should-condition.
    _TEXT_INDEXED_PAYLOAD_FIELDS = (*_TEXT_INDEX_FIELDS, "path")

    # Mirrors TextIndexParams.max_token_len on the indexes below: longer
    # tokens are never indexed, so a query containing a longer word must
    # skip the indexed fast path (verified against Qdrant: such a query
    # matches nothing at all through MatchText).
    _TEXT_INDEX_MAX_TOKEN_LEN = 64

    async def _ensure_text_indexes(self, collection: str) -> bool:
        """Create full-text payload indexes for exact-match pre-filtering.

        Idempotent (Qdrant ignores creation of an already-existing index)
        and attempted once per collection per process. Returns True only
        when the indexes are known to exist with the documented
        parameters. After a creation failure the fast path must not be
        used at all: a partially-indexed or unindexed MatchText filter is
        evaluated with Qdrant's default tokenization rather than the
        parameters _text_prefilter_applicable assumes, and a partial
        fast-path hit would suppress the exhaustive fallback.
        """
        if collection in self._text_indexed_collections:
            return True
        if collection in self._text_index_failed_collections:
            return False
        params = TextIndexParams(
            type=TextIndexType.TEXT,
            tokenizer=TokenizerType.WORD,
            lowercase=True,
            min_token_len=1,
            max_token_len=self._TEXT_INDEX_MAX_TOKEN_LEN,
        )
        try:
            await self._core.ensure_payload_indexes(
                collection, [(field, params) for field in self._TEXT_INDEXED_PAYLOAD_FIELDS]
            )
        except Exception as e:
            # Remember the failure so an unhealthy Qdrant isn't hammered
            # on every search; the next process retries.
            logger.warning(f"Could not create text indexes on {collection}: {e}")
            self._text_index_failed_collections.add(collection)
            return False
        self._text_indexed_collections.add(collection)
        return True

    def _text_prefilter_applicable(self, query: str) -> bool:
        """Whether the MatchText fast path is safe for this query.

        The pre-filter must never drop a point the regex scan would
        accept. Two query shapes cannot honor that: one with no
        alphanumeric content produces no MatchText tokens at all, and one
        containing a word longer than max_token_len queries a token that
        was never indexed. Whitespace-delimited word length bounds any
        tokenizer's token length from above, so this check is
        conservative: it may skip the fast path unnecessarily, never the
        reverse.
        """
        if not any(c.isalnum() for c in query):
            return False
        return all(len(word) <= self._TEXT_INDEX_MAX_TOKEN_LEN for word in query.split())

    async def exact_match_search(
        self,
        collection: str,
        query: str,
        mode: Literal["file", "chunk", "both"] = "both",
        language: str | None = None,
        limit: int = 10,
        restrict_paths: list[str] | None = None,
        path_text_tokens: list[str] | None = None,
        path_predicate: Callable[[str], bool] | None = None,
        rank: bool = True,
        names_only: bool = False,
        result_predicate: Callable[[SearchResult], bool] | None = None,
        source_only: bool = False,
    ) -> list[SearchResult]:
        """
        Exact search for a phrase in the stored content, names and summaries.

        Scans stored content/name/summary fields for word-boundary
        matches. For eligible queries (see _text_prefilter_applicable) a
        Qdrant MatchText pre-filter narrows the scroll to points that
        contain every query token, and the regex scoring runs only on
        those candidates: a word-boundary regex hit implies the literal
        query's own tokens are present, so the pre-filter cannot drop
        regex matches, while MatchText's anywhere-in-field token matching
        only adds candidates the regex then rejects. If the fast path
        yields nothing, the exhaustive scan runs as a safety net — which
        also preserves the substring fallback for oversized fields (see
        _safe_regex_search inside _exact_match_scan), the one case the
        pre-filter cannot see.

        Path pushdown (restrict_paths / path_text_tokens) joins the
        must-conditions of BOTH the fast-path filter and the exhaustive
        query_filter. That is what makes the scroll loop's early
        termination (it stops after 10 high-quality hits) safe under
        filename or changed-set constraints: without the pushdown, hits
        in OTHER files could exhaust the scan budget before the
        constrained file was ever reached, and the post-filter would then
        return nothing despite a real match existing in the index.

        path_predicate carries the caller's PRECISE path constraint (e.g.
        the fnmatch semantics of a file: pattern, which path_text_tokens
        only approximates as a superset). Points failing it are skipped
        before they can count toward the result limit or the early
        termination threshold, so token-level false positives (init hits
        in db_pool.py while searching file:db.py) cannot exhaust the scan
        budget either.

        result_predicate checks constraints such as the kind of a named
        definition before a hit can count toward either limit. source_only
        requires a match in actual source text, not a display name or overview.

        rank (default True) returns the highest-scored ``limit`` matches by
        scanning a larger candidate pool and sorting by field-tier score, so
        a name match is not crowded out of a definition lookup by content
        matches that scroll ahead of it. Callers that deliberately discard
        the top tier — ``find_references`` drops the name-equal definition to
        surface usages — pass ``rank=False`` to keep the first ``limit``
        matches in scroll order instead, so the tier they want is not ranked
        away before they filter. rank=False also disables the high-quality
        early termination: a caller that discards the top tier (or applies an
        un-pushed path:/scope: post-filter) must see the full scroll-order
        pool up to ``limit``, not a scan cut short once enough name/summary
        matches are reached and then dropped, which would starve the lower
        tier across later scroll pages. ``scan_cap`` still bounds the scan.

        names_only looks up what is defined under a name. It reads nothing but
        the points whose name contains it, and never scans the collection, so
        it is cheap enough to accompany another search.
        """
        # An empty or whitespace-only query has no phrase to match. Without this
        # guard re.escape("") yields a zero-width r"\b\b" pattern that matches
        # every field containing a word boundary, flooding results with unrelated
        # points (reachable via a quote-only query such as '"').
        if not query.strip():
            return []

        client = await self._get_client()
        query_lower = query.lower()
        conditions = self._conditions(mode, language, restrict_paths, path_text_tokens)

        # Pre-compile regex pattern outside loop with IGNORECASE (15-25% faster fallback search)
        # Using IGNORECASE avoids .lower() calls on each field
        try:
            # Constrain an edge only when it is itself a word character. A
            # word-char edge must not sit inside a larger identifier, so
            # "property" does not match "properties"; this is the `\b` behavior.
            # A non-word edge is its own delimiter and must match whether it abuts
            # whitespace, a line start, or an identifier: a plain `\b` requires a
            # word character on the query side, so it missed line-start tokens
            # like a `@property` decorator or `#include`, while a symmetric
            # `(?<!\w)...(?!\w)` would wrongly reject punctuation attached to an
            # identifier (`.then` in `promise.then`, `std::` in `std::vector`).
            # Edge-conditional assertions handle both.
            left = r"(?<!\w)" if re.match(r"\w", query) else ""
            right = r"(?!\w)" if re.search(r"\w\Z", query) else ""
            compiled_pattern = re.compile(left + re.escape(query) + right, re.IGNORECASE)
        except re.error as e:
            logger.warning(f"Regex compilation failed for query '{query[:50]}': {e}")
            compiled_pattern = None  # Fall back to substring search

        async def scan(scroll_filter: Filter | None) -> list[SearchResult]:
            return await self._exact_match_scan(
                client,
                collection,
                scroll_filter,
                compiled_pattern,
                query_lower,
                query,
                limit,
                path_predicate=path_predicate,
                result_predicate=result_predicate,
                source_only=source_only,
                rank=rank,
            )

        if self._text_prefilter_applicable(query) and await self._ensure_text_indexes(collection):
            fields = ("name",) if names_only else self._TEXT_INDEX_FIELDS
            if source_only:
                fields = ("content",)
            candidates = [FieldCondition(key=f, match=MatchText(text=query)) for f in fields]
            try:
                results = await scan(Filter(must=conditions, should=candidates))  # type: ignore[arg-type]
            except Exception as e:
                logger.warning(f"Full-text pre-filtered scan failed for {collection}: {e}")
                results = []
            if names_only:
                return [result for result in results if result.score == self._NAME_SCORE]
            if results:
                return results

        if names_only:
            return []
        return await scan(Filter(must=conditions) if conditions else None)  # type: ignore[arg-type]

    async def _exact_match_scan(  # noqa: PLR0912, PLR0915
        self,
        client: AsyncQdrantClient,
        collection: str,
        scroll_filter: Filter | None,
        compiled_pattern: re.Pattern[str] | None,
        query_lower: str,
        query: str,
        limit: int,
        path_predicate: Callable[[str], bool] | None = None,
        rank: bool = True,
        result_predicate: Callable[[SearchResult], bool] | None = None,
        source_only: bool = False,
    ) -> list[SearchResult]:
        """Scroll the collection, score word-boundary matches, and return the
        highest-scored ``limit`` of them.

        Matching and scoring are independent of how scroll_filter was
        built, so the pre-filtered fast path and the exhaustive fallback
        share this loop unchanged. Points whose path fails path_predicate
        are skipped before they can count toward the pool or the early
        termination threshold (see exact_match_search).

        When ``rank`` is set the scan collects a candidate pool of up to
        ``max(limit, _EXACT_MATCH_RANK_POOL)`` matches and then sorts by score
        so the returned ``limit`` are the best matches, not merely the first
        ones reached in (quality-agnostic) scroll order — without ranking, a
        lone name match could be crowded out by lower-value content matches
        that scroll ahead of it. When ``rank`` is False the scan keeps the
        first ``limit`` matches in scroll order, for callers that discard the
        top tier and must not have it ranked to the front first (see
        exact_match_search).
        """
        results: list[SearchResult] = []
        offset = None
        high_quality_count = 0  # Track high-quality matches for early termination

        # When ranking, collect a pool larger than the caller's limit so a
        # late-scrolling high-value match still makes it in, then rank and
        # truncate at the end. When not ranking, stop at limit in scroll order.
        scan_cap = max(limit, self._EXACT_MATCH_RANK_POOL) if rank else limit

        # Early termination thresholds
        _EARLY_TERMINATION_THRESHOLD = 10
        _HIGH_QUALITY_SCORE = 2.5  # Reached by name matches only

        def _safe_regex_search(
            compiled: re.Pattern[str] | None,
            text: str,
            fallback_query: str,
            timeout_chars: int = 50000,
        ) -> re.Match[str] | bool | None:
            """
            Safe regex search with size limit to prevent catastrophic backtracking.

            For very large texts or invalid patterns, fall back to simple substring match.
            Returns Match object, True (for substring fallback), or None.
            """
            if not text:
                return None
            if len(text) > timeout_chars or compiled is None:
                # Fall back to simple case-insensitive substring for large texts or invalid patterns
                return fallback_query in text.lower()
            return compiled.search(text)

        for _iteration in range(self._MAX_SCROLL_ITERATIONS):
            if len(results) >= scan_cap:
                break
            # Early termination: once enough high-quality (name/summary) matches
            # are in hand, stop scrolling. This is only safe when ranking: a
            # rank=False caller post-processes the full scroll-order pool
            # (find_references discards the name-match definitions to surface
            # usages; search_codebase applies un-pushed path:/scope: filters),
            # so cutting the scroll short on high-quality count starves the
            # lower-tier matches it actually wants. scan_cap still bounds the
            # rank=False scan.
            if rank and high_quality_count >= _EARLY_TERMINATION_THRESHOLD:
                break
            points, offset = await client.scroll(
                collection,
                scroll_filter=scroll_filter,
                limit=1000,  # Increased from 200 for 25-40% faster fallback
                offset=offset,
                with_payload=self._EXACT_MATCH_PAYLOAD_FIELDS,
            )

            for point in points:
                p = point.payload or {}
                point_type = p.get("type", "")

                # Skip metadata point
                if point_type == "__metadata__":
                    continue

                if source_only and not p.get("source_coverage", True):
                    continue

                # Precise path constraint: skip before any match counting
                # so path false positives cannot consume the result limit
                # or trip early termination.
                if path_predicate is not None and not path_predicate(str(p.get("path") or "")):
                    continue

                # Check for word boundary match in searchable fields
                # Using IGNORECASE regex avoids .lower() calls
                content = p.get("content", "") or ""
                summary = p.get("summary", "") or ""
                name = p.get("name", "") or ""

                # Check each field separately for field-based scoring
                # No .lower() needed since regex has IGNORECASE flag
                name_match = _safe_regex_search(compiled_pattern, name, query_lower)
                summary_match = _safe_regex_search(compiled_pattern, summary, query_lower)
                content_match = _safe_regex_search(compiled_pattern, content, query_lower)
                if source_only and not content_match:
                    continue

                if name_match or summary_match or content_match:
                    # Field-based scoring: name > summary > content
                    score = self._NAME_SCORE if name_match else 2.0 if summary_match else 1.0
                    result = _search_result(p, score)
                    if result is None or (result_predicate and not result_predicate(result)):
                        continue

                    # Track high-quality results for early termination
                    if score >= _HIGH_QUALITY_SCORE:
                        high_quality_count += 1

                    results.append(result)

                    if len(results) >= scan_cap:
                        break

            if offset is None:
                break
        else:
            # Loop completed without break - hit max iterations
            logger.warning(
                f"exact_match_search exceeded {self._MAX_SCROLL_ITERATIONS} iterations "
                f"for query '{query[:50]}...' in collection {collection}"
            )

        if rank:
            # Rank by score (stable sort preserves scroll order within a tier)
            # and return the best `limit`, so high-value matches deeper in the
            # pool are not lost to the truncation.
            results.sort(key=lambda r: r.score, reverse=True)
        return results[:limit]

    # =========================================================================
    # Metadata Storage - Adapted from vector-core
    # =========================================================================

    async def store_metadata(
        self,
        collection: str,
        codebase_path: str,
        *,
        indexing_in_progress: bool | None = None,
    ) -> None:
        """Store collection metadata.

        Records the configured embedding model alongside the codebase path so
        a later model swap that keeps the same output dimension can still be
        detected when the collection is reused. The model key is omitted when
        no model is configured (auto-detect setups that leave it empty).
        """
        existing = await self._core.get_metadata(collection)
        metadata: dict[str, Any] = dict(existing or {})
        metadata["codebase_path"] = codebase_path
        metadata["embedding_model"] = self.identity.model
        metadata["embedding_cache_namespace"] = self.identity.namespace
        metadata["embedding_identity"] = self.identity.to_dict()
        metadata["source_policy_version"] = self.identity.preprocessing.rsplit(
            ":codesearch-source-", 1
        )[1]
        if indexing_in_progress is not None:
            metadata["indexing_in_progress"] = indexing_in_progress
        else:
            metadata.setdefault("indexing_in_progress", False)
        await _finish_qdrant_write(self._core.store_metadata(collection, metadata))

    async def get_metadata(self, collection: str) -> dict[str, Any] | None:
        """Get collection metadata."""
        return await self._core.get_metadata(collection)

    async def infer_codebase_path(self, collection: str) -> str | None:
        """
        Infer codebase path from file points when metadata is missing.

        Looks at abs_path of the first file point and extracts the root directory.
        """
        client = await self._get_client()

        try:
            # Get one file point to extract the abs_path
            points, _ = await client.scroll(
                collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(key="type", match=MatchValue(value="file")),
                    ],
                ),
                limit=1,
                with_payload=["abs_path", "path"],
            )

            if points and points[0].payload:
                abs_path = str(points[0].payload.get("abs_path", ""))
                rel_path = str(points[0].payload.get("path", ""))

                if abs_path and rel_path:
                    # Remove the relative path from absolute to get codebase root
                    # e.g., abs_path="/home/user/project/src/main.py", rel_path="src/main.py"
                    # -> codebase = "/home/user/project"
                    if abs_path.endswith(rel_path):
                        codebase: str = abs_path[: -len(rel_path)].rstrip("/")
                        return codebase

            return None
        except (KeyError, AttributeError, TypeError, UnexpectedResponse) as e:
            logger.debug(f"Could not extract codebase from point: {e}")
            return None
