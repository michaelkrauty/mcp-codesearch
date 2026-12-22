"""Similarity and reference search operations."""

from __future__ import annotations

from vector_core import EmbeddingServiceError, validate_limit
from vector_core.embeddings.client import CircuitBreakerOpenError

from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, validate_dir
from mcp_codesearch.ops.indexing import ensure_index
from mcp_codesearch.ops.models import OpError, ReferencesOpResult, SimilarOpResult


async def run_find_similar(
    code: str,
    path: str = ".",
    *,
    limit: int = 10,
    language: str | None = None,
    exclude_self: bool = True,
    deps: Deps = DEFAULT_DEPS,
) -> SimilarOpResult:
    """Find indexed chunks similar to ``code``.

    Falls back to sparse-only matching (and says so in ``fallback_warning``)
    when the embedding service is unavailable.
    """
    if not code or not code.strip():
        raise OpError(
            "code snippet cannot be empty",
            "validation",
            mcp_message="Error: Code snippet cannot be empty.",
        )
    limit = validate_limit(limit, default=10)
    abs_path = validate_dir(path)
    index = await ensure_index(abs_path, deps)

    storage = await deps.storage()
    col_name = storage.collection_name(abs_path)
    embedder = await deps.embedder()
    global_vocab = await deps.global_vocab()
    fetch_limit = limit + (5 if exclude_self else 0)
    indexing = await deps.indexing_service()

    dense_query: list[float] | None = None
    fallback_warning = ""
    try:
        dense_query = await embedder.embed_single_cached(code, role="query")
    except (EmbeddingServiceError, CircuitBreakerOpenError) as exc:
        # Reported through ``fallback_warning``; each frontend surfaces it once.
        fallback_warning = (
            f"embedding service unavailable ({exc}); results use keyword matching only"
        )

    async with indexing.consistent_read(
        [col_name],
        prepare=lambda: global_vocab.vectorize_query(code),
    ) as snapshot:
        sparse_query = snapshot.prepared
        if sparse_query is None:
            raise RuntimeError("Sparse query preparation returned no vector")
        if dense_query is not None:
            results = await storage.hybrid_search(
                collection=col_name,
                dense_query=dense_query,
                sparse_query=sparse_query,
                mode="chunk",
                language=language,
                limit=fetch_limit,
            )
        else:
            results = await storage.sparse_only_search(
                collection=col_name,
                sparse_query=sparse_query,
                mode="chunk",
                language=language,
                limit=fetch_limit,
            )

    if exclude_self:
        normalized = code.strip().lower()
        results = [r for r in results if not r.content or r.content.strip().lower() != normalized][
            :limit
        ]
    return SimilarOpResult(abs_path, index, results, fallback_warning)


async def run_find_references(
    symbol: str,
    path: str = ".",
    *,
    limit: int = 20,
    include_definition: bool = False,
    deps: Deps = DEFAULT_DEPS,
) -> ReferencesOpResult:
    """Find chunks that mention ``symbol``; definitions are tagged ``[DEFINITION]``."""
    if not symbol or not symbol.strip():
        raise OpError(
            "symbol name cannot be empty",
            "validation",
            mcp_message="Error: Symbol name cannot be empty.",
        )
    symbol = symbol.strip()
    limit = validate_limit(limit, default=20)
    abs_path = validate_dir(path)
    index = await ensure_index(abs_path, deps)

    storage = await deps.storage()
    col_name = storage.collection_name(abs_path)
    indexing = await deps.indexing_service()

    # rank=False keeps matches in scroll order rather than ranking name matches
    # (the definition, score 3.0) first: this search drops the definition to
    # surface usages, so a ranked pool of same-named definitions would crowd
    # out the content references it wants.
    async with indexing.consistent_read([col_name]):
        candidates = await storage.exact_match_search(
            collection=col_name,
            query=symbol,
            mode="chunk",
            limit=limit * 3,
            rank=False,
        )

    results = []
    symbol_lower = symbol.lower()
    for r in candidates:
        content_lower = (r.content or "").lower()
        name_lower = (r.name or "").lower()
        is_definition = name_lower == symbol_lower
        if is_definition and not include_definition:
            continue
        if symbol_lower in content_lower or symbol_lower in name_lower:
            if is_definition:
                r.chunk_type = f"[DEFINITION] {r.chunk_type or 'unknown'}"
            results.append(r)
        if len(results) >= limit:
            break
    return ReferencesOpResult(abs_path, symbol, index, results)
