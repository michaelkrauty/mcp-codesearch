"""Similarity and reference search operations."""

from __future__ import annotations

from vector_core import EmbeddingServiceError, validate_limit

from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, resolve_scope
from mcp_codesearch.ops.indexing import ensure_index
from mcp_codesearch.ops.models import OpError, ReferencesOpResult, SearchOpResult
from mcp_codesearch.search.preprocess import ParsedQuery
from mcp_codesearch.search.query import keyword_only_warning, path_filter, path_pushdown_tokens


async def run_find_similar(
    code: str,
    path: str | None = None,
    *,
    limit: int = 10,
    language: str | None = None,
    exclude_self: bool = True,
    deps: Deps = DEFAULT_DEPS,
) -> SearchOpResult:
    """Find indexed chunks similar to ``code``.

    Falls back to sparse-only matching (and says so in ``warning``) when the
    embedding service is unavailable.
    """
    if not code or not code.strip():
        raise OpError("the code snippet cannot be empty", "invalid_input")
    limit = validate_limit(limit, default=10)
    scope = await resolve_scope(path, deps)
    index = await ensure_index(scope.root, deps)

    storage = await deps.storage()
    col_name = storage.collection_name(scope.root)
    embedder = await deps.embedder()
    global_vocab = await deps.global_vocab()
    indexing = await deps.indexing_service()

    # One more than asked for tells whether there are more.
    fetch_limit = limit + 1 + (5 if exclude_self else 0)
    in_scope = path_filter(ParsedQuery(text=""), scope.prefix)
    if in_scope:
        fetch_limit *= 10
    path_tokens = await path_pushdown_tokens(storage, col_name, scope.prefix) or None

    dense_query: list[float] | None = None
    warning = ""
    try:
        dense_query = await embedder.embed_single_cached(code, role="query")
    except EmbeddingServiceError as e:
        warning = keyword_only_warning(e)

    async with indexing.consistent_read(
        [col_name],
        prepare=lambda: global_vocab.vectorize_query(code),
    ) as snapshot:
        if dense_query is not None:
            results = await storage.hybrid_search(
                collection=col_name,
                dense_query=dense_query,
                sparse_query=snapshot.prepared,
                mode="chunk",
                language=language,
                limit=fetch_limit,
                path_text_tokens=path_tokens,
            )
        else:
            results = await storage.sparse_only_search(
                collection=col_name,
                sparse_query=snapshot.prepared,
                mode="chunk",
                language=language,
                limit=fetch_limit,
                path_text_tokens=path_tokens,
            )

    if in_scope:
        results = [r for r in results if in_scope(r.path)]
    if exclude_self:
        normalized = code.strip().lower()
        results = [r for r in results if not r.content or r.content.strip().lower() != normalized]
    return SearchOpResult(
        path=scope.root,
        prefix=scope.prefix,
        index=index,
        results=results[:limit],
        truncated=len(results) > limit,
        warning=warning,
    )


async def run_find_references(
    symbol: str,
    path: str | None = None,
    *,
    limit: int = 20,
    include_definition: bool = False,
    deps: Deps = DEFAULT_DEPS,
) -> ReferencesOpResult:
    """Find chunks that mention ``symbol``; definitions are tagged ``[DEFINITION]``."""
    if not symbol or not symbol.strip():
        raise OpError("the symbol name cannot be empty", "invalid_input")
    symbol = symbol.strip()
    limit = validate_limit(limit, default=20)
    scope = await resolve_scope(path, deps)
    index = await ensure_index(scope.root, deps)

    storage = await deps.storage()
    col_name = storage.collection_name(scope.root)
    indexing = await deps.indexing_service()
    pool = (limit + 1) * 3

    # rank=False keeps matches in scroll order rather than ranking name matches
    # (the definition, score 3.0) first: this search drops the definition to
    # surface usages, so a ranked pool of same-named definitions would crowd
    # out the content references it wants.
    async with indexing.consistent_read([col_name]):
        candidates = await storage.exact_match_search(
            collection=col_name,
            query=symbol,
            mode="chunk",
            limit=pool,
            path_text_tokens=await path_pushdown_tokens(storage, col_name, scope.prefix) or None,
            path_predicate=path_filter(ParsedQuery(text=""), scope.prefix),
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
    return ReferencesOpResult(
        path=scope.root,
        prefix=scope.prefix,
        index=index,
        results=results[:limit],
        truncated=len(results) > limit or len(candidates) >= pool,
        symbol=symbol,
    )
