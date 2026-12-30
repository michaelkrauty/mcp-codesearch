"""Similarity and reference search operations."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from vector_core import EmbeddingServiceError, validate_limit

from mcp_codesearch.indexer.chunker import chunk_file
from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, resolve_language, resolve_scope
from mcp_codesearch.ops.indexing import ensure_index
from mcp_codesearch.ops.models import OpError, ReferencesOpResult, SearchOpResult
from mcp_codesearch.search.preprocess import ParsedQuery
from mcp_codesearch.search.query import (
    filter_retry_limit,
    keyword_only_warning,
    path_filter,
    path_pushdown_tokens,
)
from mcp_codesearch.storage.qdrant import SearchResult


async def run_find_similar(
    code: str,
    path: str | None = None,
    *,
    limit: int = 10,
    language: str | None = None,
    exclude_self: bool = True,
    source: str | Path | None = None,
    deps: Deps = DEFAULT_DEPS,
) -> SearchOpResult:
    """Find indexed chunks similar to ``code``.

    ``exclude_self`` leaves out the file that the code is from, if ``source`` names
    one in the codebase, but keeps copies elsewhere. Of any other code, it leaves
    out every chunk that the code contains.

    Falls back to sparse-only matching (and says so in ``warning``) when the
    embedding service is unavailable.
    """
    if not code or not code.strip():
        raise OpError("the code snippet cannot be empty", "invalid_input")
    limit = validate_limit(limit, default=10)
    language = resolve_language(language)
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

    own_path = None
    if source is not None and (file := Path(source).resolve()).is_relative_to(scope.root):
        own_path = file.relative_to(scope.root).as_posix()

    def normalize(text: str | None) -> str:
        return (text or "").replace("\r\n", "\n").strip().lower()

    normalized = normalize(code)

    @cache
    def overviews(language: str) -> set[str]:
        """What the index has in place of the text of each large class in the code."""
        chunks = chunk_file(code, language)
        return {normalize(c.content) for c in chunks if c.chunk_type == "class_overview"}

    def is_self(result: SearchResult) -> bool:
        if own_path is not None:
            return result.path == own_path
        content = normalize(result.content)
        if content in normalized:
            return bool(content)
        return result.chunk_type == "class_overview" and content in overviews(result.language)

    async with indexing.consistent_read(
        [col_name],
        prepare=lambda: global_vocab.vectorize_query(code),
    ) as snapshot:
        while True:
            if dense_query is not None:
                candidates = await storage.hybrid_search(
                    collection=col_name,
                    dense_query=dense_query,
                    sparse_query=snapshot.prepared,
                    mode="chunk",
                    language=language,
                    limit=fetch_limit,
                    path_text_tokens=path_tokens,
                )
            else:
                candidates = await storage.sparse_only_search(
                    collection=col_name,
                    sparse_query=snapshot.prepared,
                    mode="chunk",
                    language=language,
                    limit=fetch_limit,
                    path_text_tokens=path_tokens,
                )
            results = [
                r
                for r in candidates
                if (not in_scope or in_scope(r.path)) and not (exclude_self and is_self(r))
            ]
            larger = filter_retry_limit(fetch_limit, len(candidates), len(results), limit + 1)
            if larger is None:
                break
            fetch_limit = larger
    return SearchOpResult(
        path=scope.root,
        prefix=scope.prefix,
        index=index.as_read(bool(snapshot.updating)),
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
    symbol_lower = symbol.lower()

    # rank=False keeps matches in scroll order rather than ranking name matches
    # (the definition, score 3.0) first: this search drops the definition to
    # surface usages, so a ranked pool of same-named definitions would crowd
    # out the content references it wants.
    async with indexing.consistent_read([col_name]) as snapshot:
        tokens = await path_pushdown_tokens(storage, col_name, scope.prefix)
        in_scope = path_filter(ParsedQuery(text=""), scope.prefix)
        while True:
            candidates = await storage.exact_match_search(
                collection=col_name,
                query=symbol,
                mode="chunk",
                limit=pool,
                path_text_tokens=tokens or None,
                path_predicate=in_scope,
                rank=False,
                source_only=True,
            )
            results = []
            for r in candidates:
                # Older overviews can predate the source_coverage flag.
                if r.chunk_type in {"class_overview", "file_overview"}:
                    continue
                if symbol_lower not in (r.content or "").lower():
                    continue
                # A Markdown section's name is a breadcrumb, not a declaration.
                if r.chunk_type != "section" and (r.name or "").lower() == symbol_lower:
                    if include_definition:
                        kind = f"[DEFINITION] {r.chunk_type or 'unknown'}"
                        results.append(r.model_copy(update={"chunk_type": kind}))
                else:
                    results.append(r)
            larger = filter_retry_limit(pool, len(candidates), len(results), limit + 1)
            if larger is None:
                break
            pool = larger

    return ReferencesOpResult(
        path=scope.root,
        prefix=scope.prefix,
        index=index.as_read(bool(snapshot.updating)),
        results=results[:limit],
        truncated=len(results) > limit or len(candidates) >= pool,
        symbol=symbol,
    )
