"""Search query execution with intelligent query planning."""

from __future__ import annotations

import fnmatch
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "DenseQueryPreparation",
    "QueryPlan",
    "QueryType",
    "filter_retry_limit",
    "path_filter",
    "path_pushdown_tokens",
    "prepare_dense_query",
    "prepare_sparse_query",
    "search_codebase",
]

from pydantic import BaseModel, ConfigDict
from vector_core import EmbeddingClient, GlobalVocabulary, SparseVector
from vector_core.embeddings.client import CircuitBreakerOpenError

from mcp_codesearch.search.preprocess import (
    ParsedQuery,
    file_pattern_pushdown_tokens,
    preprocess_query,
    quoted_phrase,
)
from mcp_codesearch.settings import PATH_BOOST_MAX, PATH_BOOST_PATTERNS
from mcp_codesearch.storage.qdrant import (
    QdrantStorage,
    SearchResult,
)

logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Query classification for routing optimization."""

    NAME_ONLY = auto()  # fn:X, class:X with no semantic text
    NAME_SEMANTIC = auto()  # fn:X + additional text to search
    SEMANTIC = auto()  # Pure natural language query
    EXACT_PHRASE = auto()  # Quoted exact string


class QueryPlan(BaseModel):
    """
    Query execution plan for optimized search routing.

    Different query types benefit from different search strategies:
    - NAME_ONLY: Skip embedding, just do exact name lookup
    - NAME_SEMANTIC: Name lookup first, then semantic search
    - SEMANTIC: Hybrid search with exact match fallback
    - EXACT_PHRASE: Prioritize exact match, skip semantic
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    query_type: QueryType
    search_text: str  # Text for embedding/semantic search
    name_filter: str | None  # Function/class name to filter on
    skip_embedding: bool  # Can skip expensive embedding generation


@dataclass(frozen=True)
class DenseQueryPreparation:
    """Dense query work completed before entering a shared index snapshot."""

    vector: list[float] | None = None
    degraded_reason: str | None = None

    @property
    def warning(self) -> str:
        """What to tell the reader of results found without this vector."""
        return keyword_only_warning(self.degraded_reason) if self.degraded_reason else ""


def keyword_only_warning(reason: object) -> str:
    """Say that the embedding service could not be used, and what that means."""
    return f"results use keyword matching only, as the embedding service is unavailable: {reason}"


def _plan_query(query: str, parsed: ParsedQuery) -> QueryPlan:
    """
    Analyze query and create optimal execution plan.

    Routes queries to minimize unnecessary work:
    - "fn:handleRequest" → NAME_ONLY (skip embedding)
    - "fn:handleRequest websocket" → NAME_SEMANTIC (name lookup + semantic)
    - "error handling code" → SEMANTIC (full hybrid search)
    - '"exact phrase"' → EXACT_PHRASE (skip semantic)
    """
    has_name_filter = bool(parsed.function_name or parsed.class_name)
    has_semantic_text = bool(parsed.text and parsed.text.strip())

    if (phrase := quoted_phrase(parsed.text)) is not None:
        # Exact phrase search - skip semantic, use exact match
        return QueryPlan(
            query_type=QueryType.EXACT_PHRASE,
            search_text=phrase,
            name_filter=None,
            skip_embedding=True,
        )

    if has_name_filter and not has_semantic_text:
        # Pure name lookup - no need for embedding
        name = parsed.function_name or parsed.class_name
        return QueryPlan(
            query_type=QueryType.NAME_ONLY,
            search_text=name or "",  # Use name for any text matching
            name_filter=name,
            skip_embedding=True,
        )

    if has_name_filter and has_semantic_text:
        # Name filter + semantic context
        return QueryPlan(
            query_type=QueryType.NAME_SEMANTIC,
            search_text=parsed.text or query,
            name_filter=parsed.function_name or parsed.class_name,
            skip_embedding=False,
        )

    # Default: pure semantic search
    return QueryPlan(
        query_type=QueryType.SEMANTIC,
        search_text=parsed.text or query,
        name_filter=None,
        skip_embedding=False,
    )


async def prepare_dense_query(
    query: str,
    embedder: EmbeddingClient,
) -> DenseQueryPreparation:
    """Embed semantic query text without holding an index consistency lock."""
    processed_query, parsed = preprocess_query(query)
    plan = _plan_query(query, parsed)
    if plan.skip_embedding:
        return DenseQueryPreparation()
    try:
        vector = await embedder.embed_single_cached(
            processed_query or plan.search_text, role="query"
        )
        return DenseQueryPreparation(vector=vector)
    except CircuitBreakerOpenError as exc:
        return DenseQueryPreparation(degraded_reason=str(exc))


def prepare_sparse_query(
    query: str,
    global_vocab: GlobalVocabulary,
) -> SparseVector | None:
    """Build the sparse vector under one global vocabulary generation."""
    processed_query, parsed = preprocess_query(query)
    plan = _plan_query(query, parsed)
    if plan.skip_embedding:
        return None
    return global_vocab.vectorize_query(processed_query or plan.search_text)


def _apply_path_boost(results: list[SearchResult]) -> list[SearchResult]:
    """Prefer source code to tests, and both to vendored and generated code.

    Adds the path preferences of the settings, bounded by PATH_BOOST_MAX, and
    sorts by the result. They are sized for scores whose best semantic hit is 1:
    raw RRF scores, at most 0.03, would be sorted by path alone.

    Scores are NOT clamped to an upper bound here: exact matches have tiers above
    1.0 (see _merge_results), which clamping would collapse into a tie before the
    sort. _normalize_scores maps everything to [0, 1] afterwards.
    """
    for result in results:
        path = result.path.lower()
        boost = sum(delta for pattern, delta in PATH_BOOST_PATTERNS.items() if pattern in path)
        result.score = max(0.0, result.score + max(-PATH_BOOST_MAX, min(PATH_BOOST_MAX, boost)))
    return sorted(results, key=lambda r: r.score, reverse=True)


def _normalize_scores(results: list[SearchResult]) -> list[SearchResult]:
    """
    Scale scores so that the best one is 1.

    The searches score on different scales: RRF adds up fractions such as 1/61,
    keyword search alone reaches any size, and exact matches count 1 to 3.
    """
    best = max((r.score for r in results), default=0.0)
    if best > 0:
        for r in results:
            r.score /= best
    return results


# A result counts as a "test" result (scope:test / scope:impl) when its path
# sits under a test directory, or its filename / symbol name carries a "test"
# or "spec" word. Matching is tokenized on word boundaries (camelCase humps,
# snake_case, dots, dashes, surrounding punctuation) so conventions like
# tests/, __tests__/, integration_tests/, test_foo, foo_test, UserServiceTest,
# TestUserService, FooSpec, tests.py, foo.test.ts and bar.spec.js are all
# detected, while substrings such as "contest", "latest", "attestation",
# "protest" or "fastest" are not misclassified as tests.
_WORD_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TEST_WORDS = frozenset({"test", "tests", "spec", "specs"})


def _word_tokens(text: str) -> set[str]:
    """Split an identifier or filename into lowercase word tokens."""
    return {tok.lower() for tok in _WORD_SPLIT_RE.split(text) if tok}


def _is_test_result(result: SearchResult) -> bool:
    """Whether a result belongs to test code, by tokenized path/name matching."""
    components = result.path.split("/")
    # Any ancestor directory that tokenizes to a test/spec directory (tests/,
    # __tests__/, spec/, integration_tests/, ...) marks everything under it,
    # including helpers with neutral filenames (e.g. spec/support/factory.rb).
    for directory in components[:-1]:
        if _TEST_WORDS & _word_tokens(directory):
            return True
    # Filename carrying a test/spec word: test_x, x_test, XTest, FooSpec,
    # tests.py, foo.test.ts, bar.spec.js.
    filename = components[-1] if components else ""
    if _TEST_WORDS & _word_tokens(filename):
        return True
    # Symbol name carrying a test/spec word: test_x, TestX, XTest, FooSpec.
    return bool(result.name and _TEST_WORDS & _word_tokens(result.name))


def path_filter(parsed: ParsedQuery, prefix: str = "") -> Callable[[str], bool] | None:
    """Combine every path constraint of a search into one test, or None without any.

    - ``prefix`` is a real path prefix of whole components: ``src`` admits
      ``src/a.py``, but neither ``lib/mysrc/b.py`` nor ``src_helpers/c.py``
    - ``path:X`` matches part of the directories: ``path:code`` admits
      ``src/mcp_codesearch/a.py``, and ``path:app/mod`` admits ``src/app/model/b.py``
    - ``-path:X`` excludes paths containing X
    - ``file:X`` is a glob for the file name, ignoring case
    """
    tests: list[Callable[[str], bool]] = []
    if prefix:
        tests.append(lambda path: path == prefix or path.startswith(f"{prefix}/"))
    if parsed.path_prefix:
        part = parsed.path_prefix.strip("/")
        if "/" in part:
            tests.append(lambda path: f"/{part}" in f"/{path.rpartition('/')[0]}")
        else:
            tests.append(lambda path: part in path.rpartition("/")[0])
    if excluded := parsed.exclude_paths:
        tests.append(lambda path: not any(part in path for part in excluded))
    if parsed.file_pattern:
        glob = parsed.file_pattern.lower()
        tests.append(lambda path: fnmatch.fnmatchcase(path.rpartition("/")[2].lower(), glob))
    return (lambda path: all(test(path) for test in tests)) if tests else None


async def path_pushdown_tokens(
    storage: QdrantStorage, collection: str, *patterns: str | None
) -> list[str]:
    """Extract words that the path of every match contains, for retrieval to filter by.

    Takes prefixes and ``file:`` globs. The words are a guaranteed superset
    prefilter (see file_pattern_pushdown_tokens): constraining retrieval by them
    cannot drop a match, while path_filter keeps the precise semantics. Words that
    are not ASCII are left out, as Qdrant may split them differently, and so is
    every one without text indexes: an unindexed MatchText uses Qdrant's default
    tokenization and is NOT trusted.

    ``path:`` and ``-path:`` cannot be pushed down. They match part of a component,
    so no token-based prefilter is a superset of their matches: "path:earch" must
    match "src/mcp_codesearch/" (mid-token), and "path:src/mcp" must match
    "src/mcpx/" (a component prefix splitting a token).
    """
    tokens = [
        token
        for pattern in patterns
        if pattern
        for token in file_pattern_pushdown_tokens(pattern) or ()
        if token.isascii()
    ]
    return tokens if tokens and await storage._ensure_text_indexes(collection) else []


_DEFINITION_TYPES = {
    "function": {"function", "method"},
    "class": {"class", "class_overview", "struct", "interface", "impl", "enum", "type", "module"},
}


def _is_member(result: SearchResult, cls: str) -> bool:
    """Whether a definition is inside of a class whose name contains ``cls``."""
    enclosing = (part.partition(":") for part in (result.context or "").lower().split("."))
    return any(kind in _DEFINITION_TYPES["class"] and cls in name for kind, _, name in enclosing)


def _definition_filter(parsed: ParsedQuery) -> Callable[[SearchResult], bool] | None:
    """Apply the same name and kind constraints during exact scans and after retrieval."""
    function = (parsed.function_name or "").lower()
    cls = (parsed.class_name or "").lower()
    kinds = _DEFINITION_TYPES.get(parsed.chunk_type or "")
    if not (function or cls or kinds):
        return None

    def matches(result: SearchResult) -> bool:
        # Older points may not record a kind.
        if kinds and result.chunk_type is not None and result.chunk_type not in kinds:
            return False
        name = (result.name or "").lower()
        if cls and not (_is_member(result, cls) if function else cls in name):
            return False
        # A constructor is not its destructor, nor is operator + the same as operator ++.
        if function and (name.startswith("~") or " " in function):
            return function == name
        return function in name

    return matches


def _filter_by_parsed_query(
    results: list[SearchResult],
    parsed: ParsedQuery,
    prefix: str = "",
) -> list[SearchResult]:
    """Drop results that a constraint of the query rules out.

    These are the path constraints (see path_filter), ``fn:X`` and ``class:X``,
    which match part of a chunk's name, or together a method and its class, and
    ``scope:X``, which selects chunk types or test code.
    """
    admits = path_filter(parsed, prefix)
    filtered = [r for r in results if admits(r.path)] if admits else results

    if matches := _definition_filter(parsed):
        filtered = [r for r in filtered if matches(r)]

    # Filter by scope (chunk type)
    if parsed.scope:
        if parsed.scope == "test":
            # Test scope: include only results from test files or test-like names
            filtered = [r for r in filtered if _is_test_result(r)]
        elif parsed.scope == "impl":
            # Implementation scope: exclude test files and test-like names
            filtered = [r for r in filtered if not _is_test_result(r)]
        elif parsed.scope in _DEFINITION_TYPES:
            kinds = _DEFINITION_TYPES[parsed.scope]
            filtered = [r for r in filtered if r.chunk_type in kinds]

    return filtered


def _merge_results(
    exact: list[SearchResult],
    semantic: list[SearchResult],
) -> list[SearchResult]:
    """Put exact matches before semantic ones, without repeating any.

    Semantic scores are at most 1 and those of exact matches 1, 2 or 3, so adding
    one to the latter keeps every tier apart whatever the path preferences add.
    Within a tier, the semantic score decides.
    """

    def key(r: SearchResult) -> tuple[object, ...]:
        return (r.path, *r.span)

    relevance = {key(r): r.score for r in semantic}
    merged: dict[tuple[object, ...], SearchResult] = {}
    for r in exact:
        if key(r) not in merged:
            r.score += 1 + relevance.get(key(r), 0.0) / 2
            merged[key(r)] = r
    for r in semantic:
        merged.setdefault(key(r), r)
    return list(merged.values())


# A query of one word can be the name of something in the code.
_IDENTIFIER = re.compile(r"[^\W\d]\w*")


def filter_retry_limit(pool: int, fetched: int, kept: int, target: int) -> int | None:
    """Widen a full pool if a filter discarded too many hits, up to 1000 candidates.

    Never cap the initial request or make an absent match pull in a whole large index.
    """
    if fetched >= pool and kept < target and 0 < pool < 1000:
        return min(pool * 10, 1000)
    return None


async def search_codebase(  # noqa: PLR0913, PLR0915
    query: str,
    codebase_path: str | Path,
    storage: QdrantStorage,
    embedder: EmbeddingClient,
    global_vocab: GlobalVocabulary,
    mode: Literal["file", "chunk", "both"] = "both",
    language: str | None = None,
    limit: int = 10,
    path_prefix: str | None = None,
    exclude_paths: list[str] | None = None,
    restrict_paths: list[str] | None = None,
    dense_preparation: DenseQueryPreparation | None = None,
    sparse_preparation: SparseVector | None = None,
) -> list[SearchResult]:
    """
    Search indexed codebase with intelligent query planning.

    The query planner optimizes search by routing different query types:
    - NAME_ONLY (fn:X): Skip embedding, use exact name lookup
    - NAME_SEMANTIC (fn:X + text): Name lookup first, then semantic
    - SEMANTIC (natural language): Hybrid search, preceded by what is defined
      under the query if that is one word, and by its literal text if hybrid
      search knows none of its words
    - EXACT_PHRASE ("quoted"): Skip semantic, use exact match

    Args:
        query: Natural language search query
        codebase_path: Root path of codebase
        storage: Qdrant storage instance
        embedder: embedding client instance
        global_vocab: Global vocabulary for sparse vectorization
        mode: Search mode (file/chunk/both)
        language: Optional language filter
        limit: Max results
        path_prefix: Only return results at or below this path, which is relative to
            the codebase and normalized (see path_filter)
        exclude_paths: Exclude results containing these path substrings
        restrict_paths: Exact set of relative paths to constrain retrieval to.
            Pushed into the storage layer as a Qdrant payload filter, so
            matches outside the set never consume the candidate pool.

    Returns:
        List of SearchResult
    """
    abs_path = str(Path(codebase_path).resolve())
    col_name = storage.collection_name(abs_path)

    # Preprocess query (synonyms + structured syntax parsing)
    processed_query, parsed = preprocess_query(query)
    # File summaries carry neither a symbol name nor a definition kind.
    retrieval_mode = "both" if mode == "file" else mode
    if parsed.chunk_type or parsed.scope in _DEFINITION_TYPES:
        retrieval_mode = "chunk"
    parsed.exclude_paths.extend(exclude_paths or ())
    prefix = path_prefix or ""
    admits_path = path_filter(parsed, prefix)

    plan = _plan_query(query, parsed)
    if dense_preparation is None:
        dense_preparation = await prepare_dense_query(query, embedder)
    if sparse_preparation is None and not plan.skip_embedding:
        sparse_preparation = global_vocab.vectorize_query(processed_query or plan.search_text)

    # Any constraint applied after retrieval discards candidates, so it needs a
    # wider pool, or fewer than `limit` results survive.
    post_filter = bool(plan.name_filter or admits_path or parsed.scope)
    fetch_limit = limit * (10 if post_filter else 2)

    path_tokens = await path_pushdown_tokens(storage, col_name, prefix, parsed.file_pattern)

    # Rank exact matches by score before cutting them off, unless a filter the scan
    # does not know could then discard them all (see exact_match_search's rank=).
    # Paths and typed names are checked inside the scan before counting a match.
    rank_exact = not (parsed.scope or mode == "file")
    most_hits = 0  # of the searches in one round

    def counted(hits: list[SearchResult]) -> list[SearchResult]:
        nonlocal most_hits
        most_hits = max(most_hits, len(hits))
        return hits

    async def retrieve(tokens: list[str]) -> list[SearchResult]:
        """Run the planned searches with the given path-token pushdown."""
        shared: dict[str, Any] = {
            "collection": col_name,
            "mode": retrieval_mode,
            "language": language,
            "restrict_paths": restrict_paths,
            "path_text_tokens": tokens or None,
        }

        async def exact(limit: int, **options: Any) -> list[SearchResult]:
            return counted(
                await storage.exact_match_search(
                    query=plan.name_filter or plan.search_text,
                    limit=limit,
                    path_predicate=admits_path,
                    result_predicate=_definition_filter(parsed),
                    rank=rank_exact,
                    **shared,
                    **options,
                )
            )

        if sparse_preparation is None:  # a plan that skips the embedding
            return await exact(fetch_limit)

        if dense_preparation.vector is not None:
            hits = await storage.hybrid_search(
                dense_query=dense_preparation.vector,
                sparse_query=sparse_preparation,
                limit=fetch_limit,
                **shared,
            )
        else:
            logger.info("Keyword search only: %s", dense_preparation.degraded_reason)
            hits = await storage.sparse_only_search(
                sparse_query=sparse_preparation, limit=fetch_limit, **shared
            )
        # Path preferences and the tiers of exact matches are relative to a best of 1.
        semantic = _normalize_scores(counted(hits))

        if plan.name_filter:
            matches = await exact(fetch_limit)
        elif not semantic or not sparse_preparation.indices:
            # The index knows no word of the query. It can still contain its text,
            # such as an operator, or a name that earlier releases did not index.
            matches = await exact(fetch_limit)
        elif _IDENTIFIER.fullmatch(plan.search_text):
            matches = await exact(fetch_limit, names_only=True)
        else:
            matches = []
        return _merge_results(matches, semantic)

    while True:
        most_hits = 0
        results = _apply_path_boost(await retrieve(path_tokens))
        results = _filter_by_parsed_query(results, parsed, prefix)
        if mode == "file":
            results = await storage.rollup_files(col_name, results)
            if len(results) < limit and most_hits >= fetch_limit:
                # A segmented file must not consume the distinct-file result budget.
                fetch_limit *= 2
                continue
        elif post_filter:
            larger = filter_retry_limit(fetch_limit, most_hits, len(results), limit)
            if larger is not None:
                fetch_limit = larger
                continue
        # Retry token pushdown without the heuristic if post-filtering finds no match.
        if not results and path_tokens:
            path_tokens = []
            continue
        break

    # Normalize scores to 0-1 range for consistent interpretation
    return _normalize_scores(results[:limit])
