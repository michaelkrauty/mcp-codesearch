"""Search operations: single codebase, multiple codebases, and changed files."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from vector_core import validate_limit
from vector_core.search import reciprocal_rank_fusion

from mcp_codesearch.ops._common import (
    DEFAULT_DEPS,
    Deps,
    as_op_error,
    prefix_in,
    resolve_language,
    resolve_root,
    resolve_scope,
)
from mcp_codesearch.ops.git import changed_files
from mcp_codesearch.ops.indexing import ensure_index
from mcp_codesearch.ops.models import (
    ChangedSearchOpResult,
    GlobalSearchHit,
    MultiSearchOpResult,
    MultiSearchSection,
    OpError,
    SearchOpResult,
)
from mcp_codesearch.search import query as search_query
from mcp_codesearch.search.preprocess import parse_query, quoted_phrases
from mcp_codesearch.services.search_service import SearchQuery

if TYPE_CHECKING:
    from vector_core import SparseVector

    from mcp_codesearch.storage.qdrant import SearchResult

logger = logging.getLogger(__name__)

Mode = Literal["file", "chunk", "both"]

# Beyond this many changed files, run_search_changed post-filters a bounded
# candidate pool instead of pushing the path set into retrieval.
MAX_PUSHDOWN_PATHS = 500


def _check_query(query: str) -> None:
    """Reject a query that is empty, or has nothing but empty quotes besides filters.

    Several phrases are rejected as well, as only one can be matched exactly.
    """
    text = parse_query(query or "").text
    if not query or not query.strip() or (text and not text.replace('"', "").strip()):
        raise OpError(
            "the query cannot be empty. Describe what the code does, such as 'websocket "
            "reconnection', or name it: fn:parse, class:Config, 'auth path:src -path:test'.",
            "invalid_input",
        )
    if len(quoted_phrases(query)[0]) > 1:
        raise OpError(
            "only one quoted phrase can be matched exactly. Search for each on its own, or "
            "leave out the quotes to search by meaning.",
            "invalid_input",
        )


async def run_code_search(
    query: str,
    path: str | None = None,
    *,
    mode: Mode = "both",
    limit: int = 10,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_paths: list[str] | None = None,
    deps: Deps = DEFAULT_DEPS,
) -> SearchOpResult:
    """Semantic search over one codebase, indexing it incrementally first."""
    _check_query(query)
    limit = validate_limit(limit, default=10)
    language = resolve_language(language)
    scope = await resolve_scope(path, deps)
    prefix = prefix_in(scope, path_prefix)
    index = await ensure_index(scope.root, deps)

    search = await deps.search_service()
    if index.changed:
        search.invalidate_cache(scope.root)
    response = await search.search(
        SearchQuery(
            query=query,
            path=scope.root,
            mode=mode,
            limit=limit,
            language=language,
            path_prefix=prefix,
            exclude_paths=exclude_paths,
        ),
        skip_cache=index.changed,
    )
    return SearchOpResult(
        path=scope.root,
        prefix=scope.prefix,
        index=index.as_read(response.updating),
        results=response.results,
        truncated=response.truncated,
        warning=response.warning,
        inferred_language=response.inferred_language,
    )


async def run_search_multiple(
    query: str,
    paths: list[str],
    *,
    mode: Mode = "both",
    limit: int = 10,
    language: str | None = None,
    global_ranking: bool = False,
    deps: Deps = DEFAULT_DEPS,
) -> MultiSearchOpResult:
    """Search several codebases concurrently.

    Grouped (default): one :class:`MultiSearchSection` per codebase, in input
    order. ``global_ranking``: one list fused across codebases with Reciprocal
    Rank Fusion, which ranks by position and so tolerates raw scores from
    different collections not being comparable.

    A codebase that fails is reported in its section. Only if every one fails, so
    does the search, but a path that names no directory is an error at once.
    """
    _check_query(query)
    limit = validate_limit(limit, default=10)
    language = resolve_language(language)
    if not paths:
        raise OpError("paths cannot be empty", "invalid_input")
    invalid = []
    for path in paths:
        try:
            resolve_root(path)
        except OpError as e:
            invalid.append(e.message)
    if invalid:
        raise OpError("; ".join(invalid), "invalid_input")

    run = _search_globally if global_ranking else _search_grouped
    result = await run(query, paths, mode, limit, language, deps)
    failed = result.failed
    if len(failed) == len(paths):
        raise OpError(
            "; ".join(f"{source}: {error.message}" for source, error in failed),
            failed[0][1].code,
            mcp_message="; ".join(f"{source}: {error.mcp_message}" for source, error in failed),
        )
    return result


def _section_error(source: str, error: Exception) -> OpError:
    """Turn the failure of one codebase into its section's error.

    An unexpected one is logged in full but kept out of the MCP reply, as it could
    carry sensitive paths; a local CLI user gets the exception text.
    """
    failure = as_op_error(error)
    if failure.code == "internal_error":
        logger.error("Search failed for %s: %s", source, failure.message)
        failure.mcp_message = "search failed; the server log has details"
    return failure


async def _open_section(source: str, deps: Deps) -> MultiSearchSection:
    """Find and update the index for one codebase. Never raises, so others go on."""
    section = MultiSearchSection(path=source, source=source)
    try:
        scope = await resolve_scope(source, deps)
        section.path, section.prefix = scope.root, scope.prefix
        section.index = await ensure_index(scope.root, deps)
    except Exception as e:
        section.error = _section_error(source, e)
    return section


async def _search_grouped(
    query: str, paths: list[str], mode: Mode, limit: int, language: str | None, deps: Deps
) -> MultiSearchOpResult:
    """Search each codebase on its own, independently of how the others fare."""

    async def search_one(source: str) -> MultiSearchSection:
        section = await _open_section(source, deps)
        if section.error is not None:
            return section
        try:
            search = await deps.search_service()
            response = await search.search(
                SearchQuery(
                    query=query,
                    path=section.path,
                    mode=mode,
                    limit=limit,
                    language=language,
                    path_prefix=section.prefix,
                ),
                skip_cache=section.index.changed,
            )
        except Exception as e:
            section.error = _section_error(source, e)
        else:
            section.index = section.index.as_read(response.updating)
            section.results = response.results
            section.truncated = response.truncated
            section.warning = response.warning
        return section

    sections = list(await asyncio.gather(*(search_one(path) for path in paths)))
    return MultiSearchOpResult(
        global_ranking=False,
        sections=sections,
        truncated=any(s.truncated for s in sections),
        # The query is the same, so they all have the same reason for one.
        warning=next((s.warning for s in sections if s.warning), ""),
    )


@dataclass
class _SourcedResult:
    """A search result paired with the codebase it came from (for global ranking)."""

    section: MultiSearchSection
    result: SearchResult


def _global_key(sourced: _SourcedResult) -> tuple[object, ...]:
    """Identity for de-duplicating a result across codebases.

    A nested repository indexed both on its own and as part of its parent yields the same
    file under two collections; keying on the absolute file location and span collapses
    those into a single fused entry.
    """
    result = sourced.result
    file = str(Path(sourced.section.path) / result.path)
    # File rollup retains the winning chunk's span, which can differ across indexes.
    return (file, "file") if result.point_type == "file" else (file, *result.span)


async def _search_globally(
    query: str, paths: list[str], mode: Mode, limit: int, language: str | None, deps: Deps
) -> MultiSearchOpResult:
    """Fuse results from every codebase into a single global ranking.

    Indexing and searching run in two phases on purpose: every codebase is indexed
    first, then all searches run against the now-settled GlobalVocabulary. The
    vocabulary supplies the IDF weights shared across collections, so scoring every
    codebase against the same snapshot keeps the cross-codebase ordering consistent
    rather than letting a fast codebase rank against a vocabulary another codebase is
    still updating.
    """
    # Phase 1: index everything (concurrent; the vocabulary's cross-process lock
    # serializes the actual writes).
    sections = list(await asyncio.gather(*(_open_section(path, deps) for path in paths)))
    searchable = [section for section in sections if section.error is None]
    result = MultiSearchOpResult(global_ranking=True, sections=sections)
    if not searchable:
        return result

    # Phase 2: search the successfully indexed codebases against the settled vocabulary.
    storage = await deps.storage()
    embedder = await deps.embedder()
    global_vocab = await deps.global_vocab()
    indexing = await deps.indexing_service()
    dense = await search_query.prepare_dense_query(query, embedder)
    result.warning = dense.warning

    async def search_one(section: MultiSearchSection, sparse: SparseVector | None) -> None:
        try:
            section.results = await search_query.search_codebase(
                query=query,
                codebase_path=section.path,
                storage=storage,
                embedder=embedder,
                global_vocab=global_vocab,
                mode=mode,
                language=language,
                limit=limit + 1,  # to know whether there are more
                path_prefix=section.prefix,
                dense_preparation=dense,
                sparse_preparation=sparse,
            )
        except Exception as e:
            section.error = _section_error(section.source, e)

    async with indexing.consistent_read(
        [storage.collection_name(section.path) for section in searchable],
        prepare=lambda: search_query.prepare_sparse_query(query, global_vocab),
    ) as snapshot:
        await asyncio.gather(*(search_one(section, snapshot.prepared) for section in searchable))
    for section in searchable:
        updating = storage.collection_name(section.path) in snapshot.updating
        section.index = section.index.as_read(updating)

    fused = reciprocal_rank_fusion(
        [[_SourcedResult(s, r) for r in s.results] for s in sections if s.results],
        key=_global_key,
        limit=limit + 1,
    )
    result.truncated = len(fused) > limit
    result.hits = [
        GlobalSearchHit(
            rank, f.item.section.source, f.item.section.path, round(f.score, 6), f.item.result
        )
        for rank, f in enumerate(fused[:limit], 1)
    ]
    return result


async def run_search_changed(
    query: str,
    path: str | None = None,
    *,
    since: str,
    mode: Mode = "both",
    limit: int = 10,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_paths: list[str] | None = None,
    deps: Deps = DEFAULT_DEPS,
) -> ChangedSearchOpResult:
    """Search only files changed since a git revision or time.

    The changed files that the path filters admit are pushed into retrieval as a
    payload filter, so ranking happens within them and a match cannot be lost below
    a candidate pool. If there are more than :data:`MAX_PUSHDOWN_PATHS`, a bounded
    candidate pool is post-filtered instead.
    """
    _check_query(query)
    if not since.strip():
        raise OpError("since cannot be empty", "invalid_input")
    limit = validate_limit(limit, default=10)
    language = resolve_language(language)
    scope = await resolve_scope(path, deps)
    prefix = prefix_in(scope, path_prefix)

    changed = await asyncio.to_thread(changed_files, scope.root, since)
    parsed = parse_query(query)
    parsed.exclude_paths.extend(exclude_paths or ())
    in_scope = search_query.path_filter(parsed, prefix)
    searched = {file for file in changed if in_scope(file)} if in_scope else changed
    result = ChangedSearchOpResult(
        path=scope.root,
        prefix=scope.prefix,
        since=since,
        changed_files=changed,
        searched_files=len(searched),
    )
    if not searched:
        return result

    result.index = await ensure_index(scope.root, deps)
    storage = await deps.storage()
    embedder = await deps.embedder()
    global_vocab = await deps.global_vocab()
    indexing = await deps.indexing_service()

    # A modest pool suffices under pushdown because nothing outside the changed
    # set can consume it, but only when nothing else is post-filtered: fn:, class:
    # and scope: still discard candidates after retrieval, so they keep the large pool.
    result.post_filtered = bool(parsed.function_name or parsed.class_name or parsed.scope)
    result.pushdown = len(searched) <= MAX_PUSHDOWN_PATHS
    wide = result.post_filtered or not result.pushdown
    dense = await search_query.prepare_dense_query(query, embedder)
    result.warning = dense.warning
    async with indexing.consistent_read(
        [storage.collection_name(scope.root)],
        prepare=lambda: search_query.prepare_sparse_query(query, global_vocab),
    ) as snapshot:
        candidates = await search_query.search_codebase(
            query=query,
            codebase_path=scope.root,
            storage=storage,
            embedder=embedder,
            global_vocab=global_vocab,
            mode=mode,
            language=language,
            limit=max(min(limit * 20, 200), limit + 1) if wide else limit * 2,
            path_prefix=prefix,
            exclude_paths=exclude_paths,
            restrict_paths=sorted(searched) if result.pushdown else None,
            dense_preparation=dense,
            sparse_preparation=snapshot.prepared,
        )
    result.index = result.index.as_read(bool(snapshot.updating))

    # Under pushdown this intersection is a safety net; in the large-change-set
    # fallback it is the actual filter.
    hits = [r for r in candidates if r.path in searched]
    result.candidates = len(candidates)
    result.results, result.truncated = hits[:limit], len(hits) > limit
    return result


def changed_no_match_message(result: ChangedSearchOpResult, reindex_hint: str) -> str:
    """Explain why :func:`run_search_changed` found nothing.

    The definitive "no matches" wording is used only when retrieval was
    constrained to the changed files and nothing was post-filtered afterwards.
    """
    n, since = result.searched_files, result.since
    if not result.changed_files:
        return f"No files changed since {since!r}."
    if not n:
        return (
            f"None of the {len(result.changed_files)} files changed since {since!r} "
            "match the path filters."
        )
    if result.pushdown and not result.post_filtered:
        return (
            f"No matches in the {n} files changed since {since!r}. Try a broader query, a "
            f"different time range, or {reindex_hint} if the index may be stale."
        )
    if result.pushdown:
        why = "The query's fn:, class: and scope: filters apply"
    else:
        why = f"With more than {MAX_PUSHDOWN_PATHS} changed files, the filter for them applies"
    return (
        f"No matches among the top {result.candidates} search results within the {n} files "
        f"changed since {since!r}. {why} to a limited number of results, so a weaker match may "
        "be missing. Try a narrower query, a different time range, or "
        f"{reindex_hint} if the index may be stale."
    )
