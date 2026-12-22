"""Search operations: single codebase, multiple codebases, and changed files."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from vector_core import EmbeddingServiceError, validate_limit
from vector_core.search import reciprocal_rank_fusion

from mcp_codesearch.helpers import to_abs_path, validate_git_since
from mcp_codesearch.ops._common import DEFAULT_DEPS, Deps, validate_dir
from mcp_codesearch.ops.indexing import ensure_index
from mcp_codesearch.ops.models import (
    ChangedSearchOpResult,
    GlobalSearchHit,
    IndexInfo,
    MultiSearchOpResult,
    MultiSearchSection,
    OpError,
    SearchOpResult,
)
from mcp_codesearch.search.preprocess import parse_query
from mcp_codesearch.search.query import (
    DenseQueryPreparation,
    prepare_dense_query,
    prepare_sparse_query,
)
from mcp_codesearch.services import SearchQuery

if TYPE_CHECKING:
    from vector_core import EmbeddingClient, GlobalVocabulary, SparseVector

    from mcp_codesearch.services.search_service import SearchService
    from mcp_codesearch.storage.qdrant import QdrantStorage, SearchResult

logger = logging.getLogger(__name__)

Mode = Literal["file", "chunk", "both"]
OutputFormat = Literal["text", "json", "markdown"]

# Beyond this many changed files, search_changed post-filters a bounded
# candidate pool instead of pushing the path set into retrieval.
MAX_PUSHDOWN_PATHS = 500

_EMPTY_QUERY_HELP = """Error: Query cannot be empty.

Examples of valid queries:
  \u2022 Natural language: "websocket connection handling"
  \u2022 Function search: "function:handleRequest" or "fn:parse"
  \u2022 Class search: "class:UserService" or "cls:Config"
  \u2022 Struct search: "struct:Message" (Rust, C, Go)
  \u2022 Path filtering: "error handling path:src/" or "api -path:test"
  \u2022 Combined: "fn:validate path:src/auth -path:test"

Tip: Use natural language to describe what you're looking for semantically,
or use the special syntax above for targeted searches."""


def _check_query(query: str, mcp_message: str = "Error: Query cannot be empty.") -> None:
    """Reject an empty query.

    Surrounding quotes are stripped too, so a quote-only query is rejected here
    rather than routed to an empty exact-phrase search.
    """
    if not query or not query.strip().strip('"').strip():
        raise OpError("query cannot be empty", "validation", mcp_message=mcp_message)


async def run_code_search(
    query: str,
    path: str = ".",
    *,
    mode: Mode = "both",
    limit: int = 10,
    language: str | None = None,
    path_prefix: str | None = None,
    exclude_paths: list[str] | None = None,
    output_format: OutputFormat = "text",
    use_cache: bool = True,
    deps: Deps = DEFAULT_DEPS,
) -> SearchOpResult:
    """Semantic search over one codebase, indexing it incrementally first.

    ``result.results`` holds the ranked hits whenever the search ran; a cache hit
    (possible only with ``use_cache``) carries just the formatted output.
    """
    _check_query(query, _EMPTY_QUERY_HELP)
    limit = validate_limit(limit, default=10)
    abs_path = validate_dir(path)
    index = await ensure_index(abs_path, deps)

    search = await deps.search_service()
    if index.changed:
        search.invalidate_cache(abs_path)
    try:
        response = await search.search(
            SearchQuery(
                query=query,
                path=abs_path,
                mode=mode,
                limit=limit,
                language=language,
                path_prefix=path_prefix,
                exclude_paths=exclude_paths,
                output_format=output_format,
            ),
            skip_cache=index.changed or not use_cache,
        )
    except EmbeddingServiceError as e:
        raise OpError(
            f"embedding service unavailable during search: {e}",
            "unavailable",
            mcp_message=f"""Error: Embedding service unavailable during search.

{e}

The codebase is indexed but semantic search requires the embedding service.
Consider using Grep/Glob for exact text searches until the service is restored.""",
        ) from e
    return SearchOpResult(abs_path, index, response)


async def run_search_multiple(
    query: str,
    paths: list[str],
    *,
    mode: Mode = "both",
    limit: int = 10,
    language: str | None = None,
    output_format: OutputFormat = "text",
    global_ranking: bool = False,
    use_cache: bool = True,
    deps: Deps = DEFAULT_DEPS,
) -> MultiSearchOpResult:
    """Search several codebases concurrently.

    Grouped (default): one :class:`MultiSearchSection` per codebase, in input
    order. ``global_ranking``: one list fused across codebases with Reciprocal
    Rank Fusion, which ranks by position and so tolerates raw scores from
    different collections not being comparable.
    """
    _check_query(query)
    limit = validate_limit(limit, default=10)
    if not paths:
        raise OpError(
            "paths list cannot be empty",
            "validation",
            mcp_message="Error: paths list cannot be empty.",
        )
    invalid = []
    for path in paths:
        try:
            resolved = Path(path).resolve()
        except (OSError, ValueError):
            invalid.append(f"{path} (invalid path)")
            continue
        if not resolved.exists():
            invalid.append(f"{path} (does not exist)")
        elif not resolved.is_dir():
            invalid.append(f"{path} (not a directory)")
    if invalid:
        raise OpError(
            "invalid paths: " + ", ".join(invalid),
            "validation",
            mcp_message="Error: Invalid paths:\n  \u2022 " + "\n  \u2022 ".join(invalid),
        )

    if global_ranking:
        return await _search_multiple_global(query, paths, mode, limit, language, deps)
    search = await deps.search_service()
    sections = await asyncio.gather(
        *(
            _grouped_section(
                path, query, mode, limit, language, output_format, search, deps, use_cache
            )
            for path in paths
        )
    )
    return MultiSearchOpResult(global_ranking=False, sections=list(sections))


async def _grouped_section(
    path: str,
    query: str,
    mode: Mode,
    limit: int,
    language: str | None,
    output_format: OutputFormat,
    search: SearchService,
    deps: Deps,
    use_cache: bool,
) -> MultiSearchSection:
    """Index and search one codebase.

    Never raises: a failure becomes the section's ``error`` so that one failing
    codebase cannot abort the others running under ``asyncio.gather``.
    """
    abs_path = path
    try:
        abs_path = to_abs_path(path)
        try:
            index = await ensure_index(abs_path, deps)
        except OpError as e:
            return MultiSearchSection(path, abs_path, error=e)
        response = await search.search(
            SearchQuery(
                query=query,
                path=abs_path,
                mode=mode,
                limit=limit,
                language=language,
                output_format=output_format,
            ),
            skip_cache=index.changed or not use_cache,
        )
        return MultiSearchSection(
            path,
            abs_path,
            index=index,
            results=response.raw_results,
            formatted=response.formatted_output,
        )
    except Exception as e:
        # Log full details, but keep them out of the MCP reply (it could carry
        # sensitive paths); a local CLI user gets the exception text.
        logger.error(f"Search failed for {path}: {type(e).__name__}: {e}")
        return MultiSearchSection(
            path,
            abs_path,
            error=OpError(
                f"search failed: {type(e).__name__}: {e}",
                "internal",
                mcp_message="Error: Search failed. Check server logs for details.",
            ),
        )


@dataclass
class _SourcedResult:
    """A search result paired with the codebase it came from (for global ranking)."""

    source: str  # Codebase path exactly as supplied by the caller (for display)
    abs_source: str  # Resolved codebase root, used to derive a stable file identity
    result: SearchResult


def _global_key(sourced: _SourcedResult) -> tuple[str, str, int, int]:
    """Identity for de-duplicating a result across codebases.

    A nested repository indexed both on its own and as part of its parent yields the same
    file under two collections; keying on the absolute file location and span collapses
    those into a single fused entry.
    """
    r = sourced.result
    abs_file = str(Path(sourced.abs_source) / r.path)
    return (abs_file, r.point_type, r.start_line or -1, r.end_line or -1)


def _first_line(text: str) -> str:
    """First non-empty line of a (possibly multi-line) message, for compact summaries."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return text.strip()


async def _index_one(path: str, deps: Deps) -> tuple[str, str, str, IndexInfo]:
    """Auto-index one codebase: ``(path, abs_path, error_reason, index)``.

    ``error_reason`` is empty on success. Never raises (see :func:`_grouped_section`).
    """
    abs_path = path
    try:
        abs_path = to_abs_path(path)
        return path, abs_path, "", await ensure_index(abs_path, deps)
    except OpError as e:
        return path, abs_path, _first_line(e.message), IndexInfo()
    except Exception as e:
        logger.error(f"Global index failed for {path}: {type(e).__name__}: {e}")
        return path, abs_path, "indexing failed (see server logs)", IndexInfo()


async def _search_one(
    path: str,
    abs_path: str,
    query: str,
    mode: Mode,
    limit: int,
    language: str | None,
    storage: QdrantStorage,
    embedder: EmbeddingClient,
    global_vocab: GlobalVocabulary,
    dense_preparation: DenseQueryPreparation,
    sparse_preparation: SparseVector | None,
    deps: Deps,
) -> tuple[list[SearchResult], str]:
    """Search one already-indexed codebase for raw ranked results.

    Returns ``(results, error_reason)``. Failures are logged in full and reduced to
    a generic reason so internal detail never reaches the caller.
    """
    try:
        results = await deps.search(
            query=query,
            codebase_path=abs_path,
            storage=storage,
            embedder=embedder,
            global_vocab=global_vocab,
            mode=mode,
            language=language,
            limit=limit,
            dense_preparation=dense_preparation,
            sparse_preparation=sparse_preparation,
        )
        return results, ""
    except EmbeddingServiceError as e:
        logger.error(f"Global search failed for {path}: embedding service: {e}")
        return [], "embedding service unavailable"
    except Exception as e:
        logger.error(f"Global search failed for {path}: {type(e).__name__}: {e}")
        return [], "search failed (see server logs)"


async def _search_multiple_global(
    query: str,
    paths: list[str],
    mode: Mode,
    limit: int,
    language: str | None,
    deps: Deps,
) -> MultiSearchOpResult:
    """Fuse results from every codebase into a single global ranking.

    Indexing and searching run in two phases on purpose: every codebase is indexed
    first, then all searches run against the now-settled GlobalVocabulary. The
    vocabulary supplies the IDF weights shared across collections, so scoring every
    codebase against the same snapshot keeps the cross-codebase ordering consistent
    rather than letting a fast codebase rank against a vocabulary another codebase is
    still updating.
    """
    storage = await deps.storage()
    embedder = await deps.embedder()
    global_vocab = await deps.global_vocab()
    indexing = await deps.indexing_service()

    # Phase 1: index everything (concurrent; the vocabulary's cross-process lock
    # serializes the actual writes).
    indexed = await asyncio.gather(*(_index_one(path, deps) for path in paths))

    # Phase 2: search the successfully indexed codebases against the settled
    # vocabulary, keyed by their position in ``paths`` so outcomes reassemble in
    # input order regardless of which phase failed.
    searchable = [(i, p, ap) for i, (p, ap, reason, _) in enumerate(indexed) if not reason]
    indexes = {p: index for p, _, reason, index in indexed if not reason}
    try:
        dense_preparation = (
            await prepare_dense_query(query, embedder) if searchable else DenseQueryPreparation()
        )
    except EmbeddingServiceError as exc:
        logger.error("Global search embedding failed: %s", exc)
        return MultiSearchOpResult(
            global_ranking=True,
            skipped=[(p, reason or "embedding service unavailable") for p, _, reason, _ in indexed],
            indexes=indexes,
        )

    collections = [storage.collection_name(abs_path) for _i, _path, abs_path in searchable]
    async with indexing.consistent_read(
        collections,
        prepare=lambda: prepare_sparse_query(query, global_vocab),
    ) as snapshot:
        searched = await asyncio.gather(
            *(
                _search_one(
                    p,
                    ap,
                    query,
                    mode,
                    limit,
                    language,
                    storage,
                    embedder,
                    global_vocab,
                    dense_preparation,
                    snapshot.prepared,
                    deps,
                )
                for _i, p, ap in searchable
            )
        )
    by_index = {searchable[k][0]: searched[k] for k in range(len(searched))}

    skipped: list[tuple[str, str]] = []
    sourced_lists: list[list[_SourcedResult]] = []
    for i, (path, abs_path, reason, _index) in enumerate(indexed):
        if reason:
            skipped.append((path, reason))
            continue
        results, search_error = by_index[i]
        if search_error:
            skipped.append((path, search_error))
        elif results:
            sourced_lists.append(
                [_SourcedResult(source=path, abs_source=abs_path, result=r) for r in results]
            )

    fused = reciprocal_rank_fusion(sourced_lists, key=_global_key, limit=limit)
    hits = [
        GlobalSearchHit(rank, f.item.source, f.item.abs_source, f.score, f.item.result)
        for rank, f in enumerate(fused, 1)
    ]
    return MultiSearchOpResult(global_ranking=True, hits=hits, skipped=skipped, indexes=indexes)


def _changed_files_since(  # noqa: PLR0911
    path: str, abs_path: str, since: str
) -> tuple[set[str], str]:
    """Resolve the set of files changed since a git revision or time.

    Returns ``(changed_files, error)``: a non-empty ``error`` means the
    caller should abort and surface it verbatim. Paths are returned
    relative to ``abs_path`` (the indexed codebase root) so they match
    search result paths.
    """
    # Find git repository root (supports subdirectories of a repo)
    try:
        git_root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            check=False,
            cwd=abs_path,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if git_root_result.returncode != 0:
            return set(), f"Error: {path} is not within a git repository"
        git_root = git_root_result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return set(), f"Error: {path} is not within a git repository (git not found or timed out)"

    # Validate since parameter (returns transformed value for .ago patterns)
    is_valid, validated_result = validate_git_since(since)
    if not is_valid:
        return set(), validated_result

    git_error = (
        f"Error: Git command failed. Invalid revision or time: '{since}'\n\n"
        "Examples:\n  - HEAD~10 (last 10 commits)\n"
        "  - main (since diverging from main)\n  - 3.days.ago (relative time)"
    )

    try:
        if validated_result:
            # A relative time (e.g. "3 days ago"): files touched by commits
            # since then.
            git_result = subprocess.run(
                ["git", "log", "--since", validated_result, "--name-only", "--pretty=format:"],
                check=False,
                cwd=git_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if git_result.returncode != 0:
                return set(), git_error
        else:
            # A revision (branch/tag/commit/HEAD~N): the files changed since
            # HEAD diverged from it, INCLUDING uncommitted work. Diff the
            # working tree against the MERGE-BASE rather than the revision tip:
            # a bare `git diff <rev>` compares against the tip, so a branch that
            # advanced after divergence would pollute the set with files the
            # user never touched (the error text promises "since diverging
            # from main"). For an ancestor revision (e.g. HEAD~10) the
            # merge-base is the revision itself, so the result is unchanged.
            base_result = subprocess.run(
                ["git", "merge-base", since, "HEAD"],
                check=False,
                cwd=git_root,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if base_result.returncode != 0:
                return set(), git_error
            merge_base = base_result.stdout.strip()
            git_result = subprocess.run(
                ["git", "diff", "--name-only", merge_base],
                check=False,
                cwd=git_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if git_result.returncode != 0:
                return set(), git_error

        # Git returns paths relative to the repo root; make them relative to
        # the indexed codebase path so they match search result paths.
        rel_prefix = os.path.relpath(abs_path, git_root)
        raw_files = {f.strip() for f in git_result.stdout.strip().split("\n") if f.strip()}
        if rel_prefix == ".":
            return raw_files, ""
        prefix = rel_prefix + "/"
        return {f[len(prefix) :] for f in raw_files if f.startswith(prefix)}, ""

    except subprocess.TimeoutExpired:
        return set(), "Error: Git command timed out."
    except FileNotFoundError:
        return set(), "Error: git command not found. Ensure git is installed and in PATH."


async def run_search_changed(
    query: str,
    path: str = ".",
    *,
    since: str = "HEAD~10",
    limit: int = 10,
    deps: Deps = DEFAULT_DEPS,
) -> ChangedSearchOpResult:
    """Search only files changed since a git revision or relative time.

    The changed-file set is pushed into retrieval as a payload filter, so ranking
    happens within those files and a match cannot be lost below a candidate pool.
    Above :data:`MAX_PUSHDOWN_PATHS` changed files, a bounded candidate pool is
    post-filtered instead. An empty ``changed_files`` means nothing changed.
    """
    _check_query(query)
    limit = validate_limit(limit, default=10)
    abs_path = validate_dir(path)

    changed_since = deps.changed_files_since or _changed_files_since
    changed_files, git_error = changed_since(path, abs_path, since)
    if git_error:
        raise OpError(
            git_error.removeprefix("Error: "),
            "git" if validate_git_since(since)[0] else "validation",
            mcp_message=git_error,
        )
    if not changed_files:
        return ChangedSearchOpResult(abs_path, since, changed_files)

    index = await ensure_index(abs_path, deps)
    storage = await deps.storage()
    embedder = await deps.embedder()
    global_vocab = await deps.global_vocab()

    # A modest pool suffices under pushdown because nothing outside the changed
    # set can consume it, but only when nothing else is post-filtered: a query
    # with its own structured constraints (path:/-path:/file:/fn:/class:/scope:)
    # still discards candidates after retrieval, so it keeps the large pool.
    parsed = parse_query(query)
    post_filtered = bool(
        parsed.path_prefix
        or parsed.exclude_paths
        or parsed.file_pattern
        or parsed.function_name
        or parsed.class_name
        or parsed.scope
    )
    pushdown = len(changed_files) <= MAX_PUSHDOWN_PATHS
    if pushdown:
        candidate_pool = min(limit * 20, 200) if post_filtered else limit * 2
        restrict_paths: list[str] | None = sorted(changed_files)
    else:
        candidate_pool = min(limit * 20, 200)
        restrict_paths = None
    try:
        indexing = await deps.indexing_service()
        dense_preparation = await prepare_dense_query(query, embedder)
        async with indexing.consistent_read(
            [storage.collection_name(abs_path)],
            prepare=lambda: prepare_sparse_query(query, global_vocab),
        ) as snapshot:
            candidates = await deps.search(
                query=query,
                codebase_path=abs_path,
                storage=storage,
                embedder=embedder,
                global_vocab=global_vocab,
                mode="both",
                limit=candidate_pool,
                restrict_paths=restrict_paths,
                dense_preparation=dense_preparation,
                sparse_preparation=snapshot.prepared,
            )
    except EmbeddingServiceError as e:
        raise OpError(
            f"embedding service unavailable during search: {e}",
            "unavailable",
            mcp_message=(
                f"Error during search: {e}\n\n"
                "Ensure the embedding service is running and accessible."
            ),
        ) from e

    # Under pushdown this intersection is a safety net; in the large-change-set
    # fallback it is the actual filter.
    results = [r for r in candidates if r.path in changed_files][:limit]
    return ChangedSearchOpResult(
        abs_path,
        since,
        changed_files,
        index=index,
        results=results,
        candidates=len(candidates),
        pushdown=pushdown,
        post_filtered=post_filtered,
    )


def changed_no_match_message(result: ChangedSearchOpResult, reindex_hint: str) -> str:
    """Explain an empty :func:`run_search_changed` result that did have changed files.

    The definitive "no matches" wording is used only when retrieval was
    constrained to the changed files and nothing was post-filtered afterwards.
    """
    n, since = len(result.changed_files), result.since
    if result.pushdown and not result.post_filtered:
        return (
            f"No matches for this query in the {n} files changed since '{since}'.\n\n"
            f"Try a broader query, a different time range, or {reindex_hint} "
            "if the index may be stale."
        )
    head = (
        f"No matches for this query among the top {result.candidates} search results "
        f"within the {n} files changed since '{since}'.\n\n"
    )
    if result.pushdown:
        why = (
            "The query's structured filters (path:/-path:/file:/fn:/class:/scope:) are "
            "applied to a bounded candidate pool"
        )
    else:
        why = (
            f"With more than {MAX_PUSHDOWN_PATHS} changed files the search post-filters "
            "a bounded candidate pool"
        )
    return (
        f"{head}{why}, so a weaker match in a changed file may rank below it. Try a "
        f"narrower query, a different time range, or {reindex_hint} if the index may "
        "be stale."
    )
