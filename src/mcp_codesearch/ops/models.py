"""Errors and typed results returned by codesearch operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mcp_codesearch.services.indexing_service import IndexingStats
    from mcp_codesearch.services.search_service import SearchResponse
    from mcp_codesearch.storage.qdrant import SearchResult

ErrorCode = Literal["validation", "not_found", "unavailable", "git", "index", "internal"]


class OpError(Exception):
    """An operation failure carrying a user-facing message.

    ``message`` is frontend-neutral. ``mcp_message``, when set, is the exact text
    the MCP tools have always returned for this failure.
    """

    def __init__(
        self,
        message: str,
        code: ErrorCode = "internal",
        *,
        mcp_message: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code: ErrorCode = code
        self.mcp_message = mcp_message

    @property
    def exit_code(self) -> int:
        """Process exit status: 2 for invalid input, 1 for runtime failures."""
        return 2 if self.code == "validation" else 1

    def for_mcp(self) -> str:
        return self.message if self.mcp_message is None else self.mcp_message


@dataclass(frozen=True)
class IndexInfo:
    """What the automatic incremental index did before an operation ran."""

    files_indexed: int = 0
    chunks_indexed: int = 0
    stats: IndexingStats | None = None

    @property
    def changed(self) -> bool:
        """Whether any file was added, modified, or deleted."""
        deleted = getattr(self.stats, "files_deleted", 0) if self.stats else 0
        return self.files_indexed > 0 or deleted > 0

    @property
    def note(self) -> str:
        """One-line summary of the indexing activity, or ``""`` when nothing changed."""
        stats = self.stats
        if stats is None or not self.changed:
            return ""
        langs = ", ".join(f"{lang}: {n}" for lang, n in sorted(stats.languages.items()))
        if stats.was_incremental:
            head = (
                f"updated index: +{stats.files_added} added, ~{stats.files_modified} modified, "
                f"-{stats.files_deleted} deleted, {stats.chunks_indexed} chunks"
            )
        else:
            head = f"indexed {self.files_indexed} files, {self.chunks_indexed} chunks"
        return f"{head} ({langs or 'no languages'}) in {stats.indexing_time_ms}ms"


@dataclass
class SearchOpResult:
    path: str
    index: IndexInfo
    response: SearchResponse

    @property
    def results(self) -> list[SearchResult]:
        return self.response.raw_results

    @property
    def inferred_language(self) -> str | None:
        return self.response.inferred_language


@dataclass
class MultiSearchSection:
    """One codebase's outcome in a grouped multi-codebase search."""

    path: str  # as supplied by the caller
    abs_path: str
    index: IndexInfo = field(default_factory=IndexInfo)
    results: list[SearchResult] = field(default_factory=list)
    formatted: str = ""
    error: OpError | None = None


@dataclass
class GlobalSearchHit:
    """A result in a cross-codebase ranking, tagged with its source codebase."""

    rank: int
    source: str  # codebase path as supplied by the caller
    abs_source: str
    rrf_score: float
    result: SearchResult


@dataclass
class MultiSearchOpResult:
    global_ranking: bool
    sections: list[MultiSearchSection] = field(default_factory=list)
    hits: list[GlobalSearchHit] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (path, reason)
    indexes: dict[str, IndexInfo] = field(default_factory=dict)  # global ranking, by path


@dataclass
class ChangedSearchOpResult:
    path: str
    since: str
    changed_files: set[str]
    index: IndexInfo = field(default_factory=IndexInfo)
    results: list[SearchResult] = field(default_factory=list)
    candidates: int = 0  # retrieved before intersecting with the changed files
    pushdown: bool = True
    post_filtered: bool = False


@dataclass
class SimilarOpResult:
    path: str
    index: IndexInfo
    results: list[SearchResult]
    fallback_warning: str = ""


@dataclass
class ReferencesOpResult:
    path: str
    symbol: str
    index: IndexInfo
    results: list[SearchResult]


@dataclass
class IndexOpResult:
    path: str
    force: bool
    files_indexed: int
    chunks_indexed: int
    stats: IndexingStats | None


@dataclass
class PreviewOpResult:
    path: str
    total_files: int
    total_bytes: int
    files_by_language: dict[str, list[str]]

    @property
    def all_files(self) -> list[str]:
        return sorted(f for files in self.files_by_language.values() for f in files)


@dataclass
class CollectionEntry:
    name: str
    path: str | None
    state: Literal["valid", "missing", "orphan", "retained"]


@dataclass
class CollectionsListResult:
    collections: list[CollectionEntry] = field(default_factory=list)
    retained: list[CollectionEntry] = field(default_factory=list)


@dataclass
class DeleteCollectionResult:
    target: str  # collection ID or resolved codebase path
    by_id: bool
    deleted: bool


@dataclass
class CleanupOrphansResult:
    total: int
    dry_run: bool = False
    valid: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)  # confirmed gone at classification
    deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)  # "name: reason"
