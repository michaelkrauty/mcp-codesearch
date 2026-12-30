"""Errors and typed results returned by codesearch operations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mcp_codesearch.services.indexing_service import IndexingStats
    from mcp_codesearch.storage.qdrant import SearchResult

# Named as in vector_core.errors.ErrorCode, as far as that has them.
ErrorCode = Literal[
    "invalid_input",
    "not_found",
    "conflict",
    "index_error",
    "git_error",
    "embedding_service_error",
    "qdrant_error",
    "internal_error",
]


class OpError(Exception):
    """An operation failure carrying a user-facing message.

    ``mcp_message``, when set, replaces ``message`` for MCP clients, whose way to
    follow the advice in it differs from a command.
    """

    def __init__(
        self,
        message: str,
        code: ErrorCode = "internal_error",
        *,
        mcp_message: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code: ErrorCode = code
        self.mcp_message = message if mcp_message is None else mcp_message

    @property
    def exit_code(self) -> int:
        """Process exit status: 2 for invalid input, 1 for runtime failures."""
        return 2 if self.code == "invalid_input" else 1


@dataclass(frozen=True)
class IndexInfo:
    """What the automatic incremental index did before an operation ran."""

    files_indexed: int = 0
    chunks_indexed: int = 0
    stats: IndexingStats | None = None
    updating: bool = False  # another process had not finished updating the index

    @property
    def changed(self) -> bool:
        """Whether any file was added, modified, or deleted."""
        deleted = getattr(self.stats, "files_deleted", 0) if self.stats else 0
        return self.files_indexed > 0 or deleted > 0

    def as_read(self, updating: bool) -> IndexInfo:
        """Add whether another process was updating the index when it was read."""
        return replace(self, updating=self.updating or updating)

    @property
    def note(self) -> str:
        """One-line summary of the indexing activity, or ``""`` when nothing changed."""
        if self.updating:
            return (
                "another process is updating the index, so the results can be incomplete "
                "or out of date"
            )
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


@dataclass(frozen=True)
class Scope:
    """Where to search for a path: a codebase, and the part of it that is meant."""

    root: str
    prefix: str = ""  # directory of the codebase, or "" for all of it


@dataclass(kw_only=True)
class SearchOpResult:
    """Hits in one codebase."""

    path: str  # root of the codebase, which the paths of the hits are relative to
    prefix: str = ""  # directory of it that was asked for, if not all of it
    index: IndexInfo = field(default_factory=IndexInfo)
    results: list[SearchResult] = field(default_factory=list)
    truncated: bool = False  # more was found than the limit admits
    warning: str = ""  # why these are keyword matches only
    inferred_language: str | None = None  # language the query suggests, if unfiltered


@dataclass(kw_only=True)
class ChangedSearchOpResult(SearchOpResult):
    since: str
    changed_files: set[str]
    searched_files: int = 0  # changed files that the path filters admit
    candidates: int = 0  # retrieved before intersecting with the changed files
    pushdown: bool = True
    post_filtered: bool = False


@dataclass(kw_only=True)
class ReferencesOpResult(SearchOpResult):
    symbol: str


@dataclass(kw_only=True)
class MultiSearchSection(SearchOpResult):
    """One codebase's outcome in a search over several."""

    source: str  # codebase path as supplied by the caller
    error: OpError | None = None


@dataclass(frozen=True)
class GlobalSearchHit:
    """A result in a cross-codebase ranking, tagged with its source codebase."""

    rank: int
    source: str  # codebase path as supplied by the caller
    root: str
    rrf_score: float
    result: SearchResult


@dataclass
class MultiSearchOpResult:
    """Hits in several codebases: in the sections, or with ``global_ranking`` in ``hits``."""

    global_ranking: bool
    sections: list[MultiSearchSection]
    hits: list[GlobalSearchHit] = field(default_factory=list)
    truncated: bool = False
    warning: str = ""

    @property
    def failed(self) -> list[tuple[str, OpError]]:
        """The codebases that could not be searched, and why."""
        return [(s.source, s.error) for s in self.sections if s.error is not None]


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
class DeleteCollectionResult:
    target: str  # collection ID or resolved codebase path
    collection: str
    by_id: bool
    deleted: bool  # False for a dry run, which found it


@dataclass
class CleanupOrphansResult:
    total: int
    dry_run: bool = False
    valid: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)  # confirmed gone at classification
    deleted: list[str] = field(default_factory=list)
