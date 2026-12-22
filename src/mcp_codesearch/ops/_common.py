"""Shared plumbing for operations: injectable service providers and path checks."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vector_core import validate_directory_path
from vector_core.errors import format_error

from mcp_codesearch import singletons
from mcp_codesearch.ops.models import OpError
from mcp_codesearch.search import query as search_query

if TYPE_CHECKING:
    from vector_core import EmbeddingClient, GlobalVocabulary

    from mcp_codesearch.services import IndexingService, SearchService
    from mcp_codesearch.services.indexing_service import IndexingStats
    from mcp_codesearch.storage.qdrant import QdrantStorage, SearchResult

AutoIndexer = Callable[[str], Awaitable[tuple[int, int, "IndexingStats | None", str | None]]]
ChangedFiles = Callable[[str, str, str], tuple[set[str], str]]
CleanupClassifier = Callable[["QdrantStorage", str], Awaitable[str]]


@dataclass(frozen=True)
class Deps:
    """Async providers for the backend services an operation needs.

    Every provider left as ``None`` resolves to the process-wide singleton (or the
    library function) at call time. The MCP tool modules pass their own
    module-level names, so code that patches those names keeps working.

    ``auto_index`` follows the legacy ``helpers.auto_index`` contract and returns
    an MCP-worded error string; when omitted, operations index through
    :func:`mcp_codesearch.ops.indexing.ensure_index`, which raises
    :class:`OpError` with frontend-neutral wording instead.
    """

    get_storage: Callable[[], Awaitable[QdrantStorage]] | None = None
    get_embedder: Callable[[], Awaitable[EmbeddingClient]] | None = None
    get_global_vocab: Callable[[], Awaitable[GlobalVocabulary]] | None = None
    get_indexing_service: Callable[[], Awaitable[IndexingService]] | None = None
    get_search_service: Callable[[], Awaitable[SearchService]] | None = None
    auto_index: AutoIndexer | None = None
    search_codebase: Callable[..., Awaitable[list[SearchResult]]] | None = None
    changed_files_since: ChangedFiles | None = None
    classify_for_cleanup: CleanupClassifier | None = None

    async def storage(self) -> QdrantStorage:
        return await (self.get_storage or singletons.get_storage)()

    async def embedder(self) -> EmbeddingClient:
        return await (self.get_embedder or singletons.get_embedder)()

    async def global_vocab(self) -> GlobalVocabulary:
        return await (self.get_global_vocab or singletons.get_global_vocab)()

    async def indexing_service(self) -> IndexingService:
        return await (self.get_indexing_service or singletons.get_indexing_service)()

    async def search_service(self) -> SearchService:
        return await (self.get_search_service or singletons.get_search_service)()

    async def search(self, **kwargs: Any) -> list[SearchResult]:
        return await (self.search_codebase or search_query.search_codebase)(**kwargs)


DEFAULT_DEPS = Deps()


def validate_dir(path: str) -> str:
    """Resolve ``path`` to an existing directory or raise a validation error."""
    result = validate_directory_path(path)
    if isinstance(result, dict):
        message = format_error(result)
        raise OpError(message.removeprefix("Error: "), "validation", mcp_message=message)
    return str(result)
