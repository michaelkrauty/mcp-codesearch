"""Shared plumbing for operations: service providers, codebase roots, and failures."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mcp_codesearch import singletons
from mcp_codesearch.ops.models import ErrorCode, OpError, Scope

if TYPE_CHECKING:
    from vector_core import EmbeddingClient, GlobalVocabulary

    from mcp_codesearch.services import IndexingService, SearchService
    from mcp_codesearch.storage.qdrant import QdrantStorage


@dataclass(frozen=True)
class Deps:
    """Async providers for the backend services an operation needs.

    Every provider left as ``None`` resolves to the process-wide singleton at call
    time.
    """

    get_storage: Callable[[], Awaitable[QdrantStorage]] | None = None
    get_embedder: Callable[[], Awaitable[EmbeddingClient]] | None = None
    get_global_vocab: Callable[[], Awaitable[GlobalVocabulary]] | None = None
    get_indexing_service: Callable[[], Awaitable[IndexingService]] | None = None
    get_search_service: Callable[[], Awaitable[SearchService]] | None = None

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


DEFAULT_DEPS = Deps()


# --------------------------------------------------------------------------- #
# Codebase roots
# --------------------------------------------------------------------------- #


def _enclosing(directory: Path) -> Iterator[Path]:
    """Yield a directory and its parents, but stop at the home directory.

    A repository there holds dotfiles rather than everything below, and an index there
    would take in everything for the sake of one directory.
    """
    home = Path(os.path.expanduser("~")).resolve()
    for parent in (directory, *directory.parents):
        if parent == home:
            return
        yield parent


def _repository_root(directory: Path) -> Path | None:
    """The root of the Git work tree a directory is in, if any.

    In linked work trees, ``.git`` is a file.
    """
    return next((p for p in _enclosing(directory) if os.path.exists(p / ".git")), None)


def resolve_root(path: str | None = None, *, must_exist: bool = True) -> str:
    """Resolve the codebase a caller names.

    ``None`` and ``"."`` mean the enclosing Git repository, so that every
    subdirectory uses its index, or the current directory outside of one. Any
    other path is taken as given.
    """
    if path is not None and not path.strip():
        raise OpError("path cannot be empty", "invalid_input")
    try:
        named = Path(os.path.expanduser(path or "."))
        root = named.resolve()
        if named == Path():
            root = _repository_root(root) or root
        elif must_exist and not root.is_dir():
            problem = "is not a directory" if root.exists() else "does not exist"
            raise OpError(f"path {problem}: {path}", "invalid_input")
    except (OSError, ValueError) as e:
        raise OpError(f"invalid path {path!r}: {e}", "invalid_input") from e
    return str(root)


async def resolve_scope(path: str | None, deps: Deps) -> Scope:
    """Find the index to search for a path: its own, or one that includes it.

    A directory without an index of its own is searched through that of the nearest
    parent, instead of being indexed a second time. The parent must be in the same
    Git repository, if any, below the home directory, if the directory is, and its
    ignore rules must not leave the directory out.
    """
    from mcp_codesearch.indexer.discovery import walk_reaches  # noqa: PLC0415

    root = Path(resolve_root(path))
    repository = _repository_root(root)
    parents = [
        parent
        for parent in _enclosing(root)
        if parent != root and (repository is None or parent.is_relative_to(repository))
    ]
    if parents:
        storage = await deps.storage()
        indexed = set(await storage.list_collections())
        if storage.collection_name(str(root)) not in indexed:
            for parent in parents:
                if storage.collection_name(str(parent)) in indexed and walk_reaches(parent, root):
                    return Scope(str(parent), root.relative_to(parent).as_posix())
    return Scope(str(root))


def prefix_in(scope: Scope, prefix: str | None) -> str:
    """Resolve the prefix a caller gives to one relative to the codebase, or "" for all of it.

    It is relative to the directory that the caller searches, or an absolute path in
    the codebase. A leading slash alone makes no difference, but nothing leads out of
    that directory.
    """
    given = (prefix or "").strip()
    top = os.path.join(scope.root, scope.prefix)
    path = os.path.realpath(given)
    if not os.path.isabs(given) or not Path(path).is_relative_to(scope.root):
        path = os.path.normpath(os.path.join(top, given.lstrip("/")))
    if not Path(path).is_relative_to(top):
        raise OpError(f"the path prefix {given!r} leads out of {Path(top)}", "invalid_input")
    relative = os.path.relpath(path, scope.root)
    return "" if relative == "." else relative


def resolve_language(language: str | None) -> str | None:
    """Turn a language, an alias such as ``ts`` or an extension into the indexed name."""
    from mcp_codesearch.indexer.discovery import LANGUAGE_ALIASES  # noqa: PLC0415

    given = (language or "").strip().lower()
    if not given:
        return None
    name = given.removeprefix(".")
    known = sorted(set(LANGUAGE_ALIASES.values()))
    name = LANGUAGE_ALIASES.get(name, name)
    if name not in known:
        raise OpError(
            f"unknown language {language!r}. Use a file extension or one of: {', '.join(known)}",
            "invalid_input",
        )
    return name


# --------------------------------------------------------------------------- #
# Failures
# --------------------------------------------------------------------------- #

# Enough to name a wrapper and what it wraps without turning an unrelated
# handling chain into a wall of text.
_MAX_CAUSE_DEPTH = 4


def describe_exception(exc: BaseException) -> str:
    """Name an exception together with the causes it wraps.

    A wrapper may stringify to nothing and carry its entire meaning in the
    exception it holds: ``qdrant_client`` reports a transport failure as
    ``ResponseHandlingException(ReadTimeout(''))``, where both layers have an
    empty message and the type names are the only signal that a timeout is what
    went wrong. Reporting the type alone leaves a caller unable to tell a
    timeout from a refused connection, so the chain is walked and named.
    """
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc

    while current is not None and len(parts) < _MAX_CAUSE_DEPTH:
        if id(current) in seen:  # defensive: chains can be cyclic
            break
        seen.add(id(current))

        # A __str__ of its own can raise, and this runs while already handling
        # a failure: letting that escape would replace the error being reported
        # with an unrelated one. Degrade to the type name instead.
        try:
            message = str(current).strip()
        except Exception:  # noqa: BLE001 - diagnostics must not add a failure
            message = ""
        name = type(current).__name__
        parts.append(f"{name}: {message}" if message else name)
        # A cause only has to explain a message that is missing.
        if message:
            break

        # Prefer the causes a raiser stated deliberately -- an explicit
        # ``raise ... from e``, then a wrapper holding its cause as its sole
        # argument (how qdrant_client wraps httpx errors) -- and fall back to
        # the implicit context last, since that one can be incidental.
        following = current.__cause__
        if following is None and current.args:
            first = current.args[0]
            if isinstance(first, BaseException):
                following = first
        # ``raise ... from None`` sets __suppress_context__ to say the context
        # is not the cause; reporting it anyway would contradict the raiser.
        if following is None and not current.__suppress_context__:
            following = current.__context__
        current = following

    return " <- ".join(parts)


def as_op_error(error: Exception) -> OpError:
    """Describe any failure by what failed, since that decides what to do about it."""
    if isinstance(error, OpError):
        return error

    from qdrant_client.http.exceptions import (  # noqa: PLC0415
        ResponseHandlingException,
        UnexpectedResponse,
    )
    from vector_core import (  # noqa: PLC0415
        EmbeddingInputRejectedError,
        EmbeddingInputTooLongError,
        EmbeddingRequestTooLargeError,
        EmbeddingServiceError,
    )
    from vector_core.storage.qdrant import QdrantConnectionError  # noqa: PLC0415

    from mcp_codesearch.services.indexing_service import IndexBusyError  # noqa: PLC0415

    self_explanatory: dict[ErrorCode, tuple[type[Exception], ...]] = {
        "conflict": (IndexBusyError,),
        "embedding_service_error": (EmbeddingServiceError,),
        "invalid_input": (
            EmbeddingInputRejectedError,
            EmbeddingInputTooLongError,
            EmbeddingRequestTooLargeError,
        ),
    }
    for code, kinds in self_explanatory.items():
        if isinstance(error, kinds):
            return OpError(str(error), code)
    if isinstance(error, (QdrantConnectionError, ResponseHandlingException)):
        return OpError(
            f"Qdrant is unavailable: {describe_exception(error)}. Check that it is running "
            "and that VECTOR_QDRANT_URL points to it.",
            "qdrant_error",
        )
    if isinstance(error, UnexpectedResponse):
        return OpError(describe_exception(error), "qdrant_error")
    return OpError(describe_exception(error), "internal_error")
