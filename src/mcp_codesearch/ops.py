"""What the command and the MCP server do."""

from __future__ import annotations

import os
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

from mcp_codesearch.errors import CodesearchError
from mcp_codesearch.git import changed_files
from mcp_codesearch.index.files import list_files
from mcp_codesearch.index.languages import ALIASES, NAMES, language_of
from mcp_codesearch.index.store import Busy, Store, is_damage, summarize
from mcp_codesearch.index.update import pending, update
from mcp_codesearch.index.words import words
from mcp_codesearch.search.engine import Engine, Found, Hit, Name, first
from mcp_codesearch.search.syntax import Query, parse, qualified

# How long to wait for another process that is updating the index, in seconds. Most
# codebases are indexed from scratch in less.
_PATIENCE = 30
# How many uses to show with a definition.
_USES = 10


class Result(NamedTuple):
    """What a search has found, and what to know about it."""

    hits: list[Hit]
    more: bool
    notes: list[str]
    uses: Found | None = None  # of the name that the query consists of


# --------------------------------------------------------------------------- #
# Searches
# --------------------------------------------------------------------------- #


def search(
    query: str,
    paths: Sequence[str] = (),
    *,
    limit: int = 10,
    language: str | None = None,
    since: str | None = None,
    per_file: bool = False,
) -> Result:
    """Find code by what it does, or by the names and phrases in the query.

    Without a path, the codebase around the current directory is searched.
    """
    wanted = parse(query)
    if wanted.text and not words(wanted.text):  # such as =>, which only an exact search finds
        wanted = wanted._replace(text="", phrases=(*wanted.phrases, wanted.text))
    exact = not wanted.text
    if exact and not (wanted.phrases or wanted.function or wanted.type):
        raise CodesearchError(
            "the query is empty. Describe what the code does, such as 'websocket reconnection', "
            "or name it: fn:parse, class:Config, 'auth path:src -path:test'."
        )
    scope = _Scope(wanted, language, since, limit, per_file)
    return _ask(paths, Engine.search, scope, exact=exact)


def similar(
    code: str,
    path: str | None = None,
    *,
    file: str | None = None,
    limit: int = 10,
    language: str | None = None,
    per_file: bool = False,
) -> Result:
    """Find code like a snippet, which can be the content of ``file``."""
    if not words(code):
        raise CodesearchError("there is no code to compare with")
    own = os.path.realpath(file) if file else None
    scope = _Scope(Query(), language, None, limit, per_file)
    return _ask([path], lambda engine: engine.similar(code, own), scope)


def references(
    name: str,
    path: str | None = None,
    *,
    limit: int = 50,
    language: str | None = None,
    per_file: bool = False,
) -> Result:
    """Find the lines that mention a name."""
    if not words(qualified(name)[1]):
        raise CodesearchError("give the name of a function, a class or the like")
    scope = _Scope(Query(), language, None, limit, per_file)
    return _ask([path], lambda engine: engine.references(name), scope, exact=True)


class _Scope(NamedTuple):
    """Where to search in a codebase, and how much to return."""

    query: Query
    language: str | None
    since: str | None
    limit: int
    per_file: bool


class _Answer(NamedTuple):
    """What there is to know about a question in one codebase."""

    found: Found
    uses: Found
    is_exact: bool  # Every hit counts.
    name: Name | None  # that the query consists of, if it is defined here
    left_out: list[str]  # parts that are not in the index


def _ask(
    paths: Sequence[str | None],
    question: Callable[[Engine], Iterable[Hit]],
    scope: _Scope,
    *,
    exact: bool = False,
) -> Result:
    """Bring the indexes of codebases up to date, and ask them a question.

    ``exact`` tells that every hit counts, as it does for a name. Other searches nearly
    always find more, which is of less and less use.
    """
    language = _known_language(scope.language) if scope.language else None
    notes: list[str] = []
    places: dict[str, list[str]] = {}
    for path in paths or [None]:
        root, part = locate(path)
        places.setdefault(root, []).append(part)
    asked = [*places.items()]

    def answer(store: Store, parts: list[str], name: Name | None = None) -> _Answer:
        changed = changed_files(store.root, scope.since) if scope.since else None
        is_busy = False
        while True:
            made = store.made()
            try:
                update(store, wait=_PATIENCE)
            except Busy as e:
                is_busy = True
                notes.append(f"{e}, so the results can be incomplete or out of date")
            with store.reading():
                # Another process can have replaced it by a new one, which is still empty.
                if is_busy or store.made() == made:
                    return look(store, parts, changed, name)

    def look(
        store: Store, parts: list[str], changed: set[str] | None, name: Name | None
    ) -> _Answer:
        known = [part for part in parts if not part or store.has(part)]
        left_out = [part for part in parts if part not in known]
        engine = Engine(
            store,
            scope.query,
            limit=scope.limit,
            per_file=scope.per_file,
            # It is not known yet which hit is the best in several codebases.
            with_more=len(paths) < 2 or (len(asked) == 1 and not left_out),
            parts=known,
            language=language,
            changed=changed,
            name=name,
        )
        found = first(question(engine), scope.limit, per_file=scope.per_file)
        return _Answer(
            found._replace(more=found.more or engine.is_cut_off),
            first(engine.uses(), _USES),
            exact or engine.is_exact,
            engine.name,
            left_out,
        )

    answers: list[_Answer] = []
    for root, parts in asked:
        answers.append(with_index(root, partial(answer, parts=parts)))
        for part in answers[-1].left_out:  # The repository ignores it, but it was asked for.
            place = Path(root, part)
            if not place.is_dir():
                problem = "it is ignored, too large or not source code"
                raise CodesearchError(f"{place} is not indexed: {problem}")
            asked.append((str(place), [""]))

    # What is defined in one codebase can be used in the others.
    named = next((answer for answer in answers if answer.name), None)
    for i, (root, parts) in enumerate(asked):
        if named and not answers[i].name:
            again = with_index(root, partial(answer, parts=parts, name=named.name))
            answers[i] = again if named.is_exact else answers[i]._replace(uses=again.uses)

    hits, more = _merge([answer.found for answer in answers], scope.limit)
    if not hits:
        notes.append("nothing found")
    elif more and any(answer.is_exact for answer in answers):
        notes.append(f"these are only the first {len(hits)}")
    uses = _merge([answer.uses for answer in answers], _USES)
    return Result(hits, more, notes, uses if uses.hits else None)


def _merge(parts: Sequence[Found], limit: int) -> Found:
    """The best hits in several codebases, of which one can be inside of another."""
    ranked = sorted((hit for found in parts for hit in found.hits), key=lambda hit: -hit.score)
    hits = list({(hit.file, *hit[2:4], hit.name): hit for hit in ranked}.values())
    return Found(hits[:limit], len(hits) > limit or any(found.more for found in parts))


def with_index[T](root: str, action: Callable[[Store], T], *, fresh: bool = False) -> T:
    """Do something with the index of a codebase, and if it is damaged, with a new one."""
    try:
        with Store(root, fresh=fresh) as store:
            return action(store)
    except sqlite3.DatabaseError as e:
        if fresh or not is_damage(e):
            raise CodesearchError(f"the index of {root} failed: {e}", "index_error") from e
    return with_index(root, action, fresh=True)


def _known_language(name: str) -> str:
    """The language that a name or a file extension stands for."""
    given = name.strip().lower().removeprefix(".")
    language = ALIASES.get(given, given)
    if language not in NAMES:
        known = ", ".join(sorted(NAMES))
        raise CodesearchError(f"unknown language {name!r}. Use a file extension or one of: {known}")
    return language


# --------------------------------------------------------------------------- #
# Codebases
# --------------------------------------------------------------------------- #


def locate(path: str | None) -> tuple[str, str]:
    """The codebase that a path belongs to, and the path in it if that is only a part.

    A codebase is a Git repository or, outside of one, the directory itself. No path stands
    for all of the codebase around the current directory.
    """
    if path is not None and not path.strip():
        raise CodesearchError("the path is empty")
    try:
        target = Path(path or ".").expanduser().resolve(strict=True)
        str(target).encode()
    except FileNotFoundError as e:
        raise CodesearchError(f"path does not exist: {path}") from e
    except (OSError, RuntimeError, ValueError) as e:
        raise CodesearchError(f"invalid path {path!r}: {e}") from e
    directory = target if target.is_dir() else target.parent
    root = _repository(directory) or directory
    if path is None:
        if root in (Path.home(), Path(root.anchor)):
            raise CodesearchError(f"{root} is not a codebase. Name the path of one.")
        return str(root), ""
    part = target.relative_to(root).as_posix()
    return str(root), "" if part == "." else part


def _repository(directory: Path) -> Path | None:
    """The root of the Git work tree that a directory is in, if any.

    One in the home directory does not count for what is below that.
    """
    home = Path.home()
    for parent in (directory, *directory.parents):
        if parent == home != directory:
            return None
        if os.path.exists(parent / ".git"):  # a file, in linked work trees
            return parent
    return None


# --------------------------------------------------------------------------- #
# Indexes
# --------------------------------------------------------------------------- #


def index(path: str | None = None, *, force: bool = False) -> dict[str, Any]:
    """Update the index of a codebase, or with ``force`` make a new one."""
    root, _ = locate(path)

    def run(store: Store) -> dict[str, Any]:
        done = update(store, wait=600)
        return {**summarize(store.path, store.db)._asdict(), **done._asdict()}

    return with_index(root, run, fresh=force)


def status(path: str | None = None) -> dict[str, Any]:
    """What is in the index of a codebase, and what the next search will update."""
    root, _ = locate(path)

    def look(store: Store) -> dict[str, Any]:
        tasks, gone = pending(store)
        new = sum(task.file is None for task in tasks)
        changes = {"added": new, "modified": len(tasks) - new, "deleted": len(gone)}
        return {**summarize(store.path, store.db)._asdict(), "pending": changes}

    return with_index(root, look)


def preview(path: str | None = None) -> dict[str, Any]:
    """Which files of a codebase are indexed."""
    root, _ = locate(path)
    files = list_files(root)
    languages = Counter(language_of(name) for name in files)
    return {
        "path": root,
        "files": sorted(files),
        "bytes": sum(entry.size for entry in files.values()),
        "languages": dict(languages.most_common()),
    }
