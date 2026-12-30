"""Answer queries from the index of a codebase, and from its files."""

from __future__ import annotations

import json
import re
import sys
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Collection, Iterable, Iterator
from itertools import chain
from typing import NamedTuple

from mcp_codesearch.index import model
from mcp_codesearch.index.files import read_source
from mcp_codesearch.index.store import Store
from mcp_codesearch.index.words import keywords, query_words, split, words
from mcp_codesearch.search.rank import Candidate, importance, is_test, names_in, order
from mcp_codesearch.search.syntax import KINDS, Query, path_filter, qualified

# How many hits by words are compared by meaning, for each hit to show, and at least.
_BY_WORDS = 20
_LEAST = 200
# How close, as a cosine, a piece has to be to a query that it has no word of.
_CLOSE = 0.35
# How long a definition can be, in lines, to be shown as a whole if a piece of it matches.
_SHORT = 50
# What is shown of a long definition, in lines, and of a long line, in characters.
_MOST_LINES = 100
_MOST_CHARACTERS = 400
# How many files to keep in memory.
_MOST_TEXTS = 100


class Hit(NamedTuple):
    """Lines of a file, and the definition that they are, begin with or belong to."""

    root: str
    path: str
    first: int
    last: int
    language: str
    kind: str | None
    name: str | None
    score: float
    text: str

    @property
    def file(self) -> str:
        return f"{self.root}/{self.path}"


class Found(NamedTuple):
    """The best hits, and whether there are more."""

    hits: list[Hit]
    more: bool


def first(hits: Iterable[Hit], limit: int, *, per_file: bool = False) -> Found:
    """Take the first hits, or the first one of each file."""
    taken: list[Hit] = []
    for hit in hits:
        if per_file and any(hit.path == other.path for other in taken):
            continue
        if len(taken) == limit:
            return Found(taken, more=True)
        taken.append(hit)
    return Found(taken, more=False)


class _Symbol(NamedTuple):
    """A definition in the index."""

    file: int
    chunk: int
    name: str
    kind: str
    parent: str | None
    first: int
    last: int
    own: int  # the line where it begins after comments and decorators

    @property
    def title(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


class Engine:
    """Searches in the files of a codebase that a query and the other filters admit.

    Every search yields the best hits first.
    """

    def __init__(
        self,
        store: Store,
        query: Query = Query(),  # noqa: B008 - it cannot be changed
        *,
        limit: int = 10,
        per_file: bool = False,
        parts: Collection[str] = ("",),
        language: str | None = None,
        changed: Collection[str] | None = None,
    ) -> None:
        self._store = store
        self._query = query
        self._most = max(_BY_WORDS * limit, _LEAST)
        self._per_file = per_file
        self.is_cut_off = False  # whether there are more hits than those that are ranked
        self._lines: dict[int, list[str]] = {}
        rows = store.db.execute("SELECT id, path, language FROM files")
        self._files = {file: (path, language) for file, path, language in rows}
        admits = path_filter(query, parts)
        self._admitted = [
            file
            for file, (path, written_in) in self._files.items()
            if (language is None or written_in == language)
            and (changed is None or _is_changed(path, changed))
            and (admits is None or admits(path))
        ]
        # Tests that are next to the code, as is usual in Rust
        self._test_modules: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        for file, start, end in store.db.execute(
            "SELECT file, first, last FROM symbols WHERE kind = 'module' "
            "AND (name = 'test' COLLATE NOCASE OR name = 'tests' COLLATE NOCASE)"
        ):
            self._test_modules[file].append((start, end))

        self._among: set[int] | None = None  # the pieces to search, or all
        if len(self._admitted) < len(self._files):
            self._among = self._numbers("SELECT id FROM chunks WHERE file", self._admitted)
        # Whether to find only tests, or only what is none
        self._tests = {"test": True, "impl": False}.get(query.scope)
        if query.scope in KINDS:
            self._limit(self._numbers("SELECT chunk FROM symbols WHERE kind", KINDS[query.scope]))

    def _limit(self, pieces: set[int]) -> None:
        self._among = pieces if self._among is None else self._among & pieces

    # ----------------------------------------------------------------------- #
    # By words and meaning, by name, and for exact phrases
    # ----------------------------------------------------------------------- #

    def search(self) -> Iterator[Hit]:
        """Find what the query describes."""
        query = self._query
        text = " ".join([query.text, *query.phrases]).strip()
        if query.function or query.type:
            yield from self._definitions(text)
            return
        if self._tests is not None:
            rows = self._store.db.execute("SELECT id, file, first, last FROM chunks")
            pieces = {piece for piece, *place in rows if self._is_test(*place) is self._tests}
            self._limit(pieces)
        exact = self._containing(query.phrases) if query.phrases else set()
        found = self._ranked(text, exact, complete=True) if exact else iter(())
        if query.text:
            others = self._ranked(text, self._among)
            found = chain(found, (item for item in others if item[0].id not in exact))
        wanted = {*query_words(text)}
        focus = _pattern(query.phrases[0]) if query.phrases else None
        shown: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        for piece, score in found:
            symbol = self._main_symbol(piece, wanted)
            start, end = first, last = piece.first, piece.last
            if symbol:  # Most of a function is hard to understand without the rest.
                first, last = symbol.first, symbol.last
                if max(end, last) - min(start, first) < _SHORT:
                    start, end = min(start, first), max(end, last)
            if any(before <= first and last <= after for before, after in shown[piece.file]):
                continue
            shown[piece.file].append((start, end))
            # What has the phrases comes first, also among the hits in other codebases.
            total = score + (piece.id in exact)
            yield self._hit(piece.file, start, end, symbol, total, focus)

    def _definitions(self, text: str) -> Iterator[Hit]:
        """The definitions with the wanted name, the closest to it or to a text first."""
        patterns = [_pattern(phrase) for phrase in self._query.phrases]
        wanted = {*query_words(text)}
        vector = model.embed(words(text))
        scored = []
        for symbol, closeness in self._named():
            source = self._source(symbol.file, symbol.first, symbol.last)
            is_exact = all(pattern.search(source) for pattern in patterns)
            if not is_exact and not self._query.text:
                continue
            score = closeness
            if wanted:
                found = words(source)
                score = len(wanted.intersection(keywords(found).split())) / len(wanted) / 2
                if vector and (own := model.embed(found)):
                    score += model.closest(vector, [(0, own)])[0][1] / 2
                score += bool(patterns) and is_exact
            scored.append((score, symbol))
        for score, symbol in sorted(scored, key=lambda item: item[0], reverse=True):
            yield self._hit(symbol.file, symbol.first, symbol.last, symbol, score)

    def _named(self) -> Iterator[tuple[_Symbol, float]]:
        """The definitions whose names contain the wanted one, and how close they are.

        What is before the name can also be a module, which is a part of the path.
        """
        query = self._query
        owner, name = qualified(query.function or query.type)
        condition, kinds = _among("kind", KINDS["function" if query.function else "class"])
        rows = self._store.db.execute(
            f"SELECT symbols.* FROM symbols JOIN files ON files.id = file WHERE {condition} "
            "AND instr(lower(name), lower(?)) AND instr(lower(ifnull(parent, '')), lower(?)) "
            "AND (instr(lower(ifnull(parent, '')), lower(?)) "
            "OR instr(lower(path), lower(replace(?, '.', '/'))))",
            (*kinds, name, ".".join(qualified(query.type)).strip("."), owner, owner)
            if query.function
            else (*kinds, name, "", owner, owner),
        )
        found = []
        for symbol in map(_Symbol._make, rows):
            is_test = self._is_test(symbol.file, symbol.first, symbol.last)
            if self._tests not in (None, is_test) or (
                self._among is not None and symbol.chunk not in self._among
            ):
                continue
            here, there = symbol.name.lower(), name.lower()
            close = 0.9 if here == there else 0.8 if here.startswith(there) else 0.7
            if symbol.name == name:
                close = 1.0
            if owner and not _is_in(symbol.parent, owner):
                close -= 0.05
            path, _ = self._files[symbol.file]
            found.append(
                (-close, -importance(path, is_test), len(here), path, symbol.first, symbol)
            )
        for close, *_, symbol in sorted(found):
            yield symbol, -close

    def _containing(self, phrases: Iterable[str]) -> set[int]:
        """The pieces with every phrase."""
        among = self._among
        for phrase in phrases:
            found = set()
            for file in self._admitted:
                text = self._text(file)
                if phrase == phrase.lower():
                    text = text.lower()
                place = text.find(phrase)
                if place < 0:
                    continue
                rows = self._store.db.execute(
                    "SELECT first, id FROM chunks WHERE file = ?", (file,)
                )
                pieces = sorted(rows)
                line = 1
                counted = 0
                while place >= 0 and pieces:
                    line += text.count("\n", counted, place)
                    counted = place
                    found.add(pieces[max(bisect_right(pieces, (line, sys.maxsize)) - 1, 0)][1])
                    place = text.find(phrase, place + 1)
            among = found if among is None else found & among
        return among or set()

    def _ranked(
        self, text: str, among: Collection[int] | None, *, complete: bool = False
    ) -> Iterator[tuple[Candidate, float]]:
        """The pieces that match a text by words and meaning; if ``complete``, then the rest."""
        pool = self._most // 4
        by_words = self._by_words(query_words(text), among)
        by_meaning: list[int] = []
        if vector := model.embed(words(text)):
            # With few words in common, the meaning alone has to find the rest.
            pieces = self._vectors(by_words if len(by_words) >= pool else among)
            by_meaning = [
                piece
                for piece, closeness in model.closest(vector, pieces)[:pool]
                if closeness > _CLOSE or piece in by_words
            ]
        definitions = self._defining(text, among)
        candidates = self._candidates({*by_words[:pool], *by_meaning, *definitions})
        ranked = order(text, by_words[:pool], by_meaning, definitions, candidates)
        for piece, score in ranked:
            yield candidates[piece], score
        if complete:
            rest = self._candidates({*(among or ())} - candidates.keys())
            for piece in sorted(rest):
                yield rest[piece], 0.0
        elif len(by_words) > pool:
            self.is_cut_off = True

    def _by_words(self, wanted: list[str], among: Collection[int] | None) -> list[int]:
        """The pieces with the most and the rarest of the words, the best first."""
        if not wanted:
            return []
        condition, pieces = _among("+words.rowid", among)
        found = f"FROM words WHERE words MATCH ? AND {condition}"
        statement = f"SELECT rowid {found} ORDER BY rank LIMIT ?"
        if self._per_file:  # A single file could have the best of them all.
            statement = (
                f"SELECT piece, min(score) FROM (SELECT rowid AS piece, rank AS score {found}) "
                "JOIN chunks ON id = piece GROUP BY file ORDER BY min(score) LIMIT ?"
            )
        match = " OR ".join(f'"{word}"' for word in wanted)
        rows = self._store.db.execute(statement, (match, *pieces, self._most))
        return [row[0] for row in rows]

    def _vectors(self, among: Collection[int] | None) -> list[tuple[int, bytes]]:
        condition, pieces = _among("id", among)
        return self._store.db.execute(
            f"SELECT id, vector FROM chunks WHERE vector IS NOT NULL AND {condition}", pieces
        ).fetchall()

    def _defining(self, text: str, among: Collection[int] | None) -> dict[int, float]:
        """The pieces that define something the text names, and how much that counts."""
        names, strength = names_in(text)
        owner = qualified(text)[0] if strength == 1 else ""
        condition, pieces = _among("chunk", among)
        found: dict[int, float] = {}
        for name in names:
            rows = self._store.db.execute(
                "SELECT chunk, file, parent FROM symbols WHERE name = ? COLLATE NOCASE "
                f"AND name = ? AND {condition} LIMIT 200",
                (name, name, *pieces),
            )
            for piece, file, parent in rows:
                stem = self._files[file][0].rpartition("/")[2].rpartition(".")[0]
                weight = strength * (1.5 if _singular(stem) == _singular(name) else 1)
                if owner and not _is_in(parent, owner):
                    weight /= 2
                found[piece] = max(found.get(piece, 0), weight)
        return found

    # ----------------------------------------------------------------------- #
    # Similar code, and uses of a name
    # ----------------------------------------------------------------------- #

    def similar(self, text: str, own: str | None = None) -> Iterator[Hit]:
        """Find code like a text, but nothing that is in it, nor in the file ``own``."""
        vector = model.embed(words(text))
        known = "".join(text.split())
        if vector is None:
            return
        for number, closeness in model.closest(vector, self._vectors(self._among)):
            (piece,) = self._candidates([number]).values()
            symbol = self._main_symbol(piece, set())
            hit = self._hit(piece.file, piece.first, piece.last, symbol, closeness)
            if hit.file != own and "".join(hit.text.split()) not in known:
                yield hit

    def references(self, name: str) -> Iterator[Hit]:
        """Find the lines with a name, first where it is defined, and tests and texts last."""
        owner, name = qualified(name)
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
        condition, pieces = _among("+rowid", self._among)
        rows = self._store.db.execute(
            f"SELECT rowid FROM words WHERE words MATCH ? AND {condition}",
            (" AND ".join(f'"{word}"' for word in query_words(name)), *pieces),
        )
        files = self._numbers("SELECT file FROM chunks WHERE id", [row[0] for row in rows])

        def distance(file: int) -> tuple[float, str]:
            return -self._importance(file, 0, 0), self._files[file][0]

        ordered = sorted(files, key=distance)
        defining = self._numbers("SELECT file FROM symbols WHERE name", [name])
        definitions: defaultdict[int, set[int]] = defaultdict(set)
        for file in ordered:
            for symbol in self._symbols(file) if file in defining else ():
                if symbol.name == name and (line := self._line_of(symbol, pattern)):
                    definitions[file].add(line)
                    if not owner or _is_in(symbol.parent, owner):
                        yield self._hit(file, line, line, symbol, 1.0, pattern)
        for file in ordered:
            around: list[_Symbol] = []
            coming = deque(self._symbols(file))
            for number, text in enumerate(self._text_lines(file), 1):
                while coming and coming[0].first <= number:
                    around.append(coming.popleft())
                if number not in definitions[file] and pattern.search(text):
                    around = [symbol for symbol in around if symbol.last >= number]
                    innermost = around[-1] if around else None
                    yield self._hit(file, number, number, innermost, 1.0, pattern)

    def _line_of(self, symbol: _Symbol, pattern: re.Pattern[str]) -> int | None:
        """The line with the name of a definition, which annotations can be before."""
        lines = self._text_lines(symbol.file)[: symbol.last]
        for number, line in enumerate(lines[symbol.own - 1 :], symbol.own):
            if pattern.search(line) and not line.lstrip().startswith(("@", "[")):
                return number
        return None

    # ----------------------------------------------------------------------- #
    # Pieces, definitions and text
    # ----------------------------------------------------------------------- #

    def _is_test(self, file: int, start: int, end: int) -> bool:
        path, _ = self._files[file]
        modules = self._test_modules.get(file, ())
        return is_test(path) or any(first <= start and end <= last for first, last in modules)

    def _importance(self, file: int, start: int, end: int) -> float:
        return importance(self._files[file][0], self._is_test(file, start, end))

    def _numbers(self, statement: str, values: Iterable[object]) -> set[int]:
        """The numbers that a statement finds for any of the values at its end."""
        condition, parameters = _among("", values)
        return {row[0] for row in self._store.db.execute(statement + condition, parameters)}

    def _candidates(self, pieces: Iterable[int]) -> dict[int, Candidate]:
        condition, numbers = _among("id", pieces)
        rows = self._store.db.execute(
            f"SELECT id, file, first, last FROM chunks WHERE {condition}", numbers
        )
        return {
            piece: Candidate(
                piece, file, self._files[file][0], start, end, self._is_test(file, start, end)
            )
            for piece, file, start, end in rows
        }

    def _symbols(self, file: int) -> list[_Symbol]:
        """The definitions in a file in order, those around others before them."""
        rows = self._store.db.execute(
            "SELECT * FROM symbols WHERE file = ? ORDER BY first, last DESC", (file,)
        )
        return [_Symbol(*row) for row in rows]

    def _main_symbol(self, piece: Candidate, wanted: set[str]) -> _Symbol | None:
        """What a piece is a part of, or of what begins in it, what matches the query best."""
        symbols = self._symbols(piece.file)
        around = [s for s in symbols if s.first < piece.first <= s.last]
        begun = [s for s in symbols if s.chunk == piece.id]
        if not begun:
            return around[-1] if around else None

        def matching(symbol: _Symbol) -> tuple[int, int]:
            start, end = max(symbol.first, piece.first), min(symbol.last, piece.last)
            title = {part for word in words(symbol.title) for part in split(word)}
            text = {*keywords(words(self._source(piece.file, start, end))).split()}
            return len(wanted & title), len(wanted & text)

        # The end of a definition can be in the same piece as the beginning of the next.
        inside = [*begun, *(symbol for symbol in around if symbol.last < piece.last)]
        fitting = [s for s in inside if self._is_test(s.file, s.first, s.last) == piece.is_test]
        best = max(map(matching, fitting or inside))
        if best == (0, 0):
            return begun[0]
        return min(
            (symbol for symbol in fitting or inside if matching(symbol) == best),
            key=lambda symbol: symbol.last - symbol.first,
        )

    def _hit(
        self,
        file: int,
        start: int,
        end: int,
        symbol: _Symbol | None,
        score: float,
        focus: re.Pattern[str] | None = None,
    ) -> Hit:
        """Show some lines. ``focus`` is what has to be seen of a long one."""
        path, language = self._files[file]
        lines = [_clip(line, focus) for line in self._text_lines(file)[start - 1 : end]]
        if (rest := len(lines) - _MOST_LINES) > 0:
            lines[_MOST_LINES:] = [f"... {rest} more lines"]
        kind, name = (symbol.kind, symbol.title) if symbol else (None, None)
        text = "\n".join(lines)
        return Hit(self._store.root, path, start, end, language, kind, name, score, text)

    def _source(self, file: int, start: int, end: int) -> str:
        """Some lines of a file."""
        return "\n".join(self._text_lines(file)[start - 1 : end])

    def _text_lines(self, file: int) -> list[str]:
        if file not in self._lines:
            if len(self._lines) > _MOST_TEXTS:
                self._lines.clear()
            self._lines[file] = self._text(file).split("\n")
        return self._lines[file]

    def _text(self, file: int) -> str:
        try:
            return read_source(self._store.root, self._files[file][0]) or ""
        except OSError:  # it has gone since the index was updated
            return ""


def _is_changed(path: str, changed: Collection[str]) -> bool:
    """Whether Git reports a file as changed, or a repository around it."""
    while path not in changed:
        path = path.rpartition("/")[0]
        if not path:
            return False
    return True


def _is_in(parent: str | None, owner: str) -> bool:
    """Whether ``Outer.Inner`` ends with ``Inner``, for example."""
    return f".{parent}".endswith(f".{owner}")


def _pattern(phrase: str) -> re.Pattern[str]:
    """What finds a phrase, in any case if it has no capital letters."""
    return re.compile(re.escape(phrase), re.IGNORECASE if phrase == phrase.lower() else 0)


def _clip(line: str, focus: re.Pattern[str] | None) -> str:
    line = line.rstrip()
    if len(line) <= _MOST_CHARACTERS:
        return line
    match = focus.search(line) if focus else None
    start = max(0, match.start() - _MOST_CHARACTERS // 2) if match else 0
    return f"{'...' if start else ''}{line[start : start + _MOST_CHARACTERS]}..."


def _among(column: str, values: Iterable[object] | None) -> tuple[str, list[str]]:
    """A condition for SQL that admits only some values, and its parameters."""
    if values is None:
        return "true", []
    return f"{column} IN (SELECT value FROM json_each(?))", [json.dumps(list(values))]


def _singular(name: str) -> str:
    return name.lower().replace("_", "").rstrip("s")
