"""Answer queries from the index of a codebase, and from its files."""

from __future__ import annotations

import json
import re
import sys
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Collection, Iterable, Iterator, Sequence
from functools import lru_cache
from itertools import chain
from string import whitespace
from typing import NamedTuple

from mcp_codesearch.index import model
from mcp_codesearch.index.files import read_bytes, read_source
from mcp_codesearch.index.languages import BARE_CALLS, DATA, PROSE, REQUIRE, grammar_of
from mcp_codesearch.index.store import Store
from mcp_codesearch.index.words import keywords, query_words, split, words
from mcp_codesearch.search.rank import (
    Candidate,
    importance,
    is_name,
    is_test,
    names_in,
    order,
)
from mcp_codesearch.search.syntax import KINDS, Query, path_filter, qualified

# How many hits by words are compared by meaning, for each hit to show, and at least.
_BY_WORDS = 20
_LEAST = 200
# How close, as a cosine, a piece has to be to a query that it has no word of.
_CLOSE = 0.35
# How long a definition can be, in lines, to be shown as a whole if a piece of it matches.
_SHORT = 50
# How many lines a hit has at most, and how many characters a line.
_MOST_LINES = 100
_HEAD = 20  # of a class, before its members
_MOST_CHARACTERS = 400
# How close a definition is that has exactly the wanted name, but not such an owner.
_EXACT = 0.95
# With more definitions than this, a plain word is no name to look for, but a description.
_FEW = 3
# What a name belongs to where it is used, such as ``pool`` in ``self.pool[0].name``.
_BEFORE = re.compile(
    r"(?<!\w)(\w++)(?:\([^()]*\)|\[[^\[\]]*\]|(?:::)?<[^<>]*>)*(?:\.prototype)?"
    r"[?!&]*\s*(?:(?:\.|::|->)\s*|:)[#$]?\Z"
)
_CALL = re.compile(  # in the same line
    r"(?:!|\?\.)?[^\S\n]*\(|(?:::)?<(?:[^<>()\n]|<[^<>()\n]*>)*>[^\S\n]*\("
)
_DECORATOR = re.compile(r"@[\w.]*\Z")
_ANNOTATIONS = re.compile(r"\s*(?:@[\w.]+(?:\([^()]*\))?\s*|\[[^\[\]]*\]\s*)+")
# What stands for the object or the type itself in a method.
_SELF = frozenset("cls self Self static super this".split())
# How many files to keep in memory.
_MOST_TEXTS = 100


class Hit(NamedTuple):
    """Lines of a file, and the definition that they are, begin with or belong to.

    Not all of them are in ``lines``, which has each with its number, if there are many.
    """

    root: str
    path: str
    first: int
    last: int
    language: str
    kind: str | None
    name: str | None
    score: float
    lines: list[tuple[int, str]]
    more: tuple[Hit, ...] = ()  # what else fits the query in the same file

    @property
    def text(self) -> str:
        """The lines, with dots in place of those that are left out."""
        text = []
        before = self.first - 1
        for number, line in self.lines:
            text += ["..."] * (number > before + 1) + [line]
            before = number
        return "\n".join(text + ["..."] * (before < self.last))

    @property
    def file(self) -> str:
        return f"{self.root}/{self.path}"

    @property
    def size(self) -> int:
        """How many lines there are to show, with those of the other parts."""
        return len(self.lines) + sum(part.size for part in self.more)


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


class Name(NamedTuple):
    """A name that a query consists of, and what its definitions tell about the uses."""

    name: str
    owners: frozenset[str]  # What it belongs to, if the query tells that.
    is_free: bool  # It can also be used without its owner.
    is_plain: bool  # It is a word that variables have as well, so that only calls count.


class Engine:
    """Searches in the files of a codebase that a query and the other filters admit.

    Every search yields the best hits first, and the best one for a description
    ``with_more`` from its file. If the query is a ``name`` that is defined in another
    codebase, this one only has uses of it.
    """

    def __init__(
        self,
        store: Store,
        query: Query = Query(),  # noqa: B008 - it cannot be changed
        *,
        limit: int = 10,
        per_file: bool = False,
        with_more: bool = True,
        parts: Collection[str] = ("",),
        language: str | None = None,
        changed: Collection[str] | None = None,
        name: Name | None = None,
    ) -> None:
        self._store = store
        self._query = query
        self._most = max(_BY_WORDS * limit, _LEAST)
        self._per_file = per_file
        self._with_more = with_more and not per_file
        self.is_cut_off = False  # whether there are more hits than those that are ranked
        self.is_exact = name is not None  # whether all hits are definitions of the name
        self.name = name
        self._defined: frozenset[_Symbol] = frozenset()
        self._shown: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        self._texts: dict[int, str] = {}
        self._lines: dict[int, list[str]] = {}
        self._outlines: dict[int, list[_Symbol]] = {}
        rows = store.db.execute("SELECT id, path, language FROM files")
        self._files = {file: (path, language) for file, path, language in rows}
        self._admitted: Collection[int] = self._files
        admits = path_filter(query, parts)
        if language or changed is not None or admits:
            self._admitted = [
                file
                for file, (path, written_in) in self._files.items()
                if (not language or written_in == language)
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
        if self.name:
            return
        if not query.phrases and not self._per_file:
            symbols = self._named_exactly(text)
            self.is_exact = is_name(text) and bool(symbols)
            if not self.is_exact and len(symbols) > _FEW:
                symbols = []
            self._define(text, symbols)
            for symbol in symbols:
                self._shown[symbol.file].append((symbol.first, symbol.last))
                place = symbol.file, symbol.first, symbol.last
                yield self._hit(*place, symbol, self._importance(*place))
            if self.is_exact:
                return
        yield from self._described(text)

    def _described(self, text: str) -> Iterator[Hit]:
        """The pieces that a text describes, but none of the lines that are shown already."""
        query = self._query
        if self._tests is not None:
            rows = self._store.db.execute("SELECT id, file, first, last FROM chunks")
            pieces = {piece for piece, *place in rows if self._is_test(*place) is self._tests}
            self._limit(pieces)
        exact = self._containing(query.phrases) if query.phrases else set()
        ranked = [*self._ranked(text, self._among)] if query.text else []
        # What has the phrases comes first, also among the hits in other codebases.
        with_phrases = self._ranked(text, exact, complete=True) if exact else ()
        found = chain(((piece, score + 1) for piece, score in with_phrases), ranked)
        wanted = {*query_words(text)}
        any_word = _any_of(wanted)
        patterns = [_pattern(phrase) for phrase in query.phrases]

        def fits(file: int, first: int, last: int, score: float) -> bool:
            """Whether lines have what their score says: the phrases, or a word of the text."""
            source = self._source(file, first, last)
            if score < 1:
                return self._store.would_find(any_word, keywords(words(source)))
            return all(pattern.search(source) for pattern in patterns)

        def show(piece: Candidate, score: float, most: int = 0) -> Hit | None:
            """Show new lines of a piece, or all of the short definition that they are in.

            Beside another hit in the file, there can only be ``most`` lines.
            """
            for first, last in self._new(piece.file, piece.first, piece.last):
                if most and last - first >= most:
                    continue
                # The rest of a piece can have nothing to do with the query, and a piece can
                # have its rank from the name of the file, which is no reason to show more.
                is_whole = (first, last) == (piece.first, piece.last)
                if (most or not is_whole) and not fits(piece.file, first, last, score):
                    continue
                part = self._main_symbol(piece._replace(first=first, last=last), wanted)
                place = first, last
                if part:  # Most of a function is hard to understand without the rest.
                    start, end = min(first, part.first), max(last, part.last)
                    if end - start < min(most or _SHORT, _SHORT):
                        tests = [] if piece.is_test else self._test_modules[piece.file]
                        beside = [test for test in tests if test[1] < first or last < test[0]]
                        around = self._new(piece.file, start, end, beside)
                        place = next(lines for lines in around if lines[0] <= first <= lines[1])
                self._shown[piece.file].append(place)
                return self._hit(piece.file, *place, part, score, patterns)
            return None

        with_more = self._with_more
        for piece, score in found:
            while hit := show(piece, score):
                parts = [hit]
                for other, its_score in ranked if with_more else ():
                    if (other.file, other.is_test) != (piece.file, piece.is_test):
                        continue
                    # Blank lines before and after a part can join it with the others.
                    while (most := _MOST_LINES - hit.size - 2) > 0 and (
                        part := show(other, its_score, most)
                    ):
                        parts.append(part)
                        hit = self._joined(piece.file, parts)
                with_more = False
                yield hit

    def _new(
        self, file: int, start: int, end: int, without: Iterable[tuple[int, int]] = ()
    ) -> Iterator[tuple[int, int]]:
        """Where some lines are not shown yet, ``without`` others and blank ones at the ends."""
        lines = self._text_lines(file)
        places = chain(self._shown[file], without)
        inside = (place for place in places if place[0] <= end and start <= place[1])
        for first, last in [*sorted(inside), (end + 1, end + 1)]:
            some = enumerate(lines[start - 1 : first - 1], start)
            # The index has the same notion of what is blank.
            new = [number for number, line in some if line.strip(whitespace)]
            if new:
                yield new[0], new[-1]
            start = max(start, last + 1)

    def _joined(self, file: int, parts: list[Hit]) -> Hit:
        """The first part of a file with the others in order, joined if they are neighbors."""
        joined: list[Hit] = []
        main = 0
        for part in sorted(parts, key=lambda part: part.first):
            last = joined[-1] if joined else None
            if (
                last
                and last.name == part.name
                and part.first <= last.last + 2
                and not self._source(file, last.last + 1, part.first - 1).strip()
            ):
                between = [(number, "") for number in range(last.last + 1, part.first)]
                lines = [*last.lines, *between, *part.lines]
                joined[-1] = last._replace(last=part.last, lines=lines)
            else:
                joined.append(part)
            if part is parts[0]:
                main = len(joined) - 1
        hit = joined.pop(main)
        return hit._replace(score=parts[0].score, more=(*joined,))

    def _definitions(self, text: str) -> Iterator[Hit]:
        """The definitions with the wanted name, the closest to it or to a text first."""
        name = self._query.function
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
        best = max((score for score, _ in scored), default=0)
        if not text and best >= _EXACT:
            self.is_exact = True
            exact = [symbol for score, symbol in scored if score == best]
            self._define(".".join(filter(None, [self._query.type, name])), exact)
        for score, symbol in sorted(scored, key=lambda item: item[0], reverse=True):
            yield self._hit(symbol.file, symbol.first, symbol.last, symbol, score, patterns)

    def _named(self) -> Iterator[tuple[_Symbol, float]]:
        """The definitions whose names contain the wanted one, and how close they are.

        What is before the name can also be a module, which is a part of the path.
        """
        query = self._query
        owner, name = qualified(query.function or query.type)
        wanted = owner or (query.type if query.function else "")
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
            if wanted and not _is_in(symbol.parent, wanted):
                close -= 1 - _EXACT
            found.append((symbol, close))
        yield from sorted(found, key=lambda item: (-item[1], self._place(item[0])))

    def _named_exactly(self, text: str) -> list[_Symbol]:
        """The definitions of ``name``, or of ``owner.name`` in a type or module."""
        owner, name = qualified(text)
        rows = self._store.db.execute(
            "SELECT * FROM symbols WHERE name = ? COLLATE NOCASE AND name = ? "
            "AND kind != 'section'",
            (name, name),
        )
        kinds = KINDS.get(self._query.scope)
        symbols = [
            symbol
            for symbol in map(_Symbol._make, rows)
            if (self._among is None or symbol.chunk in self._among)
            and (kinds is None or symbol.kind in kinds)
            and self._tests in (None, self._is_test(symbol.file, symbol.first, symbol.last))
            and not (symbol.kind == "constant" and self._is_import(symbol))
        ]
        if owner:
            module = owner.rpartition(".")[2]
            symbols = [s for s in symbols if _is_in(s.parent, owner)] or [
                s for s in symbols if module in re.split(r"[/.]", self._files[s.file][0])
            ]
        return sorted(symbols, key=self._place)

    def _is_import(self, symbol: _Symbol) -> bool:
        """Whether a constant stands for a module, as in ``const fs = require("fs")``."""
        return REQUIRE.match(self._source(symbol.file, symbol.own, symbol.last)) is not None

    def _define(self, text: str, symbols: list[_Symbol]) -> None:
        """Note what a name means that has these definitions."""
        owner, name = qualified(text)
        if not symbols:
            return
        self._defined = frozenset(symbols)
        owners = [owner, *(symbol.parent for symbol in symbols)] if owner else []
        kinds = {symbol.kind for symbol in symbols}
        self.name = Name(
            name,
            frozenset(owner.rpartition(".")[2] for owner in owners if owner),
            any(symbol.parent is None for symbol in symbols),
            not owner and not is_name(name) and kinds <= {*KINDS["function"], "constant"},
        )

    def _place(self, symbol: _Symbol) -> tuple[object, ...]:
        """The place of a definition among others that fit a query as well as it does.

        A file is often called like what matters most in it, and long definitions matter
        more than short ones, such as the parts of a class that are in other files.
        """
        path, _ = self._files[symbol.file]
        return (
            -self._importance(symbol.file, symbol.first, symbol.last),
            len(symbol.name),
            _singular(path.rpartition("/")[2].rpartition(".")[0]) != _singular(symbol.name),
            symbol.parent is not None,
            symbol.kind == "impl",
            symbol.first - symbol.last,
            path,
            symbol.first,
        )

    def _containing(self, phrases: Iterable[str]) -> set[int]:
        """The pieces with every phrase."""
        among = self._among
        for phrase in phrases:
            found = set()
            wanted = phrase.encode(errors="surrogatepass")
            for file in self._admitted:
                content = self._content(file, phrase)
                place = content.find(wanted)
                if place < 0:
                    continue
                rows = self._store.db.execute(
                    "SELECT first, id FROM chunks WHERE file = ?", (file,)
                )
                pieces = sorted(rows)
                line = 1
                counted = 0
                while place >= 0 and pieces:
                    line += content.count(b"\n", counted, place)
                    counted = place
                    found.add(pieces[max(bisect_right(pieces, (line, sys.maxsize)) - 1, 0)][1])
                    place = content.find(wanted, place + 1)
            among = found if among is None else found & among
        return among or set()

    def _content(self, file: int, phrase: str) -> bytes:
        """Where to look for a phrase in a file: in lower case, if the phrase is.

        It takes much longer to decode a file, which only some have to be.
        """
        path, _ = self._files[file]
        in_any_case = phrase == phrase.lower()
        if path.endswith(".ipynb") or (in_any_case and not phrase.isascii()):
            text = self._text(file)
            return (text.lower() if in_any_case else text).encode()
        try:
            content = read_bytes(self._store.root, path)
        except OSError:  # it has gone since the index was updated
            return b""
        if not in_any_case:
            return content
        if not content.isascii():
            for letter in "\u0130\u212a":  # A dotted I and the sign for Kelvin become i and k.
                if letter.lower()[0] in phrase:
                    content = content.replace(letter.encode(), letter.lower().encode())
        return content.lower()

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
        rows = self._store.db.execute(statement, (_any_of(wanted), *pieces, self._most))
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
        pattern = _word(name)
        files = self._files_with(name)
        defining = self._numbers("SELECT file FROM symbols WHERE name", [name])
        definitions: defaultdict[int, set[int]] = defaultdict(set)
        for file in files:
            for symbol in self._symbols(file) if file in defining else ():
                if symbol.name == name and (line := self._line_of(symbol)):
                    definitions[file].add(line)
                    if not owner or _is_in(symbol.parent, owner):
                        yield self._hit(file, line, line, symbol, 1.0, [pattern])
        for file in files:
            last = 0
            for number, _, around in self._around(file, _matches(self._text(file), pattern)):
                if number not in definitions[file] and number != last:
                    innermost = around[-1] if around else None
                    yield self._hit(file, number, number, innermost, 1.0, [pattern])
                last = number

    def uses(self) -> Iterator[Hit]:
        """Find where the code uses what the query names, if that is defined.

        There is one line for each function or the like that does. Those in the definitions
        themselves come later, and those in tests last.
        """
        if self.name is None or self._per_file:
            return
        pattern = _word(self.name.name)
        later: list[Hit] = []
        for file in self._files_with(self.name.name):
            only_tests = is_test(self._files[file][0])
            if only_tests:
                yield from sorted(later, key=lambda hit: -hit.score)
                later.clear()
            for number, around in self._uses_in(file, self.name):
                in_test = self._is_test(file, number, number)
                if self._tests not in (None, in_test):
                    continue
                score = 0.3 if in_test else 1.0 if self._defined.isdisjoint(around) else 0.9
                symbol = around[-1] if around else None
                hit = self._hit(file, number, number, symbol, score, [pattern])
                if score < 1 and not only_tests:
                    later.append(hit)
                else:
                    yield hit
        yield from sorted(later, key=lambda hit: -hit.score)

    def _uses_in(self, file: int, name: Name) -> Iterator[tuple[int, list[_Symbol]]]:
        """The first line in each definition of a file that uses a name, and what is around it."""
        from mcp_codesearch.index.parse import Code  # noqa: PLC0415 - slow to load

        path, language = self._files[file]
        if language in PROSE | DATA:
            return
        text = self._text(file)
        possible = (
            (number, (match.start(), fits))
            for number, match in _matches(text, _word(name.name))
            if (fits := _fits(match, name, language)) is not False
        )
        code = None
        seen = set()
        # Most files with a common name have other things that are called so. Nothing more has
        # to be known about them.
        for number, (start, fits), around in self._around(file, possible):
            symbol = around[-1] if around else None
            if symbol in seen or (
                symbol and symbol.name == name.name and number == self._line_of(symbol)
            ):
                continue
            code = code or Code(self._text_lines(file), grammar_of(path, language))
            column = start - text.rfind("\n", 0, start) - 1
            if (fits or (symbol and _is_part(symbol, name))) and code.is_at(number, column):
                seen.add(symbol)
                yield number, around

    def _files_with(self, name: str) -> list[int]:
        """The files with a name, those first that matter most, and tests last."""
        if not query_words(name):  # such as an operator
            return []
        condition, pieces = _among("+rowid", self._among)
        rows = self._store.db.execute(
            f"SELECT rowid FROM words WHERE words MATCH ? AND {condition}",
            (" AND ".join(f'"{word}"' for word in query_words(name)), *pieces),
        )
        files = self._numbers("SELECT file FROM chunks WHERE id", [row[0] for row in rows])

        def place(file: int) -> tuple[object, ...]:
            path = self._files[file][0]
            return is_test(path), -self._importance(file, 0, 0), path

        return sorted(files, key=place)

    def _around[T](
        self, file: int, places: Iterable[tuple[int, T]]
    ) -> Iterator[tuple[int, T, list[_Symbol]]]:
        """Add to each place, a line with something in it, the definitions around the line.

        The lines have to be in order, and the definitions are from outer to inner.
        """
        around: list[_Symbol] = []
        coming = None
        for number, found in places:
            if coming is None:
                coming = deque(self._symbols(file))
            while coming and coming[0].first <= number:
                around.append(coming.popleft())
            around = [symbol for symbol in around if symbol.last >= number]
            yield number, found, around

    def _line_of(self, symbol: _Symbol) -> int | None:
        """The line with the name of a definition, which annotations can be before."""
        pattern = _word(symbol.name)
        lines = self._text_lines(symbol.file)[symbol.own - 1 : symbol.last]
        for number, line in enumerate(lines, symbol.own):
            annotations = _ANNOTATIONS.match(line)
            if pattern.search(line, annotations.end() if annotations else 0):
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
        if file not in self._outlines:
            rows = self._store.db.execute(
                "SELECT * FROM symbols WHERE file = ? ORDER BY first, last DESC", (file,)
            )
            self._outlines[file] = [_Symbol(*row) for row in rows]
        return self._outlines[file]

    def _main_symbol(self, piece: Candidate, wanted: set[str]) -> _Symbol | None:
        """What a piece is a part of, or of what begins in it, what matches the query best."""
        symbols = self._symbols(piece.file)
        around = [s for s in symbols if s.first < piece.first <= s.last]
        begun = [s for s in symbols if s.chunk == piece.id and piece.first <= s.first <= piece.last]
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
        focus: Sequence[re.Pattern[str]] = (),
    ) -> Hit:
        """Show some lines. ``focus`` is what has to be seen of many, and of a long one."""
        path, language = self._files[file]
        text = self._text_lines(file)
        numbers = every = [*range(start, min(end, len(text)) + 1)]
        if len(every) > _MOST_LINES:
            members = [
                member
                for member in self._symbols(file)
                if symbol
                and symbol.kind not in KINDS["function"]
                and member.parent == symbol.title
                and start < member.first <= end
            ]
            if symbol and members:  # Of a long class, the beginning and its members tell most.
                head = min(members[0].first, symbol.own + _HEAD)
                named = (self._line_of(member) or member.own for member in members)
                numbers = sorted({*range(max(start, symbol.own - _HEAD), head), *named})
            numbers = numbers[:_MOST_LINES]
            source = self._source(file, start, end)
            matches = [match.span() for pattern in focus if (match := pattern.search(source))]
            found = {start + source.count("\n", 0, place) for place in chain(*matches)}
            if not found <= {*numbers}:
                beside = _HEAD // len(found)
                around = {n for n in every if any(abs(n - line) <= beside for line in found)}
                numbers = sorted({*numbers[: max(_MOST_LINES - len(around), 0)], *around})
                numbers = numbers[:_MOST_LINES]  # if there are that many phrases
        lines = [(n, _clip(text[n - 1], focus)) for n in numbers if n <= len(text)]
        kind, name = (symbol.kind, symbol.title) if symbol else (None, None)
        return Hit(self._store.root, path, start, end, language, kind, name, score, lines)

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
        if file not in self._texts:
            if len(self._texts) > _MOST_TEXTS:
                self._texts.clear()
            try:
                text = read_source(self._store.root, self._files[file][0])
            except OSError:  # it has gone since the index was updated
                text = None
            self._texts[file] = text or ""
        return self._texts[file]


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


@lru_cache(maxsize=1 << 12)
def _parts(name: str) -> frozenset[str]:
    """The words by which something can be known to be an instance of a type, or many."""
    whole, *parts = split(name)
    return frozenset({_singular(whole), *(_singular(part) for part in parts if len(part) > 2)})


def _fits(match: re.Match[str], name: Name, language: str) -> bool | None:
    """Whether something seems to be what a name means, by what is before and after it.

    None if that depends on what it is a part of.
    """
    text = match.string
    start, end = match.span()
    is_call = (
        _CALL.match(text, end) is not None
        or language in BARE_CALLS
        or _DECORATOR.search(text, max(start - 1000, 0), start) is not None
    )
    if name.is_plain and not is_call:
        return False
    if not name.owners:
        return True
    # What it belongs to can be in the line before, or in the one before that.
    before = _BEFORE.search("\n".join(text[max(start - 200, 0) : start].split("\n")[-3:]))
    if before and before[1] not in _SELF:
        return any(not _parts(owner).isdisjoint(_parts(before[1])) for owner in name.owners)
    if before is None and name.is_free:
        return True  # as it can be imported from its module
    return None if before or is_call else False


def _is_part(symbol: _Symbol, name: Name) -> bool:
    """Whether a definition is in what a name belongs to, or in something like that."""
    around = symbol.parent if symbol.kind in KINDS["function"] else symbol.title
    # A subclass is often called like its parent, as in ``ThreadPool`` for ``Pool``.
    ends = {_singular(split(part)[-1]) for part in (around or "").split(".")}
    return any(_singular(split(owner)[-1]) in ends for owner in name.owners)


def _word(name: str) -> re.Pattern[str]:
    """What finds a name, but not as a part of another one."""
    name = re.escape(name)  # A pattern that begins with plain text is found much faster.
    return re.compile(rf"{name}(?!\w)(?<!\w{name})")


def _matches(text: str, pattern: re.Pattern[str]) -> Iterator[tuple[int, re.Match[str]]]:
    """Where something is found, with the number of the line."""
    number, counted = 1, 0
    for match in pattern.finditer(text):
        number += text.count("\n", counted, match.start())
        counted = match.start()
        yield number, match


def _any_of(words: Iterable[str]) -> str:
    """What finds in the index whatever has one of the words."""
    return " OR ".join(f'"{word}"' for word in words)


def _pattern(phrase: str) -> re.Pattern[str]:
    """What finds a phrase, in any case if it has no capital letters."""
    return re.compile(re.escape(phrase), re.IGNORECASE if phrase == phrase.lower() else 0)


def _clip(line: str, focus: Iterable[re.Pattern[str]]) -> str:
    line = line.rstrip()
    if len(line) <= _MOST_CHARACTERS:
        return line
    match = next(filter(None, (pattern.search(line) for pattern in focus)), None)
    start = max(0, match.start() - _MOST_CHARACTERS // 2) if match else 0
    return f"{'...' if start else ''}{line[start : start + _MOST_CHARACTERS]}..."


def _among(column: str, values: Iterable[object] | None) -> tuple[str, list[str]]:
    """A condition for SQL that admits only some values, and its parameters."""
    if values is None:
        return "true", []
    return f"{column} IN (SELECT value FROM json_each(?))", [json.dumps(list(values))]


def _singular(name: str) -> str:
    return name.lower().replace("_", "").rstrip("s")
