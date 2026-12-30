"""Put the pieces of code that match a query in order.

This follows semble (https://github.com/MinishLab/semble, MIT license): the orders by
keywords and by meaning are combined, and then what is known about source code decides:
the names of definitions and files, and that tests and examples matter less.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import NamedTuple

from mcp_codesearch.index.languages import DATA, PROSE, language_of
from mcp_codesearch.index.words import query_words, split
from mcp_codesearch.search.syntax import qualified

_NAME = re.compile(
    r"[^\W\d]\w*(?:(?:::|\\|->|\.)[^\W\d]\w*)+"  # Foo::bar, foo.bar
    r"|_\w*|[^\W\d]\w*[A-Z_]\w*|[A-Z]\w*"  # _foo, fooBar, foo_bar, Foo, but not foo
)
_NAME_IN_TEXT = re.compile(r"\b(?:[A-Z][a-z]\w*[A-Z]\w*|[a-z]\w*[A-Z]\w+)\b")

_TEST_WORDS = frozenset("spec specs test testing tests".split())
_ASIDE = frozenset(
    "bench benches benchmark benchmarks _compat compat doc_src docs_src _example _examples "
    "example examples generated legacy third-party third_party thirdparty vendor vendored".split()
)
_GENERATED = re.compile(r"(?:_pb2|\.(?:designer|g|gen|generated|pb))\.\w+$", re.IGNORECASE)
_REEXPORTS = frozenset(("__init__.py", "package-info.java"))


class Candidate(NamedTuple):
    """A piece of code that could be shown."""

    id: int
    file: int
    path: str
    first: int
    last: int
    is_test: bool


def is_name(query: str) -> bool:
    """Whether a query is a name and nothing else, such as ``fooBar`` or ``Foo::bar``."""
    return _NAME.fullmatch(query.strip()) is not None


def names_in(query: str) -> tuple[list[str], float]:
    """The names of definitions that a query mentions, and how much that tells.

    A query can be a name and nothing else, or mention names that look like one.
    """
    if is_name(query):
        return [qualified(query)[1]], 1.0
    return list(dict.fromkeys(_NAME_IN_TEXT.findall(query))), 0.5


def order(
    query: str,
    by_words: Sequence[int],
    by_meaning: Sequence[int],
    definitions: Mapping[int, float],
    candidates: Mapping[int, Candidate],
) -> list[tuple[int, float]]:
    """Return the candidates with their scores, the best first.

    ``definitions`` tells how much it counts that something defines what the query names.
    """
    share = 0.3 if is_name(query) else 0.5
    scores: defaultdict[int, float] = defaultdict(float)
    for weight, ids in ((1 - share, by_words), (share, by_meaning)):
        for rank, chunk in enumerate(ids, 1):
            scores[chunk] += weight / (60 + rank)

    # The best hit in a file gains from the others in it.
    files: defaultdict[int, list[int]] = defaultdict(list)
    for chunk in scores:
        files[candidates[chunk].file].append(chunk)
    if scores:
        top = max(scores.values())
        sums = {file: sum(scores[chunk] for chunk in chunks) for file, chunks in files.items()}
        most = max(sums.values())
        for file, chunks in files.items():
            scores[max(chunks, key=scores.__getitem__)] += 0.3 * top * sums[file] / most

    top = max(scores.values(), default=1.0)
    if not is_name(query):
        wanted = [word for word in query_words(query) if len(word) > 2]
        for chunk in scores:
            scores[chunk] += top * _share_in_path(tuple(wanted), candidates[chunk].path)
    for chunk, strength in definitions.items():
        scores[chunk] += 3 * top * strength

    about_tests = not _TEST_WORDS.isdisjoint(query_words(query))
    for chunk in scores:
        candidate = candidates[chunk]
        scores[chunk] *= importance(candidate.path, candidate.is_test and not about_tests)

    # One file should not take all places.
    seen: defaultdict[int, int] = defaultdict(int)
    for chunk in sorted(scores, key=scores.__getitem__, reverse=True):
        file = candidates[chunk].file
        scores[chunk] *= 0.3 ** seen[file]
        seen[file] += 1
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


@lru_cache(maxsize=1000)
def _share_in_path(wanted: tuple[str, ...], path: str) -> float:
    """How many of the words are in the name of a file or its directory, at least as a part."""
    if not wanted:
        return 0.0
    *_, directory, name = f"/{path}".split("/")
    parts = {*split(name.rpartition(".")[0] or name), *split(directory)}
    matched = sum(
        any(
            word == part
            or (min(len(word), len(part)) > 2 and (word.startswith(part) or part.startswith(word)))
            for part in parts
        )
        for word in wanted
    )
    return matched / len(wanted)


@lru_cache(maxsize=1000)
def is_test(path: str) -> bool:
    """Whether a file has tests, by the words in its name and those of its directories."""
    return any(not _TEST_WORDS.isdisjoint(split(part)) for part in re.split(r"[/.]", path))


def importance(path: str, is_test: bool) -> float:
    """What a hit in a file counts, between 0 and 1."""
    *directories, name = path.split("/")
    importance = 0.3 if is_test else 1.0
    if not _ASIDE.isdisjoint(directories) or _GENERATED.search(name):
        importance *= 0.3
    if name in _REEXPORTS:
        importance *= 0.5
    if name.endswith(".d.ts"):
        importance *= 0.7
    if language_of(path) in PROSE | DATA:
        importance *= 0.5
    return importance
