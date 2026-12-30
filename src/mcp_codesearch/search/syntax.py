"""The syntax of queries: words, phrases in double quotes, and filters such as ``path:src``."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from fnmatch import fnmatchcase
from typing import NamedTuple

# The kinds of definitions that ``fn:`` and ``class:`` look for.
KINDS = {
    "function": frozenset("event function macro property".split()),
    "class": frozenset("class enum impl interface module struct type".split()),
}
_SCOPES = {
    **dict.fromkeys("function method".split(), "function"),
    **dict.fromkeys("class struct enum interface type module".split(), "class"),
    "test": "test",
    "impl": "impl",
}

# A filter or not, and a value in quotes or up to the next space.
_TOKEN = re.compile(r'(?:(-?[a-z]+):)?(?:"((?:[^"\\]|\\.)*)"(?!\S)|((?!:)\S+))|\S+', re.IGNORECASE)
_QUALIFIER = re.compile(r"::|\\|->|\.")


class Query(NamedTuple):
    """What to look for. Empty parts make no difference.

    With a text, phrases tell what to show first, and without one, what every hit has.
    """

    text: str = ""
    phrases: tuple[str, ...] = ()
    function: str = ""
    type: str = ""
    scope: str = ""
    path: str = ""
    file: str = ""
    excluded: tuple[str, ...] = ()


def parse(query: str) -> Query:
    """Take the filters and the phrases out of a query. All of what is left is text."""
    text: list[str] = []
    phrases: list[str] = []
    excluded: list[str] = []
    found: dict[str, str] = {}
    for match in _TOKEN.finditer(query):
        name, quoted, bare = match.groups()
        value = re.sub(r'\\"', '"', quoted) if quoted is not None else bare or ""
        name = (name or "").lower()
        if name in ("fn", "function", "def", "method") and value:
            found["function"] = value
        elif name in ("class", "cls", "type", "struct") and value:
            found["type"] = value
        elif name in ("path", "file") and value:
            found[name] = value
        elif name == "-path" and value:
            excluded.append(value)
        elif name == "scope" and value.lower() in _SCOPES:
            found["scope"] = _SCOPES[value.lower()]
        elif name or quoted is None:
            text.append(match[0])
        elif value.strip():
            phrases.append(value)
    return Query(" ".join(text), tuple(phrases), excluded=tuple(excluded), **found)


def qualified(name: str) -> tuple[str, str]:
    """Take ``foo::Bar::baz`` or ``foo.Bar.baz`` apart into ``foo.Bar`` and ``baz``."""
    *before, last = _QUALIFIER.split(name.strip())
    return (".".join(before), last) if last else ("", name.strip())


def path_filter(query: Query, parts: Collection[str] = ("",)) -> Callable[[str], bool] | None:
    """A test for all that a query says about paths, or None if it says nothing.

    - ``parts`` are directories and files, of which one is enough: ``src`` admits
      ``src/a.py``, but not ``srcs/b.py``, and an empty one admits all
    - ``path:X`` and ``-path:X`` look for X anywhere, but if it has a slash, only from the
      start of a name: ``path:code`` admits ``src/codes/a.py``, and ``path:app/mod`` admits
      ``src/app/model/b.py``, but not ``src/myapp/model/b.py``
    - ``file:X`` is a pattern for the file name, in any case
    """

    def contains(path: str, part: str) -> bool:
        return (f"/{part.lstrip('/')}" if "/" in part else part) in f"/{path}"

    tests: list[Callable[[str], bool]] = []
    if "" not in parts:
        tests.append(lambda path: any(f"{path}/".startswith(f"{part}/") for part in parts))
    if query.path:
        tests.append(lambda path: contains(path, query.path))
    if query.excluded:
        tests.append(lambda path: not any(contains(path, part) for part in query.excluded))
    if query.file:
        pattern = query.file.lower()
        tests.append(lambda path: fnmatchcase(path.rpartition("/")[2].lower(), pattern))
    return (lambda path: all(test(path) for test in tests)) if tests else None
