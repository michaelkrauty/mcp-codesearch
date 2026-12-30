"""Words: what text and identifiers are made of, for matching and for telling the meaning."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

_WORD = re.compile(r"[^\W\d]\w*|\d+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOPWORDS = frozenset(
    "a an and are as at be by do does for from has have how if in is it not of on or the to was "
    "what when where which who why with".split()
)


def words(text: str) -> list[str]:
    """Every word, identifier and number of a text, in order and as it is written."""
    return _WORD.findall(text)


@lru_cache(maxsize=1 << 16)
def split(word: str) -> tuple[str, ...]:
    """An identifier in lower case and, if it has several, its parts: ``getURL``, get, url."""
    whole = word.lower()
    parts = _PART.findall(word) if word.isascii() else ()
    return (whole, *(part.lower() for part in parts)) if len(parts) > 1 else (whole,)


@lru_cache(maxsize=1 << 16)
def _joined(word: str) -> str:
    return " ".join(split(word))


def keywords(found: Iterable[str]) -> str:
    """The text to index for words: each in lower case, and the parts of identifiers."""
    return " ".join(map(_joined, found))


def query_words(text: str) -> list[str]:
    """The distinct words to look for, without stopwords unless there is nothing else."""
    found = list(dict.fromkeys(part for word in words(text) for part in split(word)))
    return [word for word in found if word not in STOPWORDS] or found
