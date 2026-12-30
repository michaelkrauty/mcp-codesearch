"""Meaning: a text as the mean of the vectors of its words.

The table is that of blink-code-16M-int8 (https://huggingface.co/minishlab/blink-code-16M-int8,
MIT license), a static embedding model for code, cut to the first 128 of its 256 dimensions,
which rank as well. It needs no inference, only the rows for the pieces of each word.
"""

from __future__ import annotations

import mmap
import re
import struct
import unicodedata
from array import array
from collections.abc import Iterable
from functools import cache, lru_cache
from math import sqrt, sumprod
from pathlib import Path

DIMENSIONS = 128
_DATA = Path(__file__).parent.parent / "data"
# All vectors have this length, so that their product tells how close they are.
_LENGTH = 256
_IDEOGRAPH = re.compile("([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])")


@cache
def _pieces() -> dict[str, int]:
    lines = (_DATA / "pieces.txt").read_text(encoding="utf-8").split("\n")
    return {piece: row for row, piece in enumerate(lines)}


@cache
def _table() -> mmap.mmap:
    """The vectors, as unsigned bytes that are 128 too high."""
    with (_DATA / "vectors.u8").open("rb") as file:
        return mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)


def _rows(word: str) -> list[int]:
    """The rows of the longest known pieces of a word, or none if it has an unknown one.

    This is the tokenizer of BERT, which ignores case and accents.
    """
    known = _pieces()
    rows = []
    start = 0
    while start < len(word):
        prefix = "##" if start else ""
        for end in range(len(word), start, -1):
            row = known.get(prefix + word[start:end])
            if row is not None:
                break
        else:
            return []
        rows.append(row)
        start = end
    return rows


@lru_cache(maxsize=1 << 15)
def _sum(part: str) -> int:
    """The sum of the vectors of a word, as a number with 32 bits for each dimension.

    To add such numbers is to add all dimensions at once. Behind the last one, they have
    the count of vectors, by which 128 is too much in each.
    """
    total = 0
    for row in _rows(part[:100]):
        lanes = bytearray(4 * DIMENSIONS + 4)
        lanes[: 4 * DIMENSIONS : 4] = _table()[row * DIMENSIONS : (row + 1) * DIMENSIONS]
        lanes[4 * DIMENSIONS] = 1
        total += int.from_bytes(lanes, "little")
    return total


@lru_cache(maxsize=1 << 15)
def _identifier(word: str) -> int:
    """The same for the parts between underscores, without case and accents."""
    word = word.lower()
    if not word.isascii():
        decomposed = unicodedata.normalize("NFD", word)
        word = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
        word = _IDEOGRAPH.sub(r"_\1_", word)
    return sum(map(_sum, word.split("_")))


def embed(words: Iterable[str]) -> bytes | None:
    """The vector of a text by its words, or None if the model knows none of them."""
    total = sum(map(_identifier, words))
    if not total:
        return None
    *values, count = struct.unpack(
        f"<{DIMENSIONS + 1}I", total.to_bytes(4 * DIMENSIONS + 4, "little")
    )
    vector = [value - 128 * count for value in values]
    scale = _LENGTH / (sqrt(sumprod(vector, vector)) or 1)
    return array("b", [max(-127, min(127, round(value * scale))) for value in vector]).tobytes()


def closest(vector: bytes, others: Iterable[tuple[int, bytes]]) -> list[tuple[int, float]]:
    """The numbers of other vectors with their cosines, the closest first."""
    values = memoryview(vector).cast("b").tolist()
    near = [
        (number, sumprod(values, memoryview(other).cast("b")) / _LENGTH**2)
        for number, other in others
    ]
    return sorted(near, key=lambda item: item[1], reverse=True)
