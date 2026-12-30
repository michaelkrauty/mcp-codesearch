"""Words, and the vectors that tell what they mean."""

from __future__ import annotations

import pytest

from mcp_codesearch.index import model
from mcp_codesearch.index.words import keywords, query_words, words


def test_identifiers_are_split():
    assert words("getURL(x_1) != 3.14") == ["getURL", "x_1", "3", "14"]
    assert keywords(["getURLPath", "snake_case", "plain", "HTML", "été"]) == (
        "geturlpath get url path snake_case snake case plain html été"
    )


def test_query_words_leave_out_what_is_in_every_sentence():
    assert query_words("how is the parseConfig used") == ["parseconfig", "parse", "config", "used"]
    assert query_words("what is this") == ["this"]
    assert query_words("to be or not to be") == ["to", "be", "or", "not"]


def values(text: str) -> list[int]:
    return memoryview(model.embed(words(text)) or b"").cast("b").tolist()


def test_vectors_are_those_of_the_model():
    """Those of the pieces of a text added up, at a common length."""
    known = model._pieces()
    rows = [known[piece] for piece in ("read", "json")]
    total = [
        sum(model._table()[row * model.DIMENSIONS + i] - 128 for row in rows)
        for i in range(model.DIMENSIONS)
    ]
    length = sum(value * value for value in total) ** 0.5
    assert values("Read JSON") == [round(value * 256 / length) for value in total]
    assert values("read_json") == values("Read, JSON!") == values("RÉAD json")
    assert values("") == values("+-*/") == []


@pytest.mark.parametrize(
    ("query", "best"),
    [
        ("remove a file from disk", "os.unlink(path)  # delete"),
        ("http request timeout", "client.get(url, timeout=30)"),
        ("sort a list of numbers", "values.sort(key=int)"),
    ],
)
def test_closest_in_meaning(query, best):
    texts = [
        "os.unlink(path)  # delete",
        "client.get(url, timeout=30)",
        "values.sort(key=int)",
        "font.render(glyph, color)",
    ]
    vectors = [(i, model.embed(words(text)) or b"") for i, text in enumerate(texts)]
    ranked = model.closest(model.embed(words(query)) or b"", vectors)
    assert texts[ranked[0][0]] == best
    (_, same), *_ = model.closest(vectors[0][1], vectors)
    assert same == pytest.approx(1, abs=0.02)
