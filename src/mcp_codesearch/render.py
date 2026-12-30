"""Results as text for people and agents, and as JSON for programs."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from itertools import chain
from typing import Any

from mcp_codesearch.ops import Result
from mcp_codesearch.search.engine import Hit

# How many lines of code to show. Further hits are only listed.
_MOST_LINES = 150

# Control characters except tab and newline, and those that change the direction of text.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")

Paint = Callable[[str, str], str]
PATH, NUMBER, NAME = "35", "32", "1"


def plain(text: str, style: str) -> str:  # noqa: ARG001
    return text


def colored(text: str, style: str) -> str:
    return f"\x1b[{style}m{text}\x1b[0m"


def printable(text: str) -> str:
    """A text without what could control a terminal."""
    return _CONTROLS.sub("", text)


def as_json(result: Result) -> str:
    """One object with everything there is to know about a result."""
    value = {"results": _plain(result.hits), "truncated": result.more, "notes": result.notes}
    if result.uses:
        value |= {"uses": _plain(result.uses.hits), "more_uses": result.uses.more}
    return dump(value)


def _plain(hits: Sequence[Hit]) -> list[dict[str, Any]]:
    return [
        {
            "file": hit.file,
            "path": hit.path,
            "start_line": hit.first,
            "end_line": hit.last,
            "language": hit.language,
            "kind": hit.kind,
            "name": hit.name,
            "score": round(hit.score, 4),
            "content": hit.text,
            **({"more_in_file": _plain(hit.more)} if hit.more else {}),
        }
        for hit in hits
    ]


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1)


def code(result: Result, paint: Paint = plain) -> str:
    """Show the code of the first hits, where the others are, and what uses a definition."""
    blocks = []
    left = _MOST_LINES
    for hit in chain.from_iterable((hit, *hit.more) for hit in result.hits):
        block = [_heading(hit, paint)]
        fits = len(hit.lines) <= left
        left = left - len(hit.lines) if fits else 0
        if fits:
            width = len(str(hit.last))
            block += [
                f"{paint(str(number).rjust(width), NUMBER)}  {printable(line)}".rstrip()
                for number, line in hit.lines
            ]
            if hit.lines and hit.lines[-1][0] < hit.last:
                block.append(f"{'':{width}}  ...")
            block.append("")
        blocks.append("\n".join(block))
    text = "\n".join(blocks).rstrip("\n")
    if result.uses:
        heading = "used here and elsewhere:" if result.uses.more else "used here:"
        text += f"\n\n{heading}\n{_lines(result.uses.hits, paint)}"
    return text


def _heading(hit: Hit, paint: Paint) -> str:
    where = paint(printable(f"{relative(hit.file)}:{hit.first}-{hit.last}"), PATH)
    return f"{where}  {hit.kind} {paint(printable(hit.name or ''), NAME)}" if hit.kind else where


def lines(result: Result, paint: Paint = plain) -> str:
    """Show each hit in one line, with what it is a part of."""
    return _lines(result.hits, paint)


def _lines(hits: Sequence[Hit], paint: Paint) -> str:
    return "\n".join(
        f"{paint(printable(f'{relative(hit.file)}:{hit.first}'), PATH)}: "
        f"{printable(hit.text.strip())}" + (f"  [{printable(hit.name)}]" if hit.name else "")
        for hit in hits
    )


def files(result: Result, paint: Paint = plain) -> str:
    """Show only which files the hits are in."""
    return "\n".join(paint(printable(relative(hit.file)), PATH) for hit in result.hits)


def relative(file: str) -> str:
    """A path from the current directory if it is in there, or else the whole path."""
    path = os.path.relpath(file)
    return file if path.startswith("..") else path


def size(count: int) -> str:
    """A number of bytes that is easy to read."""
    number = float(count)
    for unit in ("bytes", "KB", "MB"):
        if number < 1000:
            return f"{number:.0f} {unit}"
        number /= 1000
    return f"{number:.1f} GB"
