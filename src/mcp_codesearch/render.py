"""Results as text for people and agents, and as JSON for programs."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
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
    hits = [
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
        }
        for hit in result.hits
    ]
    return dump({"results": hits, "truncated": result.more, "notes": result.notes})


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1)


def code(hits: Sequence[Hit], paint: Paint = plain) -> str:
    """Show the code of the first hits, and where the others are."""
    blocks = []
    left = _MOST_LINES
    for hit in hits:
        lines = [_heading(hit, paint)]
        text = hit.text.split("\n")
        left = left - len(text) if len(text) <= left else 0
        if left:
            width = len(str(hit.first + len(text) - 1))
            lines += [
                f"{paint(str(number).rjust(width), NUMBER)}  {printable(line)}".rstrip()
                for number, line in enumerate(text, hit.first)
            ]
            lines.append("")
        blocks.append("\n".join(lines))
    return "\n".join(blocks).rstrip("\n")


def _heading(hit: Hit, paint: Paint) -> str:
    where = paint(printable(f"{relative(hit.file)}:{hit.first}-{hit.last}"), PATH)
    return f"{where}  {hit.kind} {paint(printable(hit.name or ''), NAME)}" if hit.kind else where


def lines(hits: Sequence[Hit], paint: Paint = plain) -> str:
    """Show each hit in one line, with what it is a part of."""
    return "\n".join(
        f"{paint(printable(f'{relative(hit.file)}:{hit.first}'), PATH)}: "
        f"{printable(hit.text.strip())}" + (f"  [{printable(hit.name)}]" if hit.name else "")
        for hit in hits
    )


def files(hits: Sequence[Hit], paint: Paint = plain) -> str:
    """Show only which files the hits are in."""
    return "\n".join(paint(printable(relative(hit.file)), PATH) for hit in hits)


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
