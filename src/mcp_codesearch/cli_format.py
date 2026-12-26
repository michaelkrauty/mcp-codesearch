"""Rendering for the ``codesearch`` CLI: human text, Markdown, and JSON.

Results go to stdout; status notes go to stderr so stdout stays parseable.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from vector_core.cli_utils import (
    emit_json,
    make_list_envelope,
    sanitize_terminal_text,
    warn_truncated,
)

from mcp_codesearch.ops.reports import code_fence, hit_fields

if TYPE_CHECKING:
    from mcp_codesearch.storage.qdrant import SearchResult

SNIPPET_LINES = 6
SUMMARY_CHARS = 160

_MAGENTA, _GREEN, _BOLD, _DIM = "35", "32", "1", "2"


@dataclass(frozen=True)
class Hit:
    """A search result together with the codebase root its path is relative to."""

    root: str
    result: SearchResult
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def file(self) -> str:
        return str(Path(self.root) / self.result.path)

    @property
    def display_path(self) -> str:
        """Path relative to the working directory when inside it, else absolute."""
        rel = os.path.relpath(self.file)
        return self.file if rel == ".." or rel.startswith(".." + os.sep) else rel

    def to_json(self) -> dict[str, Any]:
        return hit_fields(self.result, file=self.file, **self.extra)

    @property
    def relevance(self) -> str:
        """Local scores cannot be compared across codebases in a global ranking."""
        if "rank" in self.extra:
            return f"rank {self.extra['rank']}"
        return f"score {self.result.score:.2f}"


def use_color(no_color_flag: bool, stream: TextIO) -> bool:
    """Color only on a terminal, and never with ``--no-color`` or ``NO_COLOR`` set."""
    return not no_color_flag and not os.environ.get("NO_COLOR") and stream.isatty()


def one_line(text: str) -> str:
    """Collapse a multi-line message into a single line."""
    return " ".join(text.split())


class Printer:
    """Writes results to stdout and notes to stderr according to the output flags."""

    def __init__(
        self,
        *,
        fmt: str = "text",
        quiet: bool = False,
        color: bool = False,
        files_only: bool = False,
    ) -> None:
        self.fmt = fmt
        self.quiet = quiet
        self.color = color
        self.files_only = files_only

    @property
    def is_json(self) -> bool:
        return self.fmt == "json"

    def _paint(self, text: str, code: str) -> str:
        """Color a text, which must not bring escape sequences of its own."""
        text = sanitize_terminal_text(text)
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def note(self, message: str) -> None:
        if message and not self.quiet:
            print(f"Note: {sanitize_terminal_text(one_line(message))}", file=sys.stderr)

    def emit(self, payload: Any, render: Callable[[], str]) -> None:
        """Print ``payload`` (a dict or dataclass) as JSON, or the rendered text."""
        if not self.is_json:
            self.text(render())
        elif is_dataclass(payload) and not isinstance(payload, type):
            emit_json(asdict(payload))
        else:
            emit_json(payload)

    def text(self, text: str) -> None:
        if text:
            print(sanitize_terminal_text(text.rstrip("\n")))

    def found(
        self,
        hits: Sequence[Hit],
        *,
        truncated: bool,
        notes: Sequence[str],
        render: Callable[[], None] | None = None,
        **details: Any,
    ) -> None:
        """Print the hits of a search and the notes on them.

        ``render`` replaces the plain list of hits, and ``details`` are further
        fields of the JSON object.
        """
        for note in notes:
            self.note(note)
        if self.is_json:
            results = [hit.to_json() for hit in hits]
            emit_json(
                make_list_envelope(results, truncated=truncated, notes=list(notes), **details)
            )
        elif render:
            render()
        else:
            self.hits(hits)
        if truncated and not self.quiet:
            warn_truncated(len(hits), hint="use -n for more")

    def heading(self, text: str) -> None:
        """Section title for grouped multi-codebase output (not in ``--files`` mode)."""
        if self.files_only:
            return
        if self.fmt == "markdown":
            print(f"## {sanitize_terminal_text(text)}\n")
        else:
            print(self._paint(f"==> {text} <==", _BOLD) + "\n")

    def hits(self, hits: Sequence[Hit]) -> None:
        """Render hits as file paths, Markdown, or terminal text."""
        if self.files_only:
            for path in dict.fromkeys(hit.display_path for hit in hits):
                print(sanitize_terminal_text(path))
            return
        render = self._markdown if self.fmt == "markdown" else self._text
        for hit in hits:
            print(render(hit) + "\n")

    def _text(self, hit: Hit) -> str:
        r = hit.result
        score = self._paint(f"({hit.relevance})", _DIM)
        if r.point_type == "file":
            size = f", {r.line_count} lines" if r.line_count is not None else ""
            path = self._paint(hit.display_path, _MAGENTA)
            lines = [f"{path}  [file: {r.language}{size}]  {score}"]
            if r.summary:
                summary = sanitize_terminal_text(one_line(r.summary)[:SUMMARY_CHARS])
                lines.append(f"    {summary}")
            return "\n".join(lines)

        location = hit.display_path
        if r.start_line is not None:
            location += f":{r.start_line}-{r.end_line}"
        kind = f"{r.chunk_type or 'chunk'}: {r.name or 'unnamed'}"
        heading = f"{self._paint(location, _MAGENTA)}  [{self._paint(kind, _BOLD)}]  {score}"
        return "\n".join([heading, *self._snippet(r)])

    def _snippet(self, r: SearchResult) -> list[str]:
        # Only "\n" counts as a line here, as in the line numbers of the index.
        body = (r.content or "").rstrip().split("\n")
        if body == [""]:
            return []
        first = r.start_line or 1
        width = len(str(first + min(len(body), SNIPPET_LINES) - 1))
        lines = [
            f"  {self._paint(str(first + i).rjust(width), _GREEN)}  "
            f"{sanitize_terminal_text(line.rstrip())}"
            for i, line in enumerate(body[:SNIPPET_LINES])
        ]
        if len(body) > SNIPPET_LINES:
            lines.append(f"  {' ' * width}  ...")
        return lines

    @staticmethod
    def _markdown(hit: Hit) -> str:
        r = hit.result
        if r.point_type == "file":
            lines = [f"### `{hit.display_path}` ({r.language}, {hit.relevance})"]
            if r.summary:
                lines.append(f"> {one_line(r.summary)[:SUMMARY_CHARS]}")
        else:
            span = f":{r.start_line}-{r.end_line}" if r.start_line is not None else ""
            lines = [
                f"### `{hit.display_path}{span}` {r.chunk_type or 'chunk'} "
                f"`{r.name or 'unnamed'}` ({hit.relevance})"
            ]
            if r.content:
                lines.append(code_fence(r.content.rstrip(), r.language))
        return sanitize_terminal_text("\n".join(lines))
