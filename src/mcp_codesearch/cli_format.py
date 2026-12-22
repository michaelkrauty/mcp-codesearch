"""Rendering for the ``codesearch`` CLI: human text, Markdown, and JSON.

Results go to stdout; status notes go to stderr so stdout stays parseable.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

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
        r = self.result
        return {
            "path": r.path,
            "file": self.file,
            "score": round(r.score, 4),
            "type": r.point_type,
            "language": r.language,
            "chunk_type": r.chunk_type,
            "name": r.name,
            "start_line": r.start_line,
            "end_line": r.end_line,
            "line_count": r.line_count,
            "summary": r.summary,
            "content": r.content,
            "degraded": r.degraded,
            **self.extra,
        }


def use_color(no_color_flag: bool, stream: TextIO) -> bool:
    """Color only on a terminal, and never with ``--no-color`` or ``NO_COLOR`` set."""
    return not no_color_flag and not os.environ.get("NO_COLOR") and stream.isatty()


def clean_text(text: str) -> str:
    """Replace lone surrogates (undecodable file names) so writing never fails."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return "".join("\ufffd" if "\ud800" <= ch <= "\udfff" else ch for ch in text)
    return text


def _finite(value: Any) -> Any:
    """Copy of a JSON-bound value with NaN and infinities replaced by ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value


def one_line(text: str) -> str:
    """Collapse a multi-line message into a single line for a stderr note."""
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
        out: TextIO | None = None,
        err: TextIO | None = None,
    ) -> None:
        self.fmt = fmt
        self.quiet = quiet
        self.color = color
        self.files_only = files_only
        self.out = out or sys.stdout
        self.err = err or sys.stderr

    @property
    def is_json(self) -> bool:
        return self.fmt == "json"

    def _paint(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def note(self, message: str) -> None:
        if message and not self.quiet:
            self.err.write(clean_text(f"codesearch: {one_line(message)}\n"))

    def json(self, payload: dict[str, Any]) -> None:
        text = json.dumps(
            _finite(payload), indent=2, ensure_ascii=False, allow_nan=False, default=str
        )
        self.out.write(clean_text(text) + "\n")

    def emit(self, payload: Any, render: Callable[[], str]) -> None:
        """Print ``payload`` (a dict or dataclass) as JSON, or the rendered text."""
        if not self.is_json:
            self.text(render())
        elif is_dataclass(payload) and not isinstance(payload, type):
            self.json(asdict(payload))
        else:
            self.json(payload)

    def text(self, text: str) -> None:
        if text:
            self.out.write(clean_text(text.rstrip("\n")) + "\n")

    def heading(self, text: str) -> None:
        """Section title for grouped multi-codebase output (not in ``--files`` mode)."""
        if self.files_only:
            return
        title = f"## {text}" if self.fmt == "markdown" else self._paint(f"==> {text} <==", _BOLD)
        self.out.write(clean_text(title) + "\n\n")

    def hits(self, hits: list[Hit]) -> None:
        """Render hits as file paths, Markdown, or terminal text."""
        if self.files_only:
            seen = dict.fromkeys(h.display_path for h in hits)
            self.out.writelines(clean_text(f"{path}\n") for path in seen)
            return
        render = self._markdown if self.fmt == "markdown" else self._text
        for hit in hits:
            self.out.write(clean_text(render(hit)) + "\n")

    def _text(self, hit: Hit) -> str:
        r = hit.result
        score = self._paint(f"(score {r.score:.2f})", _DIM)
        if r.point_type == "file":
            meta = ", ".join(
                [r.language] + ([f"{r.line_count} lines"] if r.line_count is not None else [])
            )
            lines = [f"{self._paint(hit.display_path, _MAGENTA)}  [file: {meta}]  {score}"]
            if r.summary:
                lines.append(f"    {one_line(r.summary)[:SUMMARY_CHARS]}")
            return "\n".join(lines) + "\n"

        location = hit.display_path
        if r.start_line is not None:
            location += f":{r.start_line}-{r.end_line}"
        kind = f"{r.chunk_type or 'chunk'}: {r.name or 'unnamed'}"
        lines = [f"{self._paint(location, _MAGENTA)}  [{self._paint(kind, _BOLD)}]  {score}"]
        lines.extend(self._snippet(r))
        return "\n".join(lines) + "\n"

    def _snippet(self, r: SearchResult) -> list[str]:
        body = (r.content or "").rstrip().splitlines()
        if not body:
            return []
        first = r.start_line or 1
        width = len(str(first + min(len(body), SNIPPET_LINES) - 1))
        lines = [
            f"  {self._paint(str(first + i).rjust(width), _GREEN)}  {line.rstrip()}"
            for i, line in enumerate(body[:SNIPPET_LINES])
        ]
        if len(body) > SNIPPET_LINES:
            lines.append(f"  {' ' * width}  ...")
        return lines

    @staticmethod
    def _markdown(hit: Hit) -> str:
        r = hit.result
        if r.point_type == "file":
            lines = [f"### `{hit.display_path}` ({r.language}, score {r.score:.2f})"]
            if r.summary:
                lines.append(f"> {one_line(r.summary)[:SUMMARY_CHARS]}")
            return "\n".join(lines) + "\n"
        span = f":{r.start_line}-{r.end_line}" if r.start_line is not None else ""
        lines = [
            f"### `{hit.display_path}{span}` {r.chunk_type or 'chunk'} "
            f"`{r.name or 'unnamed'}` (score {r.score:.2f})"
        ]
        if r.content:
            lines.append(f"```{r.language}\n{r.content.rstrip()}\n```")
        return "\n".join(lines) + "\n"
