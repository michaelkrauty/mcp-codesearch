"""The MCP server: searches as tools for agents."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import sys
from collections.abc import Callable
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, TextContent, ToolAnnotations
from pydantic import ValidationError

from mcp_codesearch import __version__, ops, render
from mcp_codesearch.errors import CodesearchError

logger = logging.getLogger(__name__)

# They only update the index, which is a cache of the files that they read.
_READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def _failure(code: str, message: str) -> CallToolResult:
    """An error that clients recognize as one."""
    error = {"error": {"code": code, "message": message}}
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(error, ensure_ascii=False))],
        structured_content=error,
        is_error=True,
    )


class _Server(MCPServer[Any]):
    """Rejects calls that do not fit any tool in the same form as errors of the tools."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> CallToolResult | InputRequiredResult:
        tool = next((tool for tool in await self.list_tools() if tool.name == name), None)
        if tool is None:
            return _failure("invalid_input", f"unknown tool {name}")
        # The SDK drops arguments that it does not know, and with them what they ask for.
        parameters = tool.input_schema.get("properties", {})
        if unknown := sorted(arguments.keys() - parameters.keys()):
            known = ", ".join(parameters)
            return _failure(
                "invalid_input", f"unknown {', '.join(unknown)}; the parameters are {known}"
            )
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as e:
            cause = e.__cause__
            if isinstance(cause, CodesearchError):
                return _failure(cause.code, str(cause))
            if isinstance(cause, ValidationError):
                problems = (f"{'.'.join(map(str, p['loc']))}: {p['msg']}" for p in cause.errors())
                return _failure("invalid_input", "; ".join(problems))
            logger.error("Tool %s failed", name, exc_info=cause)
            return _failure("internal_error", f"{type(cause).__name__}: {cause}")


server = _Server(
    "codesearch",
    version=__version__,
    instructions="Use code_search to find code by what it does when you do not know the words "
    "that are in it, or to explore a codebase. For exact text, grep is as good.",
)

OutputFormat = Literal["text", "json"]


async def _answer(
    output_format: OutputFormat, layout: Callable[..., str], search: Callable[[], ops.Result]
) -> str:
    result = await asyncio.to_thread(search)
    if output_format == "json":
        return render.as_json(result)
    notes = "".join(f"\n\nNote: {note}" for note in result.notes)
    return (layout(result) + notes).lstrip("\n")


@server.tool(structured_output=False, annotations=_READ_ONLY)
async def code_search(
    query: str,
    path: str | list[str] | None = None,
    limit: int = 10,
    language: str | None = None,
    since: str | None = None,
    output_format: OutputFormat = "text",
) -> str:
    """Find code by what it does, by name or by exact text. The index updates itself.

    A query is a description, a name, or both. A name alone, such as WorkerPool.reset,
    shows its definition and where that is used. A query can contain fn:NAME and class:NAME
    for definitions, path:PART, -path:PART and file:GLOB for places, and scope:test or
    scope:impl. A query in double quotes finds exact text.

    path is a codebase or a part of one, or a list of them; the default is the Git
    repository of the current directory. language is a name or file extension, as python
    or ts. since limits the search to files changed since a revision (main, HEAD~10), a
    date (2026-12-01) or a time (3.days.ago).
    """
    search = functools.partial(
        ops.search,
        query,
        [path] if isinstance(path, str) else path or (),
        limit=_checked(limit),
        language=language,
        since=since,
    )
    return await _answer(output_format, render.code, search)


@server.tool(structured_output=False, annotations=_READ_ONLY)
async def find_similar(
    code: str,
    path: str | None = None,
    limit: int = 10,
    language: str | None = None,
    output_format: OutputFormat = "text",
) -> str:
    """Find code like a snippet, for example to reuse it or to fix the same bug elsewhere."""
    search = functools.partial(ops.similar, code, path, limit=_checked(limit), language=language)
    return await _answer(output_format, render.code, search)


@server.tool(structured_output=False, annotations=_READ_ONLY)
async def find_references(
    name: str,
    path: str | None = None,
    limit: int = 50,
    language: str | None = None,
    output_format: OutputFormat = "text",
) -> str:
    """Find all lines that mention a function, class or the like, and what they are part of."""
    search = functools.partial(ops.references, name, path, limit=_checked(limit), language=language)
    return await _answer(output_format, render.lines, search)


def _checked(limit: int) -> int:
    if limit < 1:
        raise CodesearchError("limit must be positive")
    return limit


def main() -> None:
    """Run the server on stdin and stdout."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(message)s")
    server.run(transport="stdio")
