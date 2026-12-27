"""MCP adapters for similarity and reference search."""

from __future__ import annotations

from vector_core.mcp import wrap_mcp_error_envelope

from mcp_codesearch.app import READ_ONLY, mcp
from mcp_codesearch.ops import similar as ops
from mcp_codesearch.tools._errors import tool_error_handler
from mcp_codesearch.tools._format import OutputFormat, render_result


@mcp.tool(structured_output=False, annotations=READ_ONLY)
@wrap_mcp_error_envelope
@tool_error_handler
async def find_similar(
    code: str,
    path: str = ".",
    limit: int = 10,
    language: str | None = None,
    exclude_self: bool = True,
    output_format: OutputFormat = "text",
) -> str:
    """Find code like a snippet, which can be a whole file.

    Chunks that the snippet contains are left out unless exclude_self is false.
    language is a name or file extension: python or ts.
    """
    result = await ops.run_find_similar(
        code, path, limit=limit, language=language, exclude_self=exclude_self
    )
    return render_result(path, result, output_format)


@mcp.tool(structured_output=False, annotations=READ_ONLY)
@wrap_mcp_error_envelope
@tool_error_handler
async def find_references(
    symbol: str,
    path: str = ".",
    limit: int = 20,
    include_definition: bool = False,
    output_format: OutputFormat = "text",
) -> str:
    """Find indexed uses of a symbol, optionally including its definition."""
    result = await ops.run_find_references(
        symbol, path, limit=limit, include_definition=include_definition
    )
    return render_result(
        path,
        result,
        output_format,
        heading=f"Found {len(result.results)} reference(s) to {result.symbol!r}:",
        empty=f"No references found for {result.symbol!r}. Check the spelling, or use "
        "code_search for semantic matches.",
        symbol=result.symbol,
    )
