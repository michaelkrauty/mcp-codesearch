"""Similarity and reference search operations.

Tools:
- find_similar: Find code similar to a provided snippet
- find_references: Find all usages of a symbol

Thin MCP wrappers over :mod:`mcp_codesearch.ops.similar`; output text is unchanged.
"""

from __future__ import annotations

import logging
from typing import Literal

from mcp_codesearch.app import mcp
from mcp_codesearch.helpers import auto_index, brief_index_message
from mcp_codesearch.ops import similar as ops
from mcp_codesearch.ops._common import Deps
from mcp_codesearch.ops.models import OpError
from mcp_codesearch.search.query import format_results
from mcp_codesearch.singletons import (
    get_embedder,
    get_global_vocab,
    get_indexing_service,
    get_storage,
)
from mcp_codesearch.tools._errors import tool_error_handler

logger = logging.getLogger(__name__)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_storage=get_storage,
        get_embedder=get_embedder,
        get_global_vocab=get_global_vocab,
        get_indexing_service=get_indexing_service,
        auto_index=auto_index,
    )


@mcp.tool()
@tool_error_handler
async def find_similar(
    code: str,
    path: str = ".",
    limit: int = 10,
    language: str | None = None,
    exclude_self: bool = True,
    output_format: Literal["text", "json", "markdown"] = "text",
) -> str:
    """
    Find code similar to the provided snippet.

    Args:
        code: Code snippet to find similar code for
        path: Root path of codebase to search (defaults to current directory)
        limit: Max results to return (default 10)
        language: Filter by language (python, typescript, etc.)
        exclude_self: If True, excludes exact matches of the input code (default True)
        output_format: Output format - "text" (default), "json", or "markdown"

    Returns:
        Similar code snippets ranked by similarity score
    """
    try:
        result = await ops.run_find_similar(
            code,
            path,
            limit=limit,
            language=language,
            exclude_self=exclude_self,
            deps=_deps(),
        )
    except OpError as e:
        return e.for_mcp()
    if result.fallback_warning:
        logger.warning("find_similar: %s", result.fallback_warning)
    return brief_index_message(result.index) + format_results(
        result.results, output_format=output_format
    )


@mcp.tool()
@tool_error_handler
async def find_references(
    symbol: str,
    path: str = ".",
    limit: int = 20,
    include_definition: bool = False,
    output_format: Literal["text", "json", "markdown"] = "text",
) -> str:
    """
    Find all usages/references of a symbol (function, class, variable).

    Args:
        symbol: Name of the function, class, or variable to find references for
        path: Root path of codebase to search (defaults to current directory)
        limit: Max results to return (default 20)
        include_definition: If True, includes the symbol's definition in results
        output_format: Output format - "text" (default), "json", or "markdown"

    Returns:
        List of code locations where the symbol is referenced
    """
    try:
        result = await ops.run_find_references(
            symbol, path, limit=limit, include_definition=include_definition, deps=_deps()
        )
    except OpError as e:
        return e.for_mcp()
    index_msg = brief_index_message(result.index)
    if not result.results:
        return (
            index_msg + f"No references found for '{result.symbol}'.\n\n"
            "Tip: Check the symbol name spelling, or try searching with "
            "code_search for semantic matches."
        )
    header = f"Found {len(result.results)} reference(s) to '{result.symbol}':\n\n"
    return index_msg + header + format_results(result.results, output_format=output_format)
