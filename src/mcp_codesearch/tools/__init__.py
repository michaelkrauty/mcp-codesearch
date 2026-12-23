"""Import the MCP adapters to register their tools."""

# Import all tool modules to register their tools with mcp
from mcp_codesearch.tools import collections, indexing, search, similar

__all__ = [
    "search",
    "similar",
    "indexing",
    "collections",
]
