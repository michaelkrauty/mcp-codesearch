"""Entry point for the mcp-codesearch MCP server."""

import sys

HELP_TEXT = """
mcp-codesearch - Semantic Code Search MCP Server

USAGE:
    mcp-codesearch          Start the MCP server (stdio transport)
    mcp-codesearch --help   Show this help message

    The same search is available from the command line: run `codesearch --help`.

DESCRIPTION:
    MCP server providing semantic code search using hybrid vectors
    (dense embeddings + sparse TF-IDF). Integrates with Claude Code
    and other MCP clients.

MCP TOOLS PROVIDED:
    code_search        Search by meaning, across codebases, or in changed files
    find_similar       Find code similar to a snippet
    find_references    Find references to a symbol
    index_codebase     Update, rebuild, preview, or repair vocabulary
    index_status       Check indexing status
    manage_collections List, delete, clean up, or retire collections

SEARCH SYNTAX:
    function:name    Search for function by name
    class:name       Search for class by name
    path:prefix      Filter results to path prefix
    -path:exclude    Exclude paths containing string

EXAMPLES:
    # Add to Claude Code MCP config:
    claude mcp add codesearch -- mcp-codesearch

    # Search queries (via MCP):
    code_search("error handling", path=".")
    code_search("function:process_data", path=".", mode="chunk")

CONFIGURATION (environment variables):
    VECTOR_QDRANT_URL      Qdrant server URL (default: http://localhost:6333)
    VECTOR_EMBEDDING_URL   Embeddings API URL (default: http://localhost:8080)
    VECTOR_EMBEDDING_MODEL Embedding model name (required)
    VECTOR_EMBEDDING_DIM   Embedding dimensions (required)

For more information, see the project README.
"""


def main() -> None:
    """Run the MCP server or show help."""
    if "--help" in sys.argv or "-h" in sys.argv:
        print(HELP_TEXT)
        sys.exit(0)

    try:
        from mcp_codesearch.server import main as server_main  # noqa: PLC0415
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] != "mcp":
            raise
        print(
            "mcp-codesearch: the MCP server needs the 'mcp' package; "
            "install it with: pip install mcp",
            file=sys.stderr,
        )
        sys.exit(2)
    server_main()


if __name__ == "__main__":
    main()
