"""Semantic code search using Qdrant and OpenAI-compatible embeddings (CLI and MCP server)."""

__version__ = "1.12.0"


def main() -> None:
    """Run the MCP server."""
    from mcp_codesearch.server import main as _main  # noqa: PLC0415

    _main()


__all__ = ["main", "__version__"]
