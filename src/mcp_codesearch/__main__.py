"""Entry point for the mcp-codesearch MCP server."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from mcp_codesearch import __version__

HELP_TEXT = """\
tools:
  code_search         Search by meaning, across codebases, or in changed files
  find_similar        Find code similar to a snippet
  find_references     Find references to a symbol
  index_codebase      Update, rebuild, preview, or repair vocabulary
  index_status        Check indexing status
  manage_collections  List, delete, clean up, or retire collections

environment variables:
  VECTOR_QDRANT_URL       Qdrant server (default: http://localhost:6333)
  VECTOR_EMBEDDING_URL    OpenAI-compatible embeddings API (default: http://localhost:8080)
  VECTOR_EMBEDDING_MODEL  embedding model name (required, unless a profile sets it)
  VECTOR_EMBEDDING_DIM    embedding dimension (default: 0, ask the API)

The README describes further settings and embedding profiles.
"""


def main(argv: Sequence[str] | None = None) -> None:
    """Run the MCP server, unless the arguments ask for its version or help."""
    parser = argparse.ArgumentParser(
        prog="mcp-codesearch",
        description="Start the semantic code search MCP server on stdio. "
        "For the same search on the command line, run 'codesearch --help'.",
        epilog=HELP_TEXT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"mcp-codesearch {__version__}")
    parser.parse_args(argv)
    try:
        from mcp_codesearch.server import main as server_main  # noqa: PLC0415
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] != "mcp":
            raise
        parser.error("the MCP server needs the 'mcp' package; install it with: pip install mcp")
    server_main()


if __name__ == "__main__":
    main()
