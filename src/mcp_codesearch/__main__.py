"""``mcp-codesearch``, the same as ``codesearch mcp``."""

from __future__ import annotations

import sys

from mcp_codesearch.cli import main as command


def main() -> int:
    """Run the MCP server, unless the arguments ask for something else."""
    return command(sys.argv[1:] or ["mcp"])


if __name__ == "__main__":
    sys.exit(main())
