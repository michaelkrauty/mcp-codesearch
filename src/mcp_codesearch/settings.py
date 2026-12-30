"""Settings, read from the environment when they are needed."""

from __future__ import annotations

import os
from pathlib import Path

from mcp_codesearch.errors import CodesearchError


def cache_dir() -> Path:
    """Where the indexes are: ``CODESEARCH_CACHE_DIR``, or a place in the user's cache."""
    if given := os.environ.get("CODESEARCH_CACHE_DIR"):
        return Path(given).expanduser().absolute()
    return Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "codesearch"


def max_file_bytes() -> int:
    """Larger files hold data or generated code, and are left out."""
    given = os.environ.get("CODESEARCH_MAX_FILE_SIZE_KB") or "1000"
    try:
        return int(float(given) * 1000)
    except (OverflowError, ValueError):
        message = f"CODESEARCH_MAX_FILE_SIZE_KB must be a number, not {given!r}"
        raise CodesearchError(message) from None
