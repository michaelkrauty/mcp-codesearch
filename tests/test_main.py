"""Tests for the mcp-codesearch entry point."""

import subprocess
import sys
from unittest.mock import patch

import pytest

from mcp_codesearch import __version__
from mcp_codesearch.__main__ import HELP_TEXT, main
from mcp_codesearch.server import EXPECTED_TOOLS


@pytest.mark.parametrize(
    ("argv", "status", "text"),
    [
        (["--version"], 0, f"mcp-codesearch {__version__}\n"),
        (["--help"], 0, HELP_TEXT),
        (["-h"], 0, HELP_TEXT),
        (["--vers"], 2, ""),
        (["serve"], 2, ""),
    ],
)
def test_arguments_never_start_the_server(argv, status, text, capsys):
    with patch("mcp_codesearch.server.main") as server_main, pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == status
    assert text in capsys.readouterr().out
    server_main.assert_not_called()


def test_without_arguments_runs_the_server():
    with patch.object(sys, "argv", ["mcp-codesearch"]):
        with patch("mcp_codesearch.server.main") as server_main:
            main()
    server_main.assert_called_once_with()


def test_version_loads_neither_the_sdk_nor_a_backend():
    code = (
        "import sys\nfrom mcp_codesearch.__main__ import main\n"
        "try:\n    main(['--version'])\nexcept SystemExit:\n    pass\n"
        "print(sorted({'mcp', 'pydantic', 'qdrant_client', 'asyncio'} & set(sys.modules)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    ).stdout
    assert out.splitlines() == [f"mcp-codesearch {__version__}", "[]"]


def test_help_lists_every_tool():
    listing = HELP_TEXT.split("tools:\n", 1)[1].split("\n\n", 1)[0]
    assert {line.split()[0] for line in listing.splitlines()} == set(EXPECTED_TOOLS)


def test_help_does_not_require_the_embedding_dimension():
    (line,) = [line for line in HELP_TEXT.splitlines() if "VECTOR_EMBEDDING_DIM" in line]
    assert "default: 0" in line and "required" not in line
