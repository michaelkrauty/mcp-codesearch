from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server import MCPServer
from mcp.types import TextContent
from vector_core.mcp import verify_tools_registered

from mcp_codesearch import __version__
from mcp_codesearch.progress import ToolProgressMiddleware
from mcp_codesearch.server import EXPECTED_TOOLS, mcp

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {
    "code_search",
    "find_similar",
    "find_references",
    "index_codebase",
    "index_status",
    "manage_collections",
}


async def assert_safe_tool_dispatch(client: Client) -> None:
    """Bad input has the same form whether the tool or already the server rejects it."""
    for tool, arguments, text in (
        ("code_search", {"query": ""}, "query cannot be empty"),
        ("code_search", {}, "invalid arguments for code_search: query: Field required"),
        ("code_search", {"query": "x", "mode": "all"}, "mode: Input should be 'file', 'chunk' or"),
        ("code_search", {"limit": "many"}, "query: Field required; limit: Input should be a valid"),
        ("code_search", {"query": "x", "pathPrefix": "src"}, "unknown pathPrefix; the parameters"),
        ("search", {"query": "x"}, "unknown tool search"),
    ):
        result = await client.call_tool(tool, arguments)

        assert result.is_error
        assert isinstance(result.content[0], TextContent)
        assert json.loads(result.content[0].text) == result.structured_content
        error = result.structured_content["error"]
        assert error["code"] == "invalid_input" and text in error["message"]


def test_server_uses_public_sdk_v2_metadata() -> None:
    assert isinstance(mcp, MCPServer)
    assert mcp.name == "codesearch"
    assert mcp.version == __version__
    assert len(EXPECTED_TOOLS) == len(TOOLS) and set(EXPECTED_TOOLS) == TOOLS


def _schema_titles(schema: object, *, properties: bool = False) -> list[str]:
    """Titles anywhere in a JSON schema, except for a property of that name."""
    if isinstance(schema, list):
        return [title for item in schema for title in _schema_titles(item)]
    if not isinstance(schema, dict):
        return []
    found = [str(schema["title"])] if "title" in schema and not properties else []
    for key, value in schema.items():
        found += _schema_titles(value, properties=key == "properties" and not properties)
    return found


@pytest.mark.asyncio
async def test_registered_tools_are_described_accurately_and_briefly() -> None:
    verify_tools_registered(mcp, EXPECTED_TOOLS, "mcp-codesearch")
    async with Client(mcp, cache=None) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert set(tools) == TOOLS

    hints = {name: tool.annotations for name, tool in tools.items()}
    read_only = {"code_search", "find_similar", "find_references", "index_status"}
    assert {name for name, hint in hints.items() if hint.read_only_hint} == read_only
    assert {name for name, hint in hints.items() if hint.destructive_hint} == {"manage_collections"}
    assert hints["index_codebase"].destructive_hint is False  # it only replaces derived data
    assert not any(hint.open_world_hint for hint in hints.values())

    for tool in tools.values():
        # An output schema makes the server send every result twice.
        assert tool.output_schema is None
        assert _schema_titles(tool.input_schema) == []
    for syntax in ("fn:", "file:", "scope:", "HEAD~10", "2026-12-01", "3.days.ago"):
        assert syntax in tools["code_search"].description


@pytest.mark.asyncio
async def test_results_are_sent_once_and_failures_marked(monkeypatch) -> None:
    found = AsyncMock(return_value=[])
    monkeypatch.setattr("mcp_codesearch.ops.collections.run_list_collections", found)
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool("manage_collections", {})
        assert not result.is_error and result.structured_content is None
        assert [block.text for block in result.content] == ["No codebases indexed yet."]

        found.side_effect = TimeoutError()
        result = await client.call_tool("manage_collections", {})
    assert result.is_error
    assert result.structured_content == {
        "error": {"code": "internal_error", "message": "TimeoutError"}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("index_codebase", {"path": "/repo", "dryRun": True}),
        ("index_codebase", {"path": "/repo", "force": True, "dry-run": True}),
        ("manage_collections", {"action": "delete", "path": "/repo", "dryRun": True}),
        ("manage_collections", {"action": "cleanup", "dry_run": False, "preview": True}),
    ],
)
async def test_misspelled_argument_does_not_run_the_tool(monkeypatch, tool, arguments) -> None:
    """The SDK ignores it, so the tool would do what it was only asked to show."""
    run = AsyncMock()
    for operation in (
        "indexing.run_index",
        "collections.run_delete_collection",
        "collections.run_cleanup_orphans",
    ):
        monkeypatch.setattr(f"mcp_codesearch.ops.{operation}", run)
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error and not run.called
    error = result.structured_content["error"]
    assert error["code"] == "invalid_input"
    assert f"unknown {list(arguments)[-1]}; the parameters are " in error["message"]
    assert "dry_run" in error["message"]


@pytest.mark.asyncio
async def test_failure_of_the_server_itself_is_marked(monkeypatch) -> None:
    """A tool returns its own errors, but the SDK still has to convert the result."""
    monkeypatch.setattr(
        "mcp.server.mcpserver.utilities.func_metadata.FuncMetadata.convert_result",
        MagicMock(side_effect=TypeError("cannot convert")),
    )
    async with Client(mcp, cache=None) as client:
        result = await client.call_tool("code_search", {"query": ""})
    assert result.is_error
    error = result.structured_content["error"]
    assert error["code"] == "internal_error" and "cannot convert" in error["message"]


def test_progress_middleware_rejects_nonpositive_interval() -> None:
    with pytest.raises(ValueError, match="interval_seconds must be positive"):
        ToolProgressMiddleware(interval_seconds=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_long_tool_emits_progress_over_stdio(mode: str) -> None:
    progress: list[tuple[float, float | None, str | None]] = []

    async def capture_progress(
        current: float,
        total: float | None,
        message: str | None,
    ) -> None:
        progress.append((current, total, message))

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "tests" / "fixtures" / "progress_server.py")],
        cwd=ROOT,
    )
    async with Client(stdio_client(params), mode=mode, cache=None) as client:
        result = await client.call_tool(
            "slow_tool",
            progress_callback=capture_progress,
        )

    assert not result.is_error
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "complete"
    assert progress
    assert all(total is None for _current, total, _message in progress)
    assert all(message == "slow_tool is still running" for _current, _total, message in progress)


@pytest.mark.asyncio
async def test_progress_repeats_until_tool_completion() -> None:
    server = MCPServer(
        "progress-repeat-test",
        middleware=[ToolProgressMiddleware(interval_seconds=0.01)],
    )
    release = asyncio.Event()

    @server.tool()
    async def wait_for_progress() -> str:
        await release.wait()
        return "complete"

    progress: list[tuple[float, float | None, str | None]] = []

    async def capture_progress(
        current: float,
        total: float | None,
        message: str | None,
    ) -> None:
        progress.append((current, total, message))
        if len(progress) == 3:
            release.set()

    async with Client(server, cache=None) as client:
        async with asyncio.timeout(1.0):
            result = await client.call_tool(
                "wait_for_progress",
                progress_callback=capture_progress,
            )

    assert not result.is_error
    assert len(progress) == 3
    assert [current for current, _total, _message in progress] == sorted(
        current for current, _total, _message in progress
    )
    assert all(total is None for _current, total, _message in progress)
    assert all(
        message == "wait_for_progress is still running" for _current, _total, message in progress
    )


@pytest.mark.asyncio
async def test_server_supports_modern_and_legacy_protocols() -> None:
    async with Client(mcp, cache=None) as modern:
        assert modern.protocol_version == "2026-07-28"
        assert modern.server_info is not None
        assert modern.server_info.name == "codesearch"
        assert modern.server_info.version == __version__

        first = await modern.list_tools()
        second = await modern.list_tools()
        tool_names = [tool.name for tool in first.tools]

        assert tool_names == [tool.name for tool in second.tools] == EXPECTED_TOOLS
        assert first.result_type == "complete"
        assert first.ttl_ms == 0
        assert first.cache_scope == "private"
        assert first.meta == {
            "io.modelcontextprotocol/serverInfo": {
                "name": "codesearch",
                "version": __version__,
            }
        }
        await assert_safe_tool_dispatch(modern)

    async with Client(mcp, mode="legacy", cache=None) as legacy:
        assert legacy.protocol_version == "2025-11-25"
        assert legacy.server_info is not None
        assert legacy.server_info.name == "codesearch"
        assert legacy.server_info.version == __version__
        assert [tool.name for tool in (await legacy.list_tools()).tools] == EXPECTED_TOOLS
        await assert_safe_tool_dispatch(legacy)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_protocol"),
    [("auto", "2026-07-28"), ("legacy", "2025-11-25")],
)
async def test_stdio_entrypoint_supports_modern_and_legacy_wire_protocols(
    mode: str,
    expected_protocol: str,
) -> None:
    params = StdioServerParameters(
        command=str(Path(sys.executable).with_name("mcp-codesearch")),
        cwd=ROOT,
    )

    async with Client(stdio_client(params), mode=mode, cache=None) as client:
        assert client.protocol_version == expected_protocol
        assert client.server_info is not None
        assert client.server_info.name == "codesearch"
        assert client.server_info.version == __version__
        assert [tool.name for tool in (await client.list_tools()).tools] == EXPECTED_TOOLS
        await assert_safe_tool_dispatch(client)
