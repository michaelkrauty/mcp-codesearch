"""The MCP server, called by a client."""

from __future__ import annotations

import json
import sys

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client

from mcp_codesearch import __version__, ops
from mcp_codesearch.server import server

TOOLS = ["code_search", "find_similar", "find_references"]


@pytest.fixture
def project(code):
    code.write("pool.py", "class Pool:\n    def reset(self):\n        self.jobs.clear()\n")
    code.write("main.py", "pool = Pool()\npool.reset()\n")
    return code


async def text(client: Client, tool: str, **arguments: object) -> str:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error and result.structured_content is None  # which would send it twice
    (block,) = result.content
    return block.text


async def test_searches(project):
    async with Client(server, cache=None) as client:
        found = await text(client, "code_search", query="Pool")
        assert found.startswith("pool.py:1-3  class Pool\n1  class Pool:\n")
        found = await text(client, "code_search", query="fn:reset", output_format="json")
        assert json.loads(found)["results"][0]["name"] == "Pool.reset"
        found = await text(
            client, "code_search", query="Pool.reset", path=["main.py", "pool.py"], limit=1
        )
        assert found == (
            "pool.py:2-3  function Pool.reset\n2      def reset(self):\n"
            "3          self.jobs.clear()\n\nused here:\nmain.py:2: pool.reset()"
        )
        found = await text(client, "find_references", name="reset")
        assert found == "pool.py:2: def reset(self):  [Pool.reset]\nmain.py:2: pool.reset()"
        found = await text(client, "find_similar", code="def reset(self): self.jobs.empty()")
        assert "pool.py:1-3  " in found
        assert await text(client, "code_search", query='"nowhere"') == "Note: nothing found"
        found = await text(client, "find_references", name="reset", limit=1)
        assert found.endswith("[Pool.reset]\n\nNote: these are only the first 1")


@pytest.mark.parametrize(
    ("tool", "arguments", "message"),
    [
        ("code_search", {"query": ""}, "the query is empty"),
        ("code_search", {"query": "x", "path": "gone"}, "path does not exist: gone"),
        ("code_search", {"query": "x", "limit": 0}, "limit must be positive"),
        ("code_search", {}, "query: Field required"),
        ("code_search", {"query": "x", "limit": "many"}, "limit: Input should be a valid integer"),
        ("code_search", {"query": "x", "outputFormat": "json"}, "unknown outputFormat; the param"),
        ("find_references", {"name": "+"}, "give the name of a function"),
        ("find_similar", {"code": ""}, "there is no code to compare with"),
        ("search", {"query": "x"}, "unknown tool search"),
    ],
)
async def test_wrong_calls(project, tool, arguments, message):
    async with Client(server, cache=None) as client:
        result = await client.call_tool(tool, arguments)
    assert result.is_error
    assert json.loads(result.content[0].text) == result.structured_content
    error = result.structured_content["error"]
    assert error["code"] == "invalid_input" and message in error["message"]


async def test_unexpected_failures(project, monkeypatch):
    monkeypatch.setattr(ops, "search", lambda *_, **__: 1 / 0)
    async with Client(server, cache=None) as client:
        result = await client.call_tool("code_search", {"query": "x"})
    assert result.is_error and result.structured_content == {
        "error": {"code": "internal_error", "message": "ZeroDivisionError: division by zero"}
    }


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_over_stdio(project, mode):
    command = StdioServerParameters(
        command=sys.executable, args=["-m", "mcp_codesearch"], cwd=project.root
    )
    async with Client(stdio_client(command), mode=mode, cache=None) as client:
        assert client.server_info is not None
        assert (client.server_info.name, client.server_info.version) == ("codesearch", __version__)
        tools = (await client.list_tools()).tools
        assert [tool.name for tool in tools] == TOOLS
        for tool in tools:
            assert tool.annotations is not None and tool.annotations.read_only_hint
            assert tool.output_schema is None
        assert (await text(client, "code_search", query="Pool")).startswith("pool.py:1-3  ")
