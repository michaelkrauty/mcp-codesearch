"""MCPServer application instance for mcp-codesearch."""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult, ToolAnnotations
from pydantic import ValidationError
from vector_core.mcp import mcp_error_result

from mcp_codesearch import __version__
from mcp_codesearch.progress import ToolProgressMiddleware


class CodeSearchServer(MCPServer[Any]):
    """Rejects a call that does not fit any tool, in the same form as errors of the tools."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context[Any, Any] | None = None
    ) -> CallToolResult | InputRequiredResult:
        tool = next((tool for tool in await self.list_tools() if tool.name == name), None)
        if tool is None:
            return mcp_error_result("invalid_input", f"unknown tool {name}")

        # The SDK drops arguments it does not know. With dryRun instead of dry_run, a tool
        # would do what it was only asked to show.
        parameters = tool.input_schema.get("properties", {})
        if unknown := sorted(arguments.keys() - parameters.keys()):
            problem = f"unknown {', '.join(unknown)}; the parameters are {', '.join(parameters)}"
            return mcp_error_result("invalid_input", f"invalid arguments for {name}: {problem}")
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as e:
            if not isinstance(e.__cause__, ValidationError):
                return mcp_error_result("internal_error", str(e))
            problem = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in e.__cause__.errors()
            )
            return mcp_error_result("invalid_input", f"invalid arguments for {name}: {problem}")


mcp = CodeSearchServer(
    "codesearch",
    version=__version__,
    instructions=(
        "Use code_search for semantic/conceptual queries about what code does. "
        "More powerful than grep for understanding code behavior, finding "
        "implementations by concept, or exploring unfamiliar codebases."
    ),
    middleware=[ToolProgressMiddleware()],
)

# Searches may update the index, which is a cache of the source files they read.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
