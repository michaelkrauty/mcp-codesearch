"""Transport-neutral codesearch operations.

Each ``run_*`` coroutine validates its input, does the work, and returns a typed
result or raises :class:`~mcp_codesearch.ops.models.OpError`. Nothing here
formats output for a particular frontend or imports the MCP SDK: the ``codesearch``
CLI and the MCP tool wrappers both render these results themselves.
"""
