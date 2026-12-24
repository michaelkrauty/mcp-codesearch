"""Error handling wrapper for MCP tool entry points."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Any

from vector_core.cli_utils import make_error_payload

from mcp_codesearch.ops._common import as_op_error
from mcp_codesearch.ops.models import OpError

logger = logging.getLogger(__name__)


def tool_error_handler[**P](
    fn: Callable[P, Awaitable[str]],
) -> Callable[P, Awaitable[str | dict[str, Any]]]:
    """Return the failure of a tool as ``{"error": {"code", "message"}}``.

    Place it below ``wrap_mcp_error_envelope``, which marks such a result as an
    error for the client. MCPServer would otherwise report an exception as
    ``"Error executing tool X: {e}"``, without a code, and without any detail for
    the many network errors whose message is empty. It does not log them either, so
    the traceback of an unexpected one goes to stderr here.
    """

    @wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> str | dict[str, Any]:
        try:
            return await fn(*args, **kwargs)
        except Exception as e:
            if not isinstance(e, OpError):
                logger.exception(f"Tool {fn.__name__} raised {type(e).__name__}: {e!r}")
            error = as_op_error(e)
            return make_error_payload(error.code, error.mcp_message)

    return wrapper
