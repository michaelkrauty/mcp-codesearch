"""Tests for how failures of a tool, and of a command, are described."""

import logging

import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from vector_core import EmbeddingServiceError
from vector_core.errors import EmbeddingUnavailableError
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_codesearch.ops._common import as_op_error, describe_exception
from mcp_codesearch.ops.models import OpError
from mcp_codesearch.tools._errors import tool_error_handler


class TestToolErrorHandler:
    """MCPServer would report an exception as text, and drop one without a message."""

    async def test_passes_return_value_through_on_success(self):
        @tool_error_handler
        async def ok_tool(x: int) -> str:
            return f"result={x}"

        assert await ok_tool(7) == "result=7"

    async def test_operation_error_keeps_its_code_and_mcp_wording(self, caplog):
        @tool_error_handler
        async def failing_tool() -> str:
            raise OpError("run codesearch index", "index_error", mcp_message="call index_codebase")

        assert await failing_tool() == {
            "error": {"code": "index_error", "message": "call index_codebase"}
        }
        assert not caplog.records  # an expected failure needs no traceback

    async def test_unexpected_exception_is_logged_with_its_traceback(self, caplog):
        @tool_error_handler
        async def raising_tool() -> str:
            raise ValueError("something specific broke")

        with caplog.at_level(logging.ERROR, logger="mcp_codesearch.tools._errors"):
            result = await raising_tool()

        assert result == {
            "error": {"code": "internal_error", "message": "ValueError: something specific broke"}
        }
        (record,) = caplog.records
        assert "raising_tool" in record.message and record.exc_info

    async def test_exception_without_message_reports_its_type(self):
        """Bare TimeoutError() has str(e) == ''; must not reach the client empty."""

        @tool_error_handler
        async def timing_out_tool() -> str:
            raise TimeoutError

        assert (await timing_out_tool())["error"]["message"] == "TimeoutError"

    async def test_leaves_base_exceptions_alone(self):
        """KeyboardInterrupt / SystemExit must propagate unchanged."""

        @tool_error_handler
        async def cancellable_tool() -> str:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            await cancellable_tool()

    async def test_preserves_function_metadata(self):
        """functools.wraps means MCPServer's signature introspection keeps working."""

        @tool_error_handler
        async def documented_tool(x: int, y: str = "default") -> str:
            """Original docstring."""
            return f"{x}-{y}"

        assert documented_tool.__name__ == "documented_tool"
        assert documented_tool.__doc__ == "Original docstring."
        # __wrapped__ is set by functools.wraps so inspect.signature() can
        # follow through to the original.
        assert hasattr(documented_tool, "__wrapped__")


@pytest.mark.parametrize(
    ("error", "code", "text"),
    [
        (OpError("as it is", "conflict"), "conflict", "as it is"),
        (EmbeddingServiceError("bad model"), "embedding_service_error", "bad model"),
        (EmbeddingUnavailableError("http://e", 1.0), "embedding_service_error", "http://e"),
        (QdrantConnectionError("refused"), "qdrant_error", "VECTOR_QDRANT_URL"),
        (ResponseHandlingException(TimeoutError()), "qdrant_error", "TimeoutError"),
        (
            UnexpectedResponse(400, "Bad Request", b"no such vector", None),  # type: ignore[arg-type]
            "qdrant_error",
            "no such vector",
        ),
        (KeyError("x"), "internal_error", "KeyError"),
    ],
)
def test_failures_are_classified_by_what_failed(error, code, text):
    described = as_op_error(error)
    assert described.code == code
    assert text in described.message and text in described.mcp_message


class _Empty(Exception):
    def __str__(self) -> str:
        return ""


class TestDescribeException:
    def test_names_wrapped_cause_held_as_sole_argument(self):
        """The qdrant_client shape: an empty wrapper around an empty cause.

        ``ResponseHandlingException(ReadTimeout(''))`` stringifies to nothing at
        both levels, so naming only the outer type tells a caller that something
        failed but not that it timed out.
        """
        assert (
            describe_exception(ResponseHandlingException(TimeoutError()))
            == "ResponseHandlingException <- TimeoutError"
        )

    def test_names_explicitly_chained_cause(self):
        """``raise X from e`` states the cause deliberately; report it."""
        try:
            raise TimeoutError from ConnectionResetError()
        except TimeoutError as e:
            assert describe_exception(e) == "TimeoutError <- ConnectionResetError"

    def test_includes_cause_message_when_it_has_one(self):
        cause = ValueError("pool exhausted")
        assert describe_exception(_Empty(cause)) == "_Empty <- ValueError: pool exhausted"

    def test_a_message_needs_no_causes(self):
        try:
            raise ValueError("clear enough") from ConnectionResetError("detail")
        except ValueError as e:
            assert describe_exception(e) == "ValueError: clear enough"

    def test_non_exception_arguments_are_not_walked(self):
        """A plain argument is not a cause and must not be reported as one."""
        assert describe_exception(_Empty("some detail", 42)) == "_Empty"

    def test_suppressed_context_is_not_reported(self):
        """``raise ... from None`` states that the context is not the cause."""
        try:
            try:
                raise ConnectionResetError("inner detail")
            except ConnectionResetError:
                raise TimeoutError from None
        except TimeoutError as e:
            assert describe_exception(e) == "TimeoutError"

    def test_cause_whose_str_raises_does_not_replace_the_error(self):
        """Describing a failure must not itself fail."""

        class Exploding(Exception):
            def __str__(self) -> str:
                raise LookupError("stringification failed")

        try:
            raise TimeoutError from Exploding()
        except TimeoutError as e:
            assert describe_exception(e) == "TimeoutError <- Exploding"

    def test_self_referential_chain_terminates(self):
        """A cycle in the chain must not hang the error path."""
        first, second = TimeoutError(), ConnectionError()
        first.__cause__, second.__cause__ = second, first
        assert describe_exception(first) == "TimeoutError <- ConnectionError"
