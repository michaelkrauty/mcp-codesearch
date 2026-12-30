"""The error that users see."""

from __future__ import annotations


class CodesearchError(Exception):
    """A failure with a message for the user, and a code for programs.

    The codes are ``invalid_input``, ``conflict``, ``git_error``, ``index_error`` and
    ``internal_error``.
    """

    def __init__(self, message: str, code: str = "invalid_input") -> None:
        super().__init__(message)
        self.code = code
