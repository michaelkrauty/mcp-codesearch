"""Messages on stderr about what is done.

The module ``logging`` is not used, as to load it takes a quarter of the time of a search.
"""

from __future__ import annotations

import sys

verbose = False
quiet = False


def info(message: str) -> None:
    """Tell those who want to know everything."""
    if verbose:
        print(message, file=sys.stderr)


def warn(message: str) -> None:
    """Tell all but those who want to know nothing."""
    if not quiet:
        print(message, file=sys.stderr)
