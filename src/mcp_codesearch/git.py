"""Files changed in a Git work tree."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from datetime import datetime

from mcp_codesearch.errors import CodesearchError

logger = logging.getLogger(__name__)

_RELATIVE_TIME = re.compile(r"\d+[. ](second|minute|hour|day|week|month|year)s?[. ]ago")


def _run(root: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    # Reading must not take the lock of a commit the user is making meanwhile.
    command = ["git", "--no-optional-locks", *args]
    try:
        return subprocess.run(command, cwd=root, capture_output=True, timeout=30, check=False)
    except FileNotFoundError as e:
        raise CodesearchError("git is not installed or not on the PATH", "git_error") from e
    except subprocess.TimeoutExpired as e:
        raise CodesearchError(f"git {args[0]} timed out in {root}", "git_error") from e


def _paths(root: str, *args: str) -> set[str]:
    """Run a command that prints paths relative to ``root``.

    With ``-z``, Git ends each with NUL and prints it as it is. It would otherwise
    quote names that are not ASCII, which then match nothing in the index. A name that
    cannot be decoded is left out, as it is never indexed. A repository inside this one
    is a single path.
    """
    result = _run(root, *args)
    if result.returncode:
        reason = os.fsdecode(result.stderr).strip().removeprefix("fatal: ")
        raise CodesearchError(f"{root}: {reason.partition('\n')[0]}", "git_error")
    paths = set()
    for name in filter(None, result.stdout.split(b"\0")):
        try:
            paths.add(name.decode("utf-8").rstrip("/"))
        except UnicodeDecodeError:
            logger.debug("Ignoring the changed file %r, whose name is not valid UTF-8", name)
    return paths


def _time(since: str) -> str | None:
    """A time in a form that Git understands, or None if it is not one."""
    if _RELATIVE_TIME.fullmatch(since):
        return since
    try:
        # Git would complete a date without a time with the current one.
        return datetime.fromisoformat(since).isoformat()
    except ValueError:
        return None


def changed_files(root: str, since: str) -> set[str]:
    """List the files below ``root`` that changed since a revision or a time.

    They include uncommitted changes and untracked files, unless ignored. Changes
    since a revision are counted from where HEAD diverged from it, so commits that
    are only on the other branch do not appear. A submodule with changes is listed as such.
    """
    since = since.strip()
    changed = _paths(root, "ls-files", "--others", "--exclude-standard", "-z")
    diff = ("diff", "--relative", "--ignore-submodules=none", "--name-only", "-z")

    # A revision cannot start with a dash, but an option can.
    commit = "" if since.startswith("-") else f"{since}^{{commit}}"
    if commit and _run(root, "rev-parse", "--verify", "--quiet", commit).returncode == 0:
        base = _run(root, "merge-base", commit, "HEAD")
        if base.returncode:
            raise CodesearchError(f"{since!r} and HEAD have no common history", "invalid_input")
        return changed | _paths(root, *diff, base.stdout.decode().strip())

    if (time := _time(since)) is None:
        raise CodesearchError(
            f"unknown revision or time {since!r}. Give a commit, branch or tag (HEAD~10, main, "
            "@{u}), an ISO date (2026-12-01) or a relative time (3.days.ago).",
            "invalid_input",
        )
    committed = ("log", "--no-show-signature", f"--since={time}", *diff[1:], "--format=")
    return changed | _paths(root, *committed) | _paths(root, *diff, "HEAD")
