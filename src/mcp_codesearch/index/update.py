"""Bring the index of a codebase up to date with its files."""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import re
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain, islice
from pathlib import PurePosixPath
from typing import IO, NamedTuple, cast

from mcp_codesearch.index.files import Entry, list_files, read_source
from mcp_codesearch.index.languages import grammar_of, language_of
from mcp_codesearch.index.store import Chunk, Content, Definition, Store

logger = logging.getLogger(__name__)

# The source that one process reads in about a second. More of them are not worth it for less.
_SHARE = 2_000_000
_MOST_PROCESSES = 8
# Files stored at once, so that little is lost if the first run is interrupted.
_BATCH = 200
# Files that take long enough to say so.
_MANY = 1000


class Update(NamedTuple):
    """What has changed since the last time."""

    added: int = 0
    modified: int = 0
    deleted: int = 0
    seconds: float = 0.0


class Task(NamedTuple):
    """A file to read, and what the index knows about it."""

    path: str
    entry: Entry
    file: int | None = None
    digest: bytes | None = None


def pending(store: Store) -> tuple[list[Task], list[int]]:
    """The files to read, and the numbers of those that are gone."""
    known = store.known()
    tasks = []
    for path, entry in list_files(store.root).items():
        old = known.pop(path, None)
        if old is None:
            tasks.append(Task(path, entry))
        elif old.entry != entry or not entry.ctime:
            tasks.append(Task(path, entry, old.id, old.digest))
    return tasks, [old.id for old in known.values()]


def update(store: Store, *, wait: float) -> Update:
    """Read the files that have changed.

    Raises Busy if another process is at it for longer than ``wait`` seconds.
    """
    started = time.monotonic()
    if not any(pending(store)):
        return Update()
    modified = 0
    with store.locked(wait):
        tasks, gone = pending(store)  # Another process can have done some of it by now.
        if len(tasks) > _MANY:
            logger.warning("Indexing %d files in %s", len(tasks), store.root)
        with store.writing():
            for file in gone:
                store.remove(file)
        with _reading(store.root, tasks) as contents:
            for first in contents:
                with store.writing():
                    for task, content in chain([first], islice(contents, _BATCH)):
                        modified += _store(store, task, content)
        if len(tasks) > _BATCH:  # Closing does not do this, as it would be slow every time.
            store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    added = sum(task.file is None for task in tasks)
    return Update(added, modified, len(gone), time.monotonic() - started)


def _store(store: Store, task: Task, content: Content | None) -> bool:
    """Store what has been read, and tell whether it replaces something else."""
    if task.file is not None:
        if content is None:
            store.touch(task.file, task.entry)
            return False
        store.remove(task.file)
    content = content or Content()
    store.add(task.path, task.entry if content.is_final else Entry(0, 0), content)
    return task.file is not None


# --------------------------------------------------------------------------- #
# Reading files, in several processes if there is much to read
# --------------------------------------------------------------------------- #

_Contents = Iterator[tuple[Task, Content | None]]


@contextmanager
def _reading(root: str, tasks: list[Task]) -> Iterator[_Contents]:
    size = sum(task.entry.size for task in tasks)
    count = min(_MOST_PROCESSES, os.cpu_count() or 1, size // _SHARE + 1)
    if count == 1:
        yield ((task, read(root, task)) for task in tasks)
        return
    # The processes take turns, so files of a similar size should be next to each other.
    tasks.sort(key=lambda task: task.entry.size)
    # -P, as the current directory may hold modules that are not to be trusted. An interrupt
    # from the keyboard goes to this process alone, which ends the others.
    command = [sys.executable, "-P", "-m", __name__]
    processes = [
        subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, process_group=0)
        for _ in range(count)
    ]
    try:
        for i, process in enumerate(processes):
            assert process.stdin
            with process.stdin as stdin:
                pickle.dump((root, tasks[i::count]), stdin)
        yield (
            (task, pickle.load(cast(IO[bytes], processes[i % count].stdout)))
            for i, task in enumerate(tasks)
        )
    finally:
        for process in processes:
            process.kill()
            process.wait()


def _serve() -> None:
    """Answer each task that comes in on stdin with the content of the file on stdout."""
    os.nice(10)
    root, tasks = pickle.load(sys.stdin.buffer)
    for task in tasks:
        pickle.dump(read(root, task), sys.stdout.buffer, pickle.HIGHEST_PROTOCOL)
    sys.stdout.flush()


def read(root: str, task: Task) -> Content | None:
    """What the index is to hold about a file, or None if that is what it holds."""
    try:
        text = read_source(root, task.path)
    except OSError as e:
        logger.info("Cannot read %s: %s", task.path, e)
        return Content(is_final=False)
    if text is None:
        return Content() if task.digest else None
    source = text.encode()
    digest = hashlib.blake2b(source, digest_size=16).digest()
    if digest == task.digest:
        return None
    # Slow to load, and not needed as long as nothing has changed.
    from mcp_codesearch.index.model import embed  # noqa: PLC0415
    from mcp_codesearch.index.parse import parse  # noqa: PLC0415
    from mcp_codesearch.index.words import keywords, words  # noqa: PLC0415

    language = language_of(task.path) or ""
    spans, symbols = parse(source, language, grammar_of(task.path, language))
    path = PurePosixPath(task.path)
    names = [*words(path.stem) * 3, *words(" ".join(path.parts[-4:-1]))]
    newlines = [match.start() for match in re.finditer(b"\n", source)]

    def lines(start: int, end: int) -> tuple[int, int]:
        """The numbers of the first and the last line with anything in it."""
        part = source[start:end]
        start += len(part) - len(part.lstrip())
        end = start + len(part.strip())
        return bisect_left(newlines, start) + 1, bisect_left(newlines, end - 1) + 1

    chunks: list[Chunk] = []
    pieces: list[tuple[int, int]] = []
    for start, end in spans:
        # Pieces of the same line would all look the same.
        if pieces and lines(start, end) == lines(*pieces[-1]):
            pieces[-1] = pieces[-1][0], end
        else:
            pieces.append((start, end))
    for start, end in pieces:
        found = words(source[start:end].decode(errors="replace"))
        chunks.append(Chunk(*lines(start, end), keywords([*found, *names]), embed(found)))
    starts = [start for start, _ in pieces]
    return Content(
        digest,
        chunks,
        [
            Definition(
                max(bisect_right(starts, symbol.start) - 1, 0),
                symbol.name,
                symbol.kind,
                symbol.parent,
                *lines(symbol.start, symbol.end),
                bisect_left(newlines, symbol.own) + 1,
            )
            for symbol in symbols
        ],
    )


if __name__ == "__main__":
    _serve()
