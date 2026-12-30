"""The index of a codebase in one SQLite file.

It is a cache: everything in it can be read again from the source files, so one that is
damaged, or whose codebase is gone, is deleted.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sqlite3
import stat
import time
import zlib
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import IO, NamedTuple

from mcp_codesearch.errors import CodesearchError
from mcp_codesearch.index.files import Entry, git_common_dir
from mcp_codesearch.index.languages import language_of
from mcp_codesearch.settings import cache_dir

logger = logging.getLogger(__name__)

# In the file name, so that releases with different formats leave each other's index alone.
_SUFFIX = ".1.db"
# Since SQLite 3.43, words can be deleted without a copy of the text that they are from.
_CONTENT = "content='', contentless_delete=1," if sqlite3.sqlite_version_info >= (3, 43) else ""
# How long the log of changes can be, in bytes, before they are moved to the index itself.
_LONG_LOG = 4_000_000
_WORDS = f"""USING fts5 (text, {_CONTENT} tokenize="porter unicode61 tokenchars '_'")"""
_SCHEMA = f"""
BEGIN;
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, ctime INTEGER NOT NULL,
    size INTEGER NOT NULL, language TEXT NOT NULL, digest BLOB
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY, file INTEGER NOT NULL, first INTEGER NOT NULL,
    last INTEGER NOT NULL, vector BLOB
);
CREATE INDEX chunks_by_file ON chunks (file);
CREATE TABLE symbols (
    file INTEGER NOT NULL, chunk INTEGER NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL,
    parent TEXT, first INTEGER NOT NULL, last INTEGER NOT NULL, own INTEGER NOT NULL
);
CREATE INDEX symbols_by_file ON symbols (file);
CREATE INDEX symbols_by_name ON symbols (name COLLATE NOCASE);
CREATE VIRTUAL TABLE words {_WORDS};
COMMIT;
"""


class Busy(CodesearchError):
    """Another process is updating the index."""

    def __init__(self, root: str) -> None:
        super().__init__(f"another process is still updating the index of {root}", "conflict")


class Chunk(NamedTuple):
    """A piece of a file: its lines, its words and its meaning."""

    first: int
    last: int
    words: str
    vector: bytes | None


class Definition(NamedTuple):
    """A symbol of a file, with the position of the chunk that it starts in.

    Its lines include comments and decorators before it, after which it begins at ``own``.
    """

    chunk: int
    name: str
    kind: str
    parent: str | None
    first: int
    last: int
    own: int


class Content(NamedTuple):
    """What the index holds about a file: nothing, if that has no text to index."""

    digest: bytes | None = None
    chunks: Sequence[Chunk] = ()
    definitions: Sequence[Definition] = ()
    is_final: bool = True  # or the file could not be read, and has to be tried again


class Known(NamedTuple):
    """A file in the index."""

    id: int
    entry: Entry
    digest: bytes | None


class Store:
    """The index of one codebase, which is made if there is none, or if ``fresh`` asks for it."""

    def __init__(self, root: str, *, fresh: bool = False) -> None:
        self.root = root
        self.path, self._lock = _reserve(_name(root))
        self.db = _connect(self.path)
        if fresh or _root_of(self.db) != root:
            with self.locked(wait=60):
                if fresh or _root_of(self.db) != root:  # or another process has just made it
                    self._create(fresh)
        self.db.execute("PRAGMA synchronous = NORMAL")

    def __enter__(self) -> Store:
        return self

    def __exit__(self, error: object, *_: object) -> None:
        if error is None:
            self._shorten_log()
        self.db.close()
        self._lock.close()

    def _shorten_log(self) -> None:
        """Move the changes from the log to the index if there are many.

        SQLite does that as well, but only the same process would start a new log with its
        next change. Every other one has to read all of the log, and adds to it.
        """
        try:
            size = os.path.getsize(f"{self.path}-wal")
        except OSError:
            return
        if size > _LONG_LOG:
            self.db.execute("PRAGMA busy_timeout = 0")  # If others are reading, it can wait.
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _create(self, fresh: bool) -> None:
        """Start with an empty index, or that of another work tree of the repository."""
        common = git_common_dir(self.root) or ""
        source = None
        for path, meta in _indexes():
            is_sibling = meta["root"] == self.root or (common and meta["common"] == common)
            if is_sibling and not fresh and source is None and path.name.endswith(_SUFFIX):
                source = _open_to_read(path)
        rows = [("common", common), ("root", self.root), ("made", os.urandom(8).hex())]
        if source is None:
            source = sqlite3.connect(":memory:")
            source.executescript(_SCHEMA)
            source.executemany("INSERT INTO meta VALUES (?, ?)", rows)
            source.commit()
        # This replaces what is in the file, but not the file, which others can have open.
        with closing(source):
            try:
                self.db.execute("PRAGMA journal_mode = WAL")
                source.backup(self.db)
            except sqlite3.DatabaseError as e:
                if not is_damage(e):
                    raise
                self.db.close()
                _delete(self.path)
                self.db = _connect(self.path)
                self.db.execute("PRAGMA journal_mode = WAL")
                source.backup(self.db)
        with self.writing():
            self.db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", rows)

    # ----------------------------------------------------------------------- #
    # Writing
    # ----------------------------------------------------------------------- #

    @contextmanager
    def locked(self, wait: float) -> Iterator[bool]:
        """Keep other processes from writing, and tell whether one had to finish first."""
        started = time.monotonic()
        waited = False
        while True:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - started > wait:
                    raise Busy(self.root) from None
                if not waited:
                    logger.info("Waiting for another process that is updating the index")
                waited = True
                time.sleep(0.02)
        try:
            yield waited
        finally:
            fcntl.flock(self._lock, fcntl.LOCK_UN)

    @contextmanager
    def writing(self) -> Iterator[None]:
        """Store what is put in the meantime all at once, or not at all."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        self.db.commit()

    def add(self, path: str, entry: Entry, content: Content) -> None:
        """Put a file into the index that is not in it."""
        file = self.db.execute(
            "INSERT INTO files (path, ctime, size, language, digest) VALUES (?, ?, ?, ?, ?)",
            (path, *entry, language_of(path), content.digest),
        ).lastrowid
        (last,) = self.db.execute("SELECT ifnull(max(id), 0) FROM chunks").fetchone()
        chunks = list(enumerate(content.chunks, last + 1))
        self.db.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
            [(number, file, c.first, c.last, c.vector) for number, c in chunks],
        )
        self.db.executemany(
            "INSERT INTO words (rowid, text) VALUES (?, ?)",
            [(number, c.words) for number, c in chunks],
        )
        self.db.executemany(
            "INSERT INTO symbols VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(file, last + 1 + d.chunk, *d[1:]) for d in content.definitions],
        )

    def touch(self, file: int, entry: Entry) -> None:
        """Note that a file has been written again, but with the same text."""
        self.db.execute("UPDATE files SET ctime = ?, size = ? WHERE id = ?", (*entry, file))

    def remove(self, file: int) -> None:
        """Take a file out of the index."""
        numbers = self.db.execute("SELECT id FROM chunks WHERE file = ?", (file,)).fetchall()
        self.db.executemany("DELETE FROM words WHERE rowid = ?", numbers)
        self.db.execute("DELETE FROM chunks WHERE file = ?", (file,))
        self.db.execute("DELETE FROM symbols WHERE file = ?", (file,))
        self.db.execute("DELETE FROM files WHERE id = ?", (file,))

    # ----------------------------------------------------------------------- #
    # Reading
    # ----------------------------------------------------------------------- #

    @contextmanager
    def reading(self) -> Iterator[None]:
        """See the index as it is now, whatever other processes change in the meantime."""
        self.db.execute("BEGIN")
        try:
            yield
        finally:
            self.db.rollback()

    def made(self) -> str | None:
        """What tells this index from another one that has replaced it."""
        row = self.db.execute("SELECT value FROM meta WHERE key = 'made'").fetchone()
        return row[0] if row else None

    def known(self) -> dict[str, Known]:
        """The files in the index by path."""
        rows = self.db.execute("SELECT path, id, ctime, size, digest FROM files")
        return {row[0]: Known(row[1], Entry(row[2], row[3]), row[4]) for row in rows}

    def has(self, path: str) -> bool:
        """Whether a file, or anything in a directory, is in the index."""
        condition = "path = ? OR substr(path, 1, ?) = ?"
        values = (path, len(path) + 1, f"{path}/")
        return bool(self.db.execute(f"SELECT 1 FROM files WHERE {condition}", values).fetchone())

    def would_find(self, query: str, text: str) -> bool:
        """Whether a query for words finds a text, which it need not have in this form."""
        self.db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp.sample {_WORDS}")
        self.db.execute("DELETE FROM temp.sample")
        self.db.execute("INSERT INTO temp.sample VALUES (?)", (text,))
        found = self.db.execute("SELECT 1 FROM temp.sample WHERE sample MATCH ?", (query,))
        return found.fetchone() is not None


class Summary(NamedTuple):
    """An index, and how much is in it."""

    path: str
    files: int
    chunks: int
    bytes: int
    index_file: str


def summarize(path: Path, db: sqlite3.Connection) -> Summary:
    """Describe an index."""
    (files,) = db.execute("SELECT count(*) FROM files").fetchone()
    (chunks,) = db.execute("SELECT count(*) FROM chunks").fetchone()
    size = sum(part.stat().st_size for part in path.parent.glob(f"{path.name}*"))
    return Summary(_root_of(db) or "", files, chunks, size, str(path))


def summaries() -> list[Summary]:
    """Describe all indexes there are."""
    found = []
    for path, _ in _indexes():
        if db := _open_to_read(path):
            with closing(db):
                found.append(summarize(path, db))
    return found


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #


def _name(root: str) -> str:
    return f"{os.path.basename(root) or 'root'}-{zlib.crc32(os.fsencode(root)):08x}"


def _directories() -> tuple[Path, Path]:
    """The cache directory, and a temporary one if that cannot be written.

    This happens to agents, which often run commands in a sandbox.
    """
    temporary = os.environ.get("TMPDIR") or "/tmp"
    return cache_dir(), Path(temporary, f"codesearch-{os.getuid()}")


def _reserve(name: str) -> tuple[Path, IO[str]]:
    """The path for an index, and an open file next to it for locking."""
    problems = []
    for directory in _directories():
        path = directory / f"{name}{_SUFFIX}"
        try:
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not _is_safe(directory):
                problems.append(f"{directory} belongs to somebody else")
            elif not all(os.access(p, os.W_OK) for p in (directory, path) if p.exists()):
                problems.append(f"{path} cannot be written")
            else:
                return path, open(directory / f"{name}.lock", "a")
        except OSError as e:
            problems.append(str(e))
    raise CodesearchError(f"no place for an index: {'; '.join(problems)}", "index_error")


def _is_safe(directory: Path) -> bool:
    """Whether nobody else can have put anything into a directory, if it is in /tmp."""
    if directory == cache_dir():
        return True
    try:
        info = directory.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()


def _indexes() -> Iterator[tuple[Path, dict[str, str]]]:
    """All indexes and what they say about themselves. Those of no use are deleted."""
    for directory in dict.fromkeys(_directories()):
        for path in sorted(directory.glob("*.db")) if _is_safe(directory) else ():
            db = _open_to_read(path)
            if db is None:
                continue
            with closing(db):
                meta = dict(db.execute("SELECT key, value FROM meta"))
            if os.path.isdir(meta["root"]):
                yield path, meta
            else:
                with suppress(OSError):
                    _delete(path)


def _connect(path: Path, options: str = "") -> sqlite3.Connection:
    database = f"{path.as_uri()}?{options}" if options else path
    db = sqlite3.connect(database, uri=bool(options), timeout=30, isolation_level=None)
    # Closing the index would otherwise wait for the disk after every change.
    db.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
    return db


def _open_to_read(path: Path) -> sqlite3.Connection | None:
    """Open an index of any format, or return None if that is not possible."""
    for options in ("mode=ro", "immutable=1"):  # the latter if its directory cannot be written
        db = None
        try:
            db = _connect(path, options)
            if _root_of(db):
                return db
        except sqlite3.Error as e:
            logger.info("Cannot read %s with %s: %s", path, options, e)
        if db:
            db.close()
    return None


def _root_of(db: sqlite3.Connection) -> str | None:
    """The codebase that an index is for, or None if it is new or damaged."""
    try:
        row = db.execute("SELECT value FROM meta WHERE key = 'root'").fetchone()
    except sqlite3.DatabaseError as e:
        if is_damage(e):
            return None
        raise
    return row[0] if row else None


def is_damage(error: sqlite3.DatabaseError) -> bool:
    """Whether an error tells that the file does not hold a sound index.

    One in a statement also does, as it means that the tables are not as they should be.
    """
    code = getattr(error, "sqlite_errorcode", 0) & 0xFF
    if code == sqlite3.SQLITE_ERROR:
        return "syntax error" not in str(error)
    return code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)


def _delete(path: Path) -> None:
    """Delete an index. Its log goes first, as it would spoil another one of the same name."""
    for name in (f"{path}-wal", f"{path}-shm", path):
        Path(name).unlink(missing_ok=True)
