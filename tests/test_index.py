"""The index follows the files, whatever happens to either."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp_codesearch import ops
from mcp_codesearch.errors import CodesearchError
from mcp_codesearch.index import update as updates
from mcp_codesearch.index.store import Busy, Store, summaries
from mcp_codesearch.index.update import Update, update
from mcp_codesearch.search.engine import Engine
from mcp_codesearch.search.syntax import parse

FUNCTION = "def {0}():\n    return '{0}'\n"


def contents(store: Store) -> dict[str, list[object]]:
    """Everything in an index by path, without its internal numbers."""
    found: dict[str, list[object]] = {}
    files = store.db.execute("SELECT id, path, language, digest FROM files ORDER BY path")
    for file, path, language, digest in files.fetchall():
        chunks = store.db.execute(
            "SELECT id, first, last, vector FROM chunks WHERE file = ? ORDER BY id", (file,)
        ).fetchall()
        numbers = {chunk[0]: i for i, chunk in enumerate(chunks)}
        symbols = store.db.execute(
            "SELECT chunk, name, kind, parent, first, last FROM symbols WHERE file = ?", (file,)
        )
        named = sorted((numbers[row[0]], *map(str, row[1:])) for row in symbols)
        found[path] = [language, digest, [chunk[1:] for chunk in chunks], named]
    return found


def matches(store: Store, word: str) -> int:
    rows = store.db.execute("SELECT count(*) FROM words WHERE words MATCH ?", (word,))
    return int(rows.fetchone()[0])


def bring_up_to_date(code, **options: float) -> Update:
    with Store(str(code.root)) as store:
        done = update(store, wait=options.get("wait", 5))
        known = contents(store)
    with Store(str(code.root), fresh=True) as store:
        update(store, wait=5)
        assert contents(store) == known  # the same as from scratch
    return done._replace(seconds=0)


def test_only_what_has_changed_is_read(code, monkeypatch):
    for name in ("a", "b", "c", "d"):
        code.write(f"{name}.py", FUNCTION.format(name))
    read = []
    monkeypatch.setattr(
        updates,
        "read",
        lambda root, task, read_=updates.read: read.append(task.path) or read_(root, task),
    )
    code.settle()
    with Store(str(code.root)) as store:
        assert update(store, wait=0)._replace(seconds=0) == Update(added=4)
        assert update(store, wait=0) == Update()
        assert matches(store, "b") == 1

        read.clear()
        code.write("a.py", FUNCTION.format("changed"))
        os.utime(code.root / "b.py", (1, 1))
        os.rename(code.root / "c.py", code.root / "renamed.py")
        (code.root / "d.py").unlink()
        code.settle()
        done = update(store, wait=0)._replace(seconds=0)
        assert done == Update(added=1, modified=1, deleted=2)
        assert sorted(read) == ["a.py", "b.py", "renamed.py"]
        assert list(contents(store)) == ["a.py", "b.py", "renamed.py"]
        assert [matches(store, word) for word in ("a", "changed", "b", "c", "d")] == [1, 1, 1, 1, 0]
        assert update(store, wait=0) == Update()


def test_files_that_have_nothing_to_index_are_read_once(code, monkeypatch):
    code.write("a.py", b"\0\0")
    code.write("b.py", " \n")
    code.settle()
    with Store(str(code.root)) as store:
        update(store, wait=0)
        assert list(contents(store)) == ["a.py", "b.py"]
        with monkeypatch.context() as patch:
            patch.setattr(updates, "read", None)
            assert update(store, wait=0) == Update()
        code.write("a.py", FUNCTION.format("a"))
        assert update(store, wait=0).modified == 1
        code.write("a.py", b"\0")
        assert update(store, wait=0).modified == 1
        assert matches(store, "a") == 0


def test_a_change_with_the_same_size_and_time(code):
    file = code.write("a.py", FUNCTION.format("alpha"))
    os.utime(file, (1_700_000_000, 1_700_000_000))
    assert code.find("fn:alpha") == ["a.py:1"]
    code.write("a.py", FUNCTION.format("bravo"))
    os.utime(file, (1_700_000_000, 1_700_000_000))
    assert code.find("fn:alpha") == []
    assert code.find("fn:bravo") == ["a.py:1"]


@pytest.mark.skipif(os.getuid() == 0, reason="root can read everything")
def test_a_file_that_cannot_be_read_is_tried_again(code):
    file = code.write("a.py", FUNCTION.format("alpha"))
    code.settle()
    file.chmod(0)
    assert code.find("fn:alpha") == []
    assert ops.status()["pending"]["modified"] == 1
    file.chmod(0o600)
    assert code.find("fn:alpha") == ["a.py:1"]


def test_several_processes_read_the_same(code, monkeypatch):
    for i in range(30):
        code.write(f"dir{i}/file{i}.py", FUNCTION.format(f"function_{i}") * (i + 1))
    code.write("empty.py", "\n")
    # A module that a careless process would load instead of the real one
    code.write("pickle.py", "raise SystemExit('loaded from the codebase')\n")
    alone = bring_up_to_date(code)
    Store(str(code.root), fresh=True).db.close()
    monkeypatch.setattr(updates, "_SHARE", 1000)
    monkeypatch.setattr(updates, "_BATCH", 7)
    assert bring_up_to_date(code) == alone == Update(added=32)


def test_an_interrupted_run_keeps_what_it_has_stored(code, monkeypatch):
    for i in range(10):
        code.write(f"f{i}.py", FUNCTION.format(f"f{i}"))
    read = updates.read

    def interrupted(root, task):
        if task.path == "f7.py":
            raise KeyboardInterrupt
        return read(root, task)

    with monkeypatch.context() as patch, Store(str(code.root)) as store:
        patch.setattr(updates, "_BATCH", 2)
        patch.setattr(updates, "read", interrupted)
        with pytest.raises(KeyboardInterrupt):
            update(store, wait=0)
        assert list(contents(store)) == [f"f{i}.py" for i in range(6)]
    assert bring_up_to_date(code).added == 4


def test_one_process_updates_at_a_time(code):
    code.write("a.py", FUNCTION.format("a"))
    with Store(str(code.root)) as store, Store(str(code.root)) as other:
        update(store, wait=0)
        code.write("b.py", FUNCTION.format("b"))
        with other.locked(wait=0):
            with pytest.raises(Busy, match="another process"):
                update(store, wait=0.05)
        assert update(store, wait=0).added == 1
        assert update(other, wait=0) == Update()


def test_two_processes_that_plan_the_same(code, monkeypatch):
    code.write("a.py", FUNCTION.format("a"))
    code.settle()
    plan = updates.pending

    def overtaken(store):
        found = plan(store)
        monkeypatch.setattr(updates, "pending", plan)
        with Store(str(code.root)) as other:
            assert update(other, wait=0).added == 1
        return found

    monkeypatch.setattr(updates, "pending", overtaken)
    with Store(str(code.root)) as store:
        assert update(store, wait=0).added == 0
        assert list(contents(store)) == ["a.py"]


def test_a_query_sees_one_state_of_the_index(code):
    for name in ("alpha", "bravo", "charlie"):
        code.write(f"{name}.py", FUNCTION.format(name))
    with Store(str(code.root)) as store, Store(str(code.root)) as other:
        update(store, wait=0)
        with store.reading():
            hits = Engine(store, parse("fn:a")).search()
            assert next(hits).name == "alpha"
            (code.root / "bravo.py").unlink()
            code.write("delta.py", FUNCTION.format("delta"))
            update(other, wait=0)
            assert [hit.name for hit in hits] == ["bravo", "charlie"]
        assert [hit.path for hit in Engine(store, parse("fn:a")).search()] == [
            "alpha.py",
            "delta.py",
            "charlie.py",
        ]


def test_the_log_does_not_grow_from_search_to_search(code, monkeypatch):
    monkeypatch.setattr("mcp_codesearch.index.store._LONG_LOG", 100_000)

    def size_after(change: int) -> int:
        """How long the log is after a file has changed and a search has noticed that."""
        code.write("a.py", "".join(FUNCTION.format(f"name_{change}_{i}") for i in range(20)))
        assert code.find(f"name_{change}_7") == ["a.py:15"]
        return os.path.getsize(f"{ops.status()['index_file']}-wal")

    assert max(map(size_after, range(20))) <= 100_000
    with Store(str(code.root)) as other, other.reading():
        other.known()
        started = time.monotonic()
        # It cannot be cut while it is in use, but nobody has to wait for that.
        assert max(map(size_after, range(20, 30))) > 100_000
        assert time.monotonic() - started < 20
    assert os.path.getsize(f"{other.path}-wal") == 0


def test_a_new_index_waits_for_its_turn(code):
    code.write("a.py", FUNCTION.format("a"))
    with Store(str(code.root)) as store:
        update(store, wait=0)
        with store.locked(wait=0):
            command = [sys.executable, "-m", "mcp_codesearch.cli", "index", "--force"]
            process = subprocess.Popen(command, cwd=code.root, stdout=subprocess.DEVNULL)
            with pytest.raises(subprocess.TimeoutExpired):
                process.wait(1)
            assert os.path.samestat(store.path.stat(), os.stat(store.path))
            assert store.path.stat().st_size + Path(f"{store.path}-wal").stat().st_size > 9999
        assert process.wait(60) == 0


def test_a_new_index_replaces_the_one_that_others_have_open(code):
    code.write("a.py", FUNCTION.format("a"))
    with Store(str(code.root)) as store:
        update(store, wait=0)
        ops.index(force=True)
        code.write("b.py", FUNCTION.format("b"))
        assert update(store, wait=0).added == 1
        assert ops.status()["files"] == 2


def test_a_search_does_not_wait_forever(code, monkeypatch):
    code.write("a.py", FUNCTION.format("first"))
    assert code.find("first") == ["a.py:1"]
    code.write("a.py", FUNCTION.format("second"))
    monkeypatch.setattr(ops, "_PATIENCE", 0)
    with Store(str(code.root)) as other, other.locked(wait=0):
        result = ops.search("first")
        assert [hit.path for hit in result.hits] == ["a.py"]
        assert "can be incomplete or out of date" in result.notes[0]
        with pytest.raises(CodesearchError, match="another process") as error:
            monkeypatch.setattr(Store, "locked", lambda self, wait, f=Store.locked: f(self, 0))
            ops.index()
        assert error.value.code == "conflict"


@pytest.mark.parametrize("damage", ["garbage", "truncated", "empty", "another codebase", "words"])
def test_a_damaged_index_is_built_again(code, damage):
    code.write("a.py", FUNCTION.format("find_me") * 200)
    assert code.find("find_me", limit=1) == ["a.py:1"]
    with Store(str(code.root)) as store:
        store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        path = store.path
        if damage == "another codebase":
            store.db.execute("UPDATE meta SET value = '/elsewhere' WHERE key = 'root'")
        if damage == "words":
            store.db.execute("DELETE FROM words_config")
    data = path.read_bytes()
    if damage not in ("another codebase", "words"):
        half = data[: len(data) // 2]
        path.write_bytes({"garbage": b"x" * 9999, "truncated": half, "empty": b""}[damage])
    assert code.find("find_me", limit=1) == ["a.py:1"]


def test_other_failures_do_not_delete_the_index(code, monkeypatch):
    code.write("a.py", FUNCTION.format("a"))
    code.find("a")

    def full(*_: object, **__: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(ops, "update", full)
    with pytest.raises(CodesearchError, match="disk is full") as error:
        code.find("a")
    assert error.value.code == "index_error"
    assert [summary.files for summary in summaries()] == [1]


def test_an_index_goes_with_its_codebase(code, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.py").write_text("a = 1\n")
    code.write("a.py")
    ops.search("a", [str(other)])
    ops.search("a")
    assert [summary.path for summary in summaries()] == [str(code.root), str(other)]
    shutil.rmtree(other)
    assert [summary.path for summary in summaries()] == [str(code.root)]


def test_a_work_tree_starts_from_the_index_of_another(repo, tmp_path, monkeypatch):
    for name in ("render_glyph", "unlink_socket", "parse_date"):
        repo.write(f"{name}.py", FUNCTION.format(name))
    repo.git("add", "-A")
    repo.git("commit", "-qm", "x")
    repo.find("glyph")
    repo.git("worktree", "add", "-q", str(tmp_path / "tree"))
    (tmp_path / "tree/parse_date.py").write_text(FUNCTION.format("sort_numbers"))
    monkeypatch.chdir(tmp_path / "tree")

    unchanged = []
    read = updates.read

    def record(root, task):
        content = read(root, task)
        if content is None:
            unchanged.append(task.path)
        return content

    monkeypatch.setattr(updates, "read", record)
    assert repo.find("numbers") == ["parse_date.py:1"]
    assert sorted(unchanged) == ["render_glyph.py", "unlink_socket.py"]
    assert repo.find("glyph", paths=[str(repo.root)]) == ["render_glyph.py:1"]


def test_other_projects_do_not_share_an_index(code, tmp_path, monkeypatch):
    (tmp_path / "home/.git").mkdir()
    for name in ("render_glyph", "unlink_socket"):
        (tmp_path / "home" / name).mkdir()
        (tmp_path / "home" / name / f"{name}.py").write_text(FUNCTION.format(name))
        monkeypatch.chdir(tmp_path / "home" / name)
        assert ops.index()["deleted"] == 0


@pytest.mark.skipif(os.getuid() == 0, reason="root can write everywhere")
@pytest.mark.parametrize("locks", [0o400, 0o600])
def test_without_a_writable_cache(code, tmp_path, locks):
    code.write("a.py", FUNCTION.format("render_glyph"))
    code.find("glyph")
    cache = tmp_path / "cache/codesearch"
    with Store(str(code.root)) as store:
        store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = sorted(cache.iterdir())
    for path in (*before, cache):
        path.chmod(0o500 if path.is_dir() else locks if path.suffix == ".lock" else 0o400)
    try:
        code.write("b.py", FUNCTION.format("unlink_socket"))
        assert code.find("socket") == ["b.py:1"]
        assert code.find("glyph") == ["a.py:1"]
        assert sorted(cache.iterdir()) == before
        (temporary,) = (tmp_path / "tmp").iterdir()
        assert temporary.name == f"codesearch-{os.getuid()}"
        assert temporary.stat().st_mode & 0o777 == 0o700
        shutil.rmtree(temporary)
        temporary.symlink_to(tmp_path / "home")  # as somebody else could have made it
        with pytest.raises(CodesearchError, match="no place for an index") as error:
            code.find("socket")
        assert error.value.code == "index_error"
    finally:
        cache.chmod(0o700)


def test_an_index_that_is_replaced_during_a_search(code, monkeypatch):
    code.write("a.py", FUNCTION.format("render_glyph"))

    def replace(store: Store, **options: float) -> Update:
        monkeypatch.setattr(ops, "update", update)
        done = update(store, **options)
        with Store(store.root, fresh=True):  # as another process could do at this point
            return done

    monkeypatch.setattr(ops, "update", replace)
    assert code.find("glyph") == ["a.py:1"]


def test_many_processes_at_once(code):
    for i in range(60):
        code.write(f"f{i}.py", FUNCTION.format(f"function_{i}") * 5)
    command = [sys.executable, "-m", "mcp_codesearch.cli"]
    searches = [
        subprocess.Popen(
            [*command, *(["index", "--force"] if i == 3 else [f"function_{i}", "--files"])],
            cwd=code.root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(8)
    ]
    for i, search in enumerate(searches):
        out, err = search.communicate(timeout=120)
        assert (search.returncode, err) == (0, "")
        assert i == 3 or out.splitlines()[0] == f"f{i}.py"
    bring_up_to_date(code)


def test_status(code):
    code.write("a.py")
    code.write("b.py")
    assert ops.status()["pending"] == {"added": 2, "modified": 0, "deleted": 0}
    done = ops.index()
    assert (done["added"], done["files"], done["path"]) == (2, 2, str(code.root))
    code.write("a.py", "changed = 1\n")
    (code.root / "b.py").unlink()
    status = ops.status()
    assert status["pending"] == {"added": 0, "modified": 1, "deleted": 1}
    assert Path(status["index_file"]).stat().st_size <= status["bytes"]
    assert ops.index(force=True)["added"] == 1
