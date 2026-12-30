"""Which files have changed since a revision or a time."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mcp_codesearch.errors import CodesearchError
from mcp_codesearch.git import changed_files


def _git(repo: Path, *args: str, date: str | None = None) -> None:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    if date:
        env |= {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    subprocess.run(["git", *identity, *args], cwd=repo, env=env, check=True, capture_output=True)


def _commit(repo: Path, name: str, content: str = "x = 1\n", date: str | None = None) -> None:
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", f"change {name}", date=date)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """One commit from 2020 with old.py, and one from just now with new.py."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "old.py", date="2020-06-15T12:00:00")
    _commit(repo, "new.py")
    return repo


@pytest.fixture
def diverged_repo(repo: Path) -> Path:
    """``feature`` (current branch) added b.py, and ``main`` independently c.py."""
    _git(repo, "checkout", "-qb", "feature")
    _commit(repo, "b.py")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "c.py")
    _git(repo, "checkout", "-q", "feature")
    return repo


def test_since_branch_uses_merge_base_not_tip(diverged_repo: Path) -> None:
    """since='main' returns what the user changed since diverging from main,
    NOT files main advanced on after divergence."""
    assert changed_files(str(diverged_repo), "main") == {"b.py"}


def test_since_branch_includes_uncommitted(diverged_repo: Path) -> None:
    """Uncommitted working-tree changes since the merge-base are included."""
    (diverged_repo / "old.py").write_text("x = 2\n")
    assert changed_files(str(diverged_repo), "main") == {"b.py", "old.py"}


@pytest.mark.parametrize(
    ("since", "expected"),
    [
        ("HEAD", set()),
        ("HEAD^", {"new.py"}),
        ("HEAD~1", {"new.py"}),
        ("main~1", {"new.py"}),
        ("@", set()),
        ("v1.0", {"new.py"}),
        ("HEAD@{0}", set()),
    ],
)
def test_revision_syntax(repo: Path, since: str, expected: set[str]) -> None:
    _git(repo, "tag", "-am", "annotated", "v1.0", "HEAD~1")
    assert changed_files(str(repo), since) == expected


def test_upstream_branch(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(CodesearchError, match="unknown revision"):
        changed_files(str(repo), "@{u}")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(repo), str(clone))
    _commit(clone, "local.py")
    assert changed_files(str(clone), "@{u}") == {"local.py"}


@pytest.mark.parametrize("since", ["3.days.ago", "3 days ago", "1.week.ago", "2021-01-01"])
def test_time_includes_commits_and_work_in_progress(repo: Path, since: str) -> None:
    """Changes that are not committed are recent, whatever the time asked for."""
    (repo / "old.py").write_text("x = 2\n")
    (repo / "staged.py").write_text("s = 1\n")
    _git(repo, "add", "staged.py")
    (repo / "untracked.py").write_text("u = 1\n")
    assert changed_files(str(repo), since) == {"new.py", "old.py", "staged.py", "untracked.py"}


def test_a_date_means_the_start_of_that_day(repo: Path) -> None:
    """Git alone would count from the current time of day."""
    assert changed_files(str(repo), "2020-06-15") == {"old.py", "new.py"}
    assert changed_files(str(repo), "2020-06-15T11:59") == {"old.py", "new.py"}
    assert changed_files(str(repo), "2020-06-15T12:01") == {"new.py"}


@pytest.mark.parametrize("since", ["main", "HEAD~1", "1.day.ago"])
def test_untracked_files_are_included_unless_ignored(repo: Path, since: str) -> None:
    _commit(repo, ".gitignore", "ignored.py\n")
    (repo / "ignored.py").write_text("i = 1\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "fresh.py").write_text("f = 1\n")
    changed = changed_files(str(repo), since)
    assert "pkg/fresh.py" in changed
    assert "ignored.py" not in changed


@pytest.mark.parametrize("since", ["HEAD~1", "1.day.ago"])
def test_names_are_not_quoted(repo: Path, since: str) -> None:
    """Git prints "caf\\303\\251.py" for café.py by default, which matches nothing."""
    _commit(repo, "café.py")
    (repo / "naïve file.py").write_text("n = 1\n")
    assert {"café.py", "naïve file.py"} <= changed_files(str(repo), since)


@pytest.mark.skipif(sys.platform == "darwin", reason="file names are always UTF-8")
def test_name_that_is_not_utf8_is_left_out(repo: Path) -> None:
    """It is never indexed, and must not be taken for another file or stop the search."""
    for name in ("bad?.py", "bad\ufffd.py"):  # what a lenient decoder could make of it
        _commit(repo, name)
    (repo / os.fsdecode(b"bad\xff.py")).write_text("b = 1\n")
    (repo / "fresh.py").write_text("f = 1\n")
    assert changed_files(str(repo), "HEAD") == {"fresh.py"}


@pytest.mark.parametrize("since", ["HEAD~1", "1.day.ago"])
def test_paths_are_relative_to_the_codebase(repo: Path, since: str) -> None:
    """A codebase below the repository root sees only its own files, by its own paths."""
    _commit(repo, "outside.py")
    _commit(repo, "app/inside.py")
    (repo / "app" / "fresh.py").write_text("f = 1\n")
    (repo / "outside_fresh.py").write_text("f = 1\n")
    assert changed_files(str(repo / "app"), since) == {"inside.py", "fresh.py"}


@pytest.mark.parametrize(
    "since",
    [
        "no_such_ref",
        "main..HEAD",
        "feature.branch.ago",  # must not become the vague time "feature branch ago"
        "days.ago",
        "3days.ago",
        "2026-13-45",
        "yesterdayish",
        "--output=/tmp/x",
        "-help",
        "$(whoami)",
        "; rm -rf /",
        "foo\nbar",
    ],
)
def test_unknown_values_are_rejected(repo: Path, since: str) -> None:
    with pytest.raises(CodesearchError, match="unknown revision or time") as exc:
        changed_files(str(repo), since)
    assert exc.value.code == "invalid_input"


def test_unrelated_history_is_an_error(repo: Path) -> None:
    _git(repo, "checkout", "-q", "--orphan", "other")
    _git(repo, "commit", "-qm", "unrelated")
    with pytest.raises(CodesearchError, match="no common history"):
        changed_files(str(repo), "main")


def test_outside_a_repository_is_an_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(CodesearchError, match="not a git repository") as exc:
        changed_files(str(tmp_path), "HEAD")
    assert exc.value.code == "git_error" and "\n" not in str(exc.value)


def test_missing_git_is_an_error(repo: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(CodesearchError, match="git is not installed"):
        changed_files(str(repo), "HEAD")
