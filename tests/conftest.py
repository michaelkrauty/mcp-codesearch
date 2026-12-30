"""Every test has its own home, cache and codebase, and no settings from outside."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from mcp_codesearch import ops


class Codebase:
    """A directory with source files, which is also the current directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def write(self, path: str, text: str | bytes = "x = 1\n") -> Path:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(text.encode() if isinstance(text, str) else text)
        return file

    def git(self, *args: str, date: str = "") -> str:
        dates = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date} if date else {}
        done = subprocess.run(
            ["git", *args], cwd=self.root, env=os.environ | dates, check=True, capture_output=True
        )
        return done.stdout.decode()

    def commit(self, *paths: str, date: str = "") -> None:
        for path in paths:
            self.write(path)
        self.git("add", "-A")
        self.git("commit", "-qm", "change", date=date)

    def settle(self) -> None:
        """Wait until the files are old enough to be read only once."""
        time.sleep(0.03)

    def find(self, query: str, **options: object) -> list[str]:
        """The places that a search finds, as ``path:first``."""
        return [f"{hit.path}:{hit.first}" for hit in ops.search(query, **options).hits]  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _own_surroundings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("GIT_", "CODESEARCH_")) or name == "NO_COLOR":
            monkeypatch.delenv(name)
    for name, directory in {"HOME": "home", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache"}.items():
        (tmp_path / directory).mkdir()
        monkeypatch.setenv(name, str(tmp_path / directory))
    (tmp_path / "home/.gitconfig").write_text(
        "[user]\nname = Test\nemail = test@example.org\n"
        '[init]\ndefaultBranch = main\n[protocol "file"]\nallow = always\n'
    )
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


@pytest.fixture
def code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Codebase:
    """A directory that is not under version control."""
    root = tmp_path / "code"
    root.mkdir()
    monkeypatch.chdir(root)
    return Codebase(root)


@pytest.fixture
def repo(code: Codebase) -> Codebase:
    """An empty Git repository."""
    code.git("init", "-q")
    return code
