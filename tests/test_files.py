"""Which files are indexed, and what is read from them."""

from __future__ import annotations

import json
import os
import sys

import pytest

from mcp_codesearch.errors import CodesearchError
from mcp_codesearch.index.files import git_common_dir, list_files, read_source


@pytest.fixture(params=["git", "no git"])
def either(request, code):
    if request.param == "git":
        code.git("init", "-q")
    return code


def names(code):
    return sorted(list_files(str(code.root)))


def test_only_source_files(either):
    for path in ("a.py", "b/c.RS", "b/Makefile", "docs/setup.md", "naïve file.ts"):
        either.write(path)
    for path in (
        "image.png",
        "unknown.xyz",
        "node_modules/dep/index.js",
        "b/__pycache__/c.py",
        "package-lock.json",
        "app.min.js",
        "empty.py",
    ):
        either.write(path, "" if path == "empty.py" else "x = 1\n")
    either.write("large.py", "x = 1\n" * 200_000)
    os.symlink(either.root / "a.py", either.root / "link.py")
    assert names(either) == ["a.py", "b/Makefile", "b/c.RS", "docs/setup.md", "naïve file.ts"]


def test_ignore_files_in_every_directory(either):
    either.write(".gitignore", "*.gen.py\n/out/\n")
    either.write("pkg/.gitignore", "local.py\n!keep.gen.py\n")
    either.write("pkg/.codesearchignore", "fixtures/\n")
    for path in ("a.py", "a.gen.py", "out/b.py", "local.py", "pkg/local.py", "pkg/keep.gen.py"):
        either.write(path)
    either.write("pkg/fixtures/data.py")
    assert names(either) == ["a.py", "local.py", "pkg/keep.gen.py"]


def test_a_directory_that_became_a_symlink(repo):
    repo.commit("a/b/c.py")
    os.rename(repo.root / "a", repo.root / "moved")
    (repo.root / "a").symlink_to("moved")
    assert names(repo) == ["moved/b/c.py"]


def test_a_time_that_could_still_be_that_of_another_change(code):
    code.write("a.py")
    assert list_files(str(code.root))["a.py"].ctime == 0
    code.settle()
    assert list_files(str(code.root))["a.py"].ctime == (code.root / "a.py").stat().st_ctime_ns


def test_own_ignore_file_leaves_out_tracked_files(repo):
    repo.commit("a.py", "assets/b.py", "assets/c.py")
    repo.write(".codesearchignore", "assets/*\n!assets/c.py\n")
    assert names(repo) == ["a.py", "assets/c.py"]


def test_own_ignore_file_that_git_ignores(repo):
    repo.write(".gitignore", ".codesearchignore\n")
    repo.commit("a/b/c/d.py", "a/b/c/e.py")
    repo.write("a/.codesearchignore", "d.py\n")
    assert names(repo) == ["a/b/c/e.py"]


def test_deep_directories(repo, monkeypatch):
    repo.write("a.py")
    deep = "d/" * 5000 + "b.py"
    monkeypatch.setattr("mcp_codesearch.index.files._git_files", lambda directory: [deep, "a.py"])
    assert names(repo) == ["a.py"]


def test_build_output_counts_if_it_is_tracked(code):
    code.write("build/a.py")
    code.write("b.py")
    assert names(code) == ["b.py"]
    code.git("init", "-q")
    assert names(code) == ["b.py", "build/a.py"]


def test_repositories_inside(repo, tmp_path):
    repo.commit("a.py")
    repo.write("inner/b.py")
    repo.write("inner/ignored.py")
    repo.write("inner/.gitignore", "ignored.py\n")
    repo.git("init", "-q", "inner")
    repo.git("clone", "-q", str(repo.root), str(tmp_path / "other"))
    repo.git("submodule", "--quiet", "add", str(tmp_path / "other"), "libs/other.js")
    repo.git("worktree", "add", "-q", "tree")  # it would show everything twice
    assert names(repo) == ["a.py", "inner/b.py", "libs/other.js/a.py"]

    outer = tmp_path / "outer"  # a submodule with submodules
    repo.git("add", ".gitmodules", "libs")
    repo.git("commit", "-qm", "add it")
    repo.git("init", "-q", str(outer))
    repo.git("-C", str(outer), "submodule", "--quiet", "add", str(repo.root), "sub")
    repo.git("-C", str(outer), "submodule", "--quiet", "update", "--init", "--recursive")
    assert "libs/other.js/a.py" in list_files(str(outer / "sub"))


@pytest.mark.skipif(sys.platform == "darwin", reason="file names are always UTF-8")
def test_names_that_are_not_text_are_left_out(either):
    either.write("a.py")
    either.write(os.fsdecode(b"bad\xff.py"))
    assert names(either) == ["a.py"]


def test_file_size_setting(code, monkeypatch):
    code.write("a.py", "x = 1\n" * 100)
    monkeypatch.setenv("CODESEARCH_MAX_FILE_SIZE_KB", "0.5")
    assert names(code) == []
    monkeypatch.setenv("CODESEARCH_MAX_FILE_SIZE_KB", "much")
    with pytest.raises(CodesearchError, match="must be a number, not 'much'"):
        names(code)


def test_reading(code, tmp_path):
    def read(data):
        code.write("a.py", data)
        return read_source(str(code.root), "a.py")

    assert read("\ufeffé = 1\r\n") == "é = 1\r\n"
    assert read(b"caf\xe9 = 1") == "caf\ufffd = 1"
    assert read(b"\x7fELF\0\0") is None
    assert read(" \n") is None
    assert read("x = 1\n" + "[1, 2, 3], " * 500) is None  # minified, or data
    (code.root / "a.py").unlink()
    with pytest.raises(FileNotFoundError):
        read_source(str(code.root), "a.py")
    os.symlink(tmp_path / "home/.gitconfig", code.root / "a.py")  # it was a file when listed
    with pytest.raises(OSError, match="symbolic links"):
        read_source(str(code.root), "a.py")


@pytest.mark.parametrize("version", [3, 4])
def test_notebooks_are_read_as_code(code, version):
    source = "input" if version == 3 else "source"
    cells = [
        {"cell_type": "markdown", "source": "# Title"},
        {"cell_type": "code", source: ["import os\n", "def f(): pass\n"], "outputs": ["x" * 9]},
        {"cell_type": "code", source: "f()"},
    ]
    notebook = {"worksheets": [{"cells": cells}]} if version == 3 else {"cells": cells}
    code.write("a.ipynb", json.dumps(notebook))
    text = read_source(str(code.root), "a.ipynb")
    assert text == "# %% [cell 1]\nimport os\ndef f(): pass\n\n\n# %% [cell 2]\nf()"
    for broken in ("{", "[1]", '{"cells": [1, {"cell_type": "code", "source": 5}]}', "[" * 99999):
        code.write("a.ipynb", broken)
        assert read_source(str(code.root), "a.ipynb") is None
    code.write("a.ipynb", '{"cells": [{"cell_type": "code", "source": "x = \'\\ud800\'"}]}')
    assert read_source(str(code.root), "a.ipynb") == "# %% [cell 0]\nx = '?'"


def test_work_trees_share_a_directory(repo, tmp_path):
    repo.commit("a.py")
    repo.git("worktree", "add", "-q", str(tmp_path / "tree"))
    common = git_common_dir(str(repo.root))
    assert common == str(repo.root / ".git")
    assert git_common_dir(str(tmp_path / "tree")) == common
    assert git_common_dir(str(tmp_path)) is None
