"""The command line: arguments, output and exit status."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp_codesearch import __version__, ops
from mcp_codesearch.__main__ import main as mcp_main
from mcp_codesearch.cli import main

SOURCE = "def greet(name):\n    print('hello', name)\n\n\ndef wave():\n    greet('you')\n"


@pytest.fixture
def run(code, capsys):
    """Run the command, and return its exit status, output and notes."""
    code.write("src/greeting.py", SOURCE)

    def call(*arguments: str) -> tuple[int, str, str]:
        status = main(arguments)
        return status, *capsys.readouterr()

    return call


def test_code_of_hits(run):
    status, out, err = run("greet", "someone")
    assert (status, err) == (0, "")
    assert out == (
        "src/greeting.py:1-6  function greet\n"
        "1  def greet(name):\n2      print('hello', name)\n3\n4\n"
        "5  def wave():\n6      greet('you')\n"
    )


def test_a_definition_and_its_uses(run, code):
    greet = (
        "src/greeting.py:1-2  function greet\n1  def greet(name):\n2      print('hello', name)\n"
    )
    use = "src/greeting.py:6: greet('you')  [wave]\n"
    assert run("fn:greet") == (0, f"{greet}\nused here:\n{use}", "")
    assert run("fn:greet", "--files")[1] == "src/greeting.py\n"
    code.write("long.py", "class Long:\n" + "    a = 1\n" * 120 + "    def b(self): greet(self)\n")
    lines = run("class:Long")[1].splitlines()
    assert lines[:2] == ["long.py:1-122  class Long", "  1  class Long:"]
    assert lines[-3:] == [" 19      a = 1", " 20      a = 1", "122      def b(self): greet(self)"]
    code.write("more.py", "".join(f"def f{i}(): greet(0)\n" for i in range(9)))
    out = run("fn:greet")[1]
    assert "\n\nused here and elsewhere:\nlong.py:122: def b(self): greet(self)  [Long.b]\n" in out


def test_later_hits_are_only_listed(run, code):
    body = "    value = compute(value)\n" * 90
    for i in range(3):
        code.write(f"f{i}.py", f"def long_{i}(value):\n{body}")
    status, out, _ = run("fn:long")
    lines = out.splitlines()
    assert lines[0] == "f0.py:1-91  function long_0"
    assert lines[92:] == ["", "f1.py:1-91  function long_1", "f2.py:1-91  function long_2"]
    for i in (1, 2):
        code.write(f"f{i}.py", f"def long_{i}(value):\n" + "    pass\n" * 58)
    assert run("fn:long")[1].count("  pass\n") == 58  # The first 150 lines fit.


def test_lines_with_a_name(run):
    assert run("refs", "greet") == (
        0,
        "src/greeting.py:1: def greet(name):  [greet]\nsrc/greeting.py:6: greet('you')  [wave]\n",
        "",
    )
    assert run("refs", "greet", "-n1", "-q")[1:] == (
        "src/greeting.py:1: def greet(name):  [greet]\n",
        "",
    )
    assert run("refs", "nobody") == (0, "", "Note: nothing found\n")
    assert run("refs", "--", "greet")[0] == 0


def test_paths_only(run, code):
    code.write("greet.py", "def greet_all(): pass\n" * 30)
    assert sorted(run("greet", "--files")[1].splitlines()) == ["greet.py", "src/greeting.py"]
    assert run("refs", "greet", "--files")[1] == "src/greeting.py\n"


def test_json(run, code):
    status, out, err = run("--json", "fn:greet")
    assert (status, err) == (0, "")
    assert json.loads(out) == {
        "results": [
            {
                "file": f"{code.root}/src/greeting.py",
                "path": "src/greeting.py",
                "start_line": 1,
                "end_line": 2,
                "language": "python",
                "kind": "function",
                "name": "greet",
                "score": 1.0,
                "content": "def greet(name):\n    print('hello', name)",
            }
        ],
        "truncated": False,
        "notes": [],
        "uses": [
            {
                "file": f"{code.root}/src/greeting.py",
                "path": "src/greeting.py",
                "start_line": 6,
                "end_line": 6,
                "language": "python",
                "kind": "function",
                "name": "wave",
                "score": 1.0,
                "content": "    greet('you')",
            }
        ],
        "more_uses": False,
    }
    status, out, err = run('"nowhere"', "--json", "-q")
    assert json.loads(out) == {"results": [], "truncated": False, "notes": ["nothing found"]}
    assert (status, err) == (0, "")


def test_several_places_in_one_file(run, code):
    other = "".join(f"def f{i}(a):\n" + "    a = measure(a, 'meter')\n" * 12 for i in range(5))
    code.write("mail.py", f"def send(mail): pass\n{other}def send_again(mail): send(mail)\n")
    out = run("send mail again")[1]
    assert out.startswith("mail.py:54-67  function send_again\n54  def f4(a):\n")
    assert "\n67  def send_again(mail): send(mail)\n\nmail.py:1-27  function send\n" in out
    (first, *_) = json.loads(run("send mail again", "--json")[1])["results"]
    (more,) = first["more_in_file"]
    assert (first["name"], more["name"]) == ("send_again", "send") and "more_in_file" not in more


def test_paths_outside_of_the_current_directory(run, code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run("greet", "-p", "code", "--files")[1] == "code/src/greeting.py\n"
    monkeypatch.chdir(tmp_path / "home")
    assert run("greet", "-p", "../code", "--files")[1] == f"{code.root}/src/greeting.py\n"


@pytest.mark.parametrize(
    ("arguments", "query"),
    [
        (["a", "b"], "a b"),
        (["search", "a", "b"], "a b"),
        (["-q", "search", "a"], "a"),
        (["a", "-n", "3", "b", "-l", "py"], "a b"),
        (["a", "-path:test", "b"], "a -path:test b"),
        (["-path:test", "a"], "-path:test a"),
        (["--", "status"], "status"),
        (["a", "--", "-n", "--files"], "a -n --files"),
        (["a", "status"], "a status"),
        (["error-path:123"], "error-path:123"),
    ],
)
def test_what_is_the_query(run, monkeypatch, arguments, query):
    asked = []
    monkeypatch.setattr(
        ops, "search", lambda text, *_, **__: asked.append(text) or ops.Result([], False, [])
    )
    assert run(*arguments)[0] == 0
    assert " ".join(asked[0].split()) == query


def test_options(run, monkeypatch):
    asked = []
    monkeypatch.setattr(
        ops,
        "search",
        lambda *args, **options: asked.append((args, options)) or ops.Result([], False, []),
    )
    run("a", "-p", "x", "-p", "y", "-n", "3", "-l", "go", "--since", "main", "--files")
    options = {"limit": 3, "language": "go", "since": "main", "per_file": True}
    assert asked == [(("a", ["x", "y"]), options)]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["a", "-n", "0"], "expected a positive number, not '0'"),
        (["a", "-n", "many"], "expected a positive number, not 'many'"),
        (["a", "--limit"], "expected one argument"),
        (["a", "--lim", "3"], "unrecognized arguments: --lim"),
        (["-q"], "the query is empty"),
        (["refs"], "the following arguments are required: name"),
        (["status", "--", "x"], "unrecognized arguments: -- x"),
        (["status", "x"], "unrecognized arguments: x"),
        (["a", "-p", "gone"], "path does not exist: gone"),
        (["a", "-l", "klingon"], "unknown language 'klingon'"),
        (["a", "--since", "x"], "not a git repository"),
        (["similar", "a", "-F", "b"], "either a snippet or a file, not both"),
        (["similar", "-F", "gone.py"], "cannot read gone.py: No such file"),
    ],
)
def test_wrong_usage(run, arguments, message):
    expected = 1 if "--since" in arguments else 2
    status, out, err = run(*arguments)
    assert (status, out) == (expected, "") and err.startswith("Error: ") and message in err
    status, out, err = run("--json", *arguments)
    error = json.loads(out)["error"]
    assert (status, err) == (expected, "") and message in error["message"]
    assert error["code"] == ("git_error" if expected == 1 else "invalid_input")


def test_unexpected_failures(run, monkeypatch):
    monkeypatch.setattr(ops, "search", lambda *_, **__: 1 / 0)
    message = "Error: ZeroDivisionError: division by zero\n"
    assert run("a") == (1, "", message)
    assert json.loads(run("a", "--json")[1])["error"]["code"] == "internal_error"
    err = run("a", "-v")[2]
    assert err.startswith("Traceback ") and err.endswith(message)
    assert run("a")[2] == message


def test_bad_settings_are_an_error(run, monkeypatch):
    monkeypatch.setenv("CODESEARCH_MAX_FILE_SIZE_KB", "bad")
    status, out, _ = run("a", "--json")
    assert status == 2 and "must be a number, not 'bad'" in json.loads(out)["error"]["message"]


@pytest.mark.skipif(sys.platform == "darwin", reason="file names are always UTF-8")
def test_a_path_that_is_not_text(run, code):
    code.write(os.fsdecode(b"bad\xff.py"))
    for name in (b"bad\xff.py", b"gone\xff.py"):
        status, out, _ = run("a", "--json", "-p", os.fsdecode(name))
        assert status == 2 and json.loads(out)["error"]["code"] == "invalid_input"


def test_snippets(run, code, monkeypatch):
    code.write("other.py", "def salute(name):\n    print('hi', name)\n")
    assert run("similar", "-F", "other.py", "--files")[1] == "src/greeting.py\n"
    snippet = "def hail(name): print('hey', name)"
    assert "function salute" in run("similar", snippet)[1]
    monkeypatch.setattr(sys, "stdin", io.StringIO(snippet))
    assert "function salute" in run("similar", "-n1")[1]
    monkeypatch.setattr(sys, "stdin", io.StringIO(snippet))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    assert "give a snippet, a file with -F, or code on stdin" in run("similar")[2]


def test_index_and_status(run, code):
    code.settle()
    status, out, _ = run("index")
    first, second = out.splitlines()
    assert first.startswith(f"{code.root}: 1 files, 1 chunks, ")
    assert second.startswith("1 added, 0 modified, 0 deleted in ")
    out = run("status")[1].splitlines()
    assert out[0] == first and out[1].endswith(".db") and out[2] == "It is up to date."
    code.write("new.py")
    assert run("status")[1].splitlines()[2] == "The next search will update it: 1 added."
    assert json.loads(run("status", "--json")[1])["pending"]["added"] == 1
    assert json.loads(run("index", "--force", "--json")[1])["added"] == 2
    assert run("status", "--all")[1].startswith(f"{code.root}: 2 files, ")
    assert json.loads(run("status", "--all", "--json")[1])["results"][0]["files"] == 2


def test_list_of_files(run, code):
    code.write("README.md", "# Title\n")
    assert run("index", "--dry-run") == (
        0,
        "README.md\nsrc/greeting.py\n",
        "Note: 2 files (1 markdown, 1 python)\n",
    )
    assert json.loads(run("index", "--dry-run", "--json")[1])["files"][0] == "README.md"
    assert run("status", "--all")[1] == ""


def test_the_source_cannot_control_the_terminal(run, code):
    code.write("evil\x1b[31m.py", "def evil(): '\x1b]0;title\x07 \u202e'\n")
    for arguments in (["fn:evil"], ["refs", "evil"], ["evil", "--files"], ["index", "--dry-run"]):
        out = run(*arguments)[1]
        assert "evil" in out and not {"\x1b", "\x07", "\u202e"} & set(out)


def test_color(run, monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    assert run("greet")[1].startswith("\x1b[35msrc/greeting.py:1-2\x1b[0m  function \x1b[1mgreet")
    assert "\x1b" not in run("greet", "--no-color")[1]
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b" not in run("greet")[1]


def test_help_and_version(run, monkeypatch):
    status, out, _ = run("--help")
    assert status == 0 and "query syntax:" in out and "codesearch refs NAME" in out
    assert run() == (0, out, "")
    assert "usage: codesearch refs [-h]" in run("refs", "--help")[1]
    assert run("--version")[1] == f"codesearch {__version__}\n"


def test_skill(run):
    out = run("skill")[1]
    assert out.startswith("---\nname: codesearch\n")
    assert Path(run("skill", "--path")[1].strip()).read_text() == out


def test_the_server_needs_no_argument(monkeypatch):
    started = []
    monkeypatch.setattr("mcp_codesearch.server.main", lambda: started.append(1))
    monkeypatch.setattr(sys, "argv", ["mcp-codesearch"])
    assert mcp_main() == 0 and started == [1]
    monkeypatch.setattr(sys, "argv", ["mcp-codesearch", "--version"])
    assert mcp_main() == 0 and started == [1]


COMMAND = [sys.executable, "-m", "mcp_codesearch.cli"]


def test_whoever_reads_the_output_can_stop(run, code):
    code.write("many.py", "".join(f"def f{i}(): greet({i})\n" for i in range(5000)))
    command = f"{sys.executable} -m mcp_codesearch.cli refs greet -n 9999 | head -n 1"
    done = subprocess.run(
        command, shell=True, capture_output=True, text=True, timeout=60, check=True
    )
    assert done.stdout.count("\n") == 1 and done.stderr == ""


def test_a_stream_can_be_closed(run, code):
    command = f"{sys.executable} -m mcp_codesearch.cli"
    for arguments in ("--version", "nothing-like-this --json", "status --json"):
        shown = subprocess.run(
            f"{command} {arguments}", shell=True, capture_output=True, check=True
        )
        for closed in ("2>&-", ">&-"):
            done = subprocess.run(
                f"{command} {arguments} {closed}", shell=True, capture_output=True, check=True
            )
            assert done.stdout == (shown.stdout if closed == "2>&-" else b"")


def test_an_interrupt_ends_all_processes(code):
    for i in range(300):
        code.write(f"f{i}.py", "def f(value):\n" + "    value = compute(value)\n" * 2000)
    process = subprocess.Popen([*COMMAND, "value"], stderr=subprocess.PIPE, text=True)
    time.sleep(1)
    process.send_signal(signal.SIGINT)
    assert process.wait(30) == 130
    assert (
        process.stderr is not None and process.stderr.read() == ""
    )  # at once, as nobody has it open


def test_a_search_loads_little(run, code):
    run("greet people")
    program = (
        "import sys; from mcp_codesearch.cli import main; main(); print(*sys.modules, sep='\\n')"
    )
    command = [sys.executable, "-c", program, "greet people", "-n", "3"]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    assert done.stdout.startswith("src/greeting.py:1-")
    slow = {"inspect", "logging", "mcp", "pathspec", "pydantic", "shutil", "tree_sitter"}
    assert slow.isdisjoint(done.stdout.split())
