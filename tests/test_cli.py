"""Tests for the ``codesearch`` command line.

Operations are replaced with fakes, so these exercise argument handling, output
contracts, exit codes, and lifecycle without any backend.
"""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import logging
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from vector_core import (
    EmbeddingInputRejectedError,
    EmbeddingInputTooLongError,
    EmbeddingRequestTooLargeError,
    EmbeddingServiceError,
)
from vector_core.storage.qdrant import QdrantConnectionError

from mcp_codesearch import __main__ as entry
from mcp_codesearch import __version__, cli
from mcp_codesearch.cli_format import Hit, Printer, use_color
from mcp_codesearch.ops.models import (
    ChangedSearchOpResult,
    CleanupOrphansResult,
    CollectionEntry,
    DeleteCollectionResult,
    GlobalSearchHit,
    IndexInfo,
    IndexOpResult,
    MultiSearchOpResult,
    MultiSearchSection,
    OpError,
    PreviewOpResult,
    ReferencesOpResult,
    SearchOpResult,
)
from mcp_codesearch.services.indexing_service import (
    IndexBusyError,
    IndexingStats,
    VocabularyRepairStats,
)
from mcp_codesearch.storage.qdrant import SearchResult

STATS = IndexingStats(files_indexed=3, chunks_indexed=9, languages={"python": 3})
NOTE_INDEX = IndexInfo(3, 9, STATS)


def _result(path: str = "src/a.py", **kwargs: object) -> SearchResult:
    fields: dict[str, object] = {
        "score": 0.8912,
        "point_type": "chunk",
        "language": "python",
        "chunk_type": "function",
        "name": "handle",
        "start_line": 3,
        "end_line": 5,
        "content": "def handle():\n    return 1\n",
    }
    fields.update(kwargs)
    return SearchResult(path=path, **fields)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    """Restore logging and stub backend cleanup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    cleanup = AsyncMock()
    monkeypatch.setattr("mcp_codesearch.singletons.cleanup_resources", cleanup)
    monkeypatch.delenv("NO_COLOR", raising=False)
    yield cleanup
    root.handlers[:] = handlers
    root.setLevel(level)


def _fake(monkeypatch, target: str, value: object = None, *, raises: BaseException | None = None):
    mock = AsyncMock(return_value=value, side_effect=raises)
    monkeypatch.setattr(target, mock)
    return mock


def _search_result(tmp_path, results=(), index=NOTE_INDEX, **fields: object) -> SearchOpResult:
    return SearchOpResult(path=str(tmp_path), index=index, results=list(results), **fields)


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _run_json_error(capsys, *argv: str) -> tuple[int, str, str]:
    """Run a command that must fail with ``--json``; returns status, code and message."""
    status, out, err = _run(capsys, *argv, "--json")
    assert err == ""
    payload = json.loads(out)
    assert list(payload) == ["error"]
    return status, payload["error"]["code"], payload["error"]["message"]


# --------------------------------------------------------------------------- #
# Import cost and isolation (fresh interpreters: this process already loaded mcp)
# --------------------------------------------------------------------------- #


def _probe(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    return proc.stdout.strip()


def test_cli_and_ops_do_not_import_mcp():
    out = _probe(
        "import sys, mcp_codesearch.cli, mcp_codesearch.cli_format\n"
        "import mcp_codesearch.ops.search, mcp_codesearch.ops.similar\n"
        "import mcp_codesearch.ops.indexing, mcp_codesearch.ops.collections\n"
        "import mcp_codesearch.ops.reports\n"
        "print('mcp' in sys.modules)"
    )
    assert out == "False"


@pytest.mark.parametrize(
    ("argv", "status"),
    [
        (["--help"], 0),
        (["--version"], 0),
        (["help"], 0),
        (["skill"], 0),
        (["skill", "--path"], 0),
        (["collections", "--help"], 0),
        (["collections", "rm"], 2),
        (["search", "--json"], 2),
        (["statsu"], 2),
    ],
)
def test_cold_commands_do_not_load_backends(argv, status):
    out = _probe(
        "import sys\nfrom mcp_codesearch import cli\n"
        f"code = cli.main({argv!r})\n"
        "print(code, sorted(m for m in ('qdrant_client', 'pydantic', 'httpx', 'mcp', 'asyncio')"
        " if m in sys.modules))"
    )
    assert out.splitlines()[-1] == f"{status} []"


def test_preview_does_not_load_the_vector_store(tmp_path):
    """It only lists files, but took as long to start as a search."""
    (tmp_path / "a.py").write_text("a = 1\n")
    out = _probe(
        "import sys\nfrom mcp_codesearch import cli\n"
        f"cli.main(['index', '--dry-run', '-p', {str(tmp_path)!r}])\n"
        "print(sorted(m for m in ('qdrant_client', 'tree_sitter', 'mcp') if m in sys.modules))"
    )
    assert "Total files: 1" in out and out.splitlines()[-1] == "[]"


# --------------------------------------------------------------------------- #
# Argument routing and parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["auth", "middleware"], ["search", "--", "auth", "middleware"]),
        (["-l", "python", "auth"], ["search", "-l", "python", "--", "auth"]),
        (["--", "status"], ["search", "--", "status"]),
        (["--json", "status"], ["--json", "status"]),
        (["-p", "status", "query"], ["search", "-p", "status", "--", "query"]),
        (["refs", "Foo"], ["refs", "Foo"]),
        (["--version"], ["--version"]),
        # The value of an option can follow a cluster that ends with it.
        (["foo", "-qn", "5"], ["search", "-qn", "5", "--", "foo"]),
        (["-qn", "5", "foo"], ["search", "-qn", "5", "--", "foo"]),
        (["foo", "-n5", "bar"], ["search", "-n5", "--", "foo", "bar"]),
        (["foo", "-vqlpython", "bar"], ["search", "-vqlpython", "--", "foo", "bar"]),
        (["foo", "-vq", "bar"], ["search", "-vq", "--", "foo", "bar"]),
        (["foo", "--limit=5", "bar"], ["search", "--limit=5", "--", "foo", "bar"]),
        (["-qp", "status", "foo"], ["search", "-qp", "status", "--", "foo"]),
        # Only on their own do these words stand for a command.
        (["help"], ["--help"]),
        (["ls"], ["collections", "ls"]),
        (["list", "--json"], ["collections", "ls", "--json"]),
        (["help", "me"], ["search", "--", "help", "me"]),
        (["list", "users"], ["search", "--", "list", "users"]),
        (["--", "help"], ["search", "--", "help"]),
        (["search", "-q", "ls"], ["search", "-q", "--", "ls"]),
    ],
)
def test_route_argv(argv, expected):
    assert cli.route_argv(argv) == expected


def _parse(*argv: str):
    return cli.build_parser().parse_args(cli.route_argv(list(argv)))


def test_global_flags_before_and_after_command():
    before = _parse("--json", "-q", "--no-color", "status")
    after = _parse("status", "--json", "-q", "--no-color")
    neither = _parse("status")
    for args in (before, after):
        assert (args.json, args.quiet, args.no_color) == (True, True, True)
    assert (neither.json, neither.quiet, neither.verbose) == (False, False, 0)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["-vv", "status"], 2),
        (["-v", "status", "-v"], 2),
        (["-v", "collections", "list", "-v"], 2),
        (["-v", "collections", "-v", "list", "-vv"], 4),
        (["status"], 0),
    ],
)
def test_verbosity_accumulates_across_parser_levels(argv, expected, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_run_backend_command", lambda args: seen.append(args) or 0)
    assert cli.main(argv) == 0
    assert seen[0].verbose == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["collections", "retire", "f" * 64, "--a"],
        ["collections", "cleanup", "--app"],
        ["index", "--fo"],
        ["--js", "status"],
        ["status", "--qui"],
    ],
)
def test_option_abbreviations_are_rejected(argv, capsys):
    assert _run(capsys, *argv)[:2] == (2, "")


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["auth", "-path:test", "-n", "5"], ["search", "-n", "5", "--", "auth", "-path:test"]),
        (["-path:test", "auth"], ["search", "--", "-path:test", "auth"]),
        (["-PATH:test", "auth"], ["search", "--", "-PATH:test", "auth"]),
        (["auth", "-path:"], ["search", "--", "auth", "-path:"]),
        (
            ["auth", "--prefix", "src", "-path:test"],
            ["search", "--prefix", "src", "--", "auth", "-path:test"],
        ),
        (["--since", "status", "x"], ["search", "--since", "status", "--", "x"]),
        (
            ["search", "x", "--since", "main", "-path:t"],
            ["search", "--since", "main", "--", "x", "-path:t"],
        ),
        (["search", "--", "-path:t"], ["search", "--", "-path:t"]),
        (["refs", "-path:t"], ["refs", "-path:t"]),
    ],
)
def test_exclude_query_tokens_are_not_options(argv, expected):
    assert cli.route_argv(argv) == expected


def test_exclude_query_token_reaches_search(monkeypatch, capsys, tmp_path):
    run = _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", _search_result(tmp_path))
    code, _out, _err = _run(capsys, "auth", "-path:test", "-n", "5", "-q")
    assert code == 0
    assert run.await_args.args[0] == "auth -path:test"
    assert run.await_args.kwargs["limit"] == 5


def test_intermixed_options_and_query_tokens_in_search(monkeypatch, capsys, tmp_path):
    run = _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", _search_result(tmp_path))
    code, _out, _err = _run(capsys, "auth", "--prefix", "src", "-path:test", "-n", "5", "-q")
    assert code == 0
    assert run.await_args.args[0] == "auth -path:test"
    assert run.await_args.kwargs["path_prefix"] == "src"
    assert run.await_args.kwargs["limit"] == 5


def _changed(tmp_path, changed=("a.py",), **fields: object) -> ChangedSearchOpResult:
    fields = {"since": "main", "searched_files": len(changed), **fields}
    return ChangedSearchOpResult(path=str(tmp_path), changed_files=set(changed), **fields)


def test_intermixed_options_and_query_tokens_in_changed(monkeypatch, capsys, tmp_path):
    run = _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", _changed(tmp_path))
    code, _out, _err = _run(capsys, "search", "auth", "--since", "main", "-path:test", "-q")
    assert code == 0
    assert run.await_args.args[0] == "auth -path:test"
    assert run.await_args.kwargs["since"] == "main"


def test_trailing_option_missing_value_does_not_steal_query(capsys):
    code, out, _err = _run(capsys, "auth", "--prefix")
    assert (code, out) == (2, "")


def test_search_options_and_multi_repo():
    args = _parse("-p", "a", "-p", "b", "--global", "rate", "limit", "--exclude", "t")
    assert (args.command, args.query, args.path) == ("search", ["rate", "limit"], ["a", "b"])
    assert args.global_rank and args.exclude == ["t"]
    assert (args.mode, args.limit, args.lang) == ("both", 10, None)
    assert _parse("q", "--language", "go", "-n", "3").lang == "go"


def test_collections_defaults_to_list():
    assert _parse("collections").action is None
    args = _parse("collections", "retire", "f" * 64, "--apply", "--json")
    assert (args.action, args.apply, args.json) == ("retire", True, True)


@pytest.mark.parametrize(
    "argv",
    [
        ["-n", "0", "q"],
        ["search", "q", "-m", "bogus"],
        ["collections", "delete"],
        ["status", "--x"],
    ],
)
def test_usage_errors_exit_2(argv, capsys):
    code, out, _err = _run(capsys, *argv)
    assert code == 2 and out == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["-n", "0", "q"],
        ["q", "-f", "json", "--bogus"],
        ["q", "--format=json", "-m", "bogus"],
        ["q", "-qfjson", "--bogus"],
        ["collections", "rm"],
        ["index", "--dry-run", "--force"],
        [],
    ],
)
def test_usage_errors_are_json_if_asked_for(argv, capsys):
    """Scripts read stdout, where these errors used to leave nothing at all."""
    status, code, message = _run_json_error(capsys, *argv)
    assert (status, code) == (2, "invalid_input") and message


@pytest.mark.parametrize("option", ["-fjson", "-f=json", "-qfjson", "-qf json", "--format json"])
def test_json_format_is_recognized_however_it_is_written(option, capsys):
    code, out, err = _run(capsys, "q", *option.split(), "--bogus")
    assert (code, err) == (2, "") and json.loads(out)["error"]["code"] == "invalid_input"


def test_json_after_the_separator_is_part_of_the_query(capsys):
    code, out, err = _run(capsys, "-n", "0", "--", "--json")
    assert (code, out) == (2, "") and "expected a positive integer" in err


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["statsu"], "status"),
        (["stauts", "-p", "repo"], "status"),
        (["indx"], "index"),
        (["Serach"], "search"),
        (["similr", "-q"], "similar"),
        (["skil"], "skill"),
        (["collection"], "collections"),
        (["collection", "ls"], "collections"),
        (["colections", "rm", "-p", "repo"], "collections"),
        (["statsu", "-vqp", "mn"], "status"),  # the value is not -m and -n
        (["statsu", "-pfl"], "status"),
    ],
)
def test_mistyped_command_does_not_index_anything(argv, command, monkeypatch, capsys):
    """A typo used to be searched for, and the current directory indexed for that."""
    monkeypatch.setattr(cli, "_run_backend_command", MagicMock(side_effect=AssertionError))
    code, out, err = _run(capsys, *argv)
    assert (code, out) == (2, "")
    assert f"did you mean {command!r}?" in err and f"codesearch -- {argv[0]}" in err
    status, error_code, message = _run_json_error(capsys, *argv)
    assert (status, error_code) == (2, "invalid_input") and command in message


@pytest.mark.parametrize(
    "argv",
    [
        # Words that are merely similar to a command
        ["indexer"],
        ["research"],
        ["similarity"],
        ["state"],
        ["static"],
        ["connections"],
        ["tcp"],
        ["map"],
        ["skip"],
        ["retry"],
        # A command that was spelled right, or a search that was asked for
        ["status"],
        ["index"],
        ["--", "statsu"],
        ["search", "statsu"],
        ["statsu", "-n", "5"],
        ["statsu", "-n5"],
        ["statsu", "-n=5"],
        ["statsu", "-qn", "5"],
        ["-vqn5", "statsu"],
        ["statsu", "-qlpython"],
        ["statsu", "--prefix=src"],
        ["statsu", "--files"],
        ["statsu", "command", "typo"],
        ["collection", "of", "items"],
    ],
)
def test_other_words_are_searched_for(argv):
    assert cli._mistyped_command(argv) is None


def test_empty_argv_prints_usage(capsys):
    code, out, err = _run(capsys)
    assert code == 2 and out == "" and "usage: codesearch" in err


def test_version_and_help(capsys):
    assert _run(capsys, "--version")[:2] == (0, f"codesearch {__version__}\n")
    code, out, _ = _run(capsys, "--help")
    assert code == 0 and "Exit status" in out
    advertised = {line.split()[0] for line in out.splitlines() if line.startswith("    ")}
    assert advertised == {
        "search",
        "similar",
        "refs",
        "index",
        "status",
        "collections",
        "mcp",
        "skill",
    }
    for old in ("changed", "preview", "vocab"):
        assert _parse(old).query == [old]


# --------------------------------------------------------------------------- #
# Search output contracts
# --------------------------------------------------------------------------- #


def test_search_json_is_strict_with_notes_on_stderr(monkeypatch, capsys, tmp_path):
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_code_search",
        _search_result(
            tmp_path, [_result()], truncated=True, warning="W", inferred_language="typescript"
        ),
    )
    code, out, err = _run(capsys, "auth", "middleware", "--json")
    assert code == 0
    payload = json.loads(out)
    assert list(payload) == ["results", "truncated", "notes", "path", "query"]
    assert payload["query"] == "auth middleware" and payload["path"] == str(tmp_path)
    assert payload["truncated"] is True
    assert payload["notes"][:2] == ["W", NOTE_INDEX.note]
    assert payload["results"][0]["file"] == str(tmp_path / "src/a.py")
    for note in ("W", "indexed 3 files", "-l typescript", "only the first 1 results"):
        assert note in err


def test_search_zero_hits_json_and_quiet(monkeypatch, capsys, tmp_path):
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_code_search",
        _search_result(tmp_path, [], IndexInfo()),
    )
    code, out, err = _run(capsys, "search", "nothing", "-f", "json", "-q")
    assert code == 0 and err == ""
    assert json.loads(out) == {
        "results": [],
        "truncated": False,
        "notes": ["no results"],
        "path": str(tmp_path),
        "query": "nothing",
    }


def test_search_text_output(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    file_hit = _result("README.md", point_type="file", summary="Project\nreadme", line_count=9)
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_code_search",
        _search_result(tmp_path, [_result(), file_hit]),
    )
    code, out, err = _run(capsys, "auth")
    assert code == 0
    assert out == (
        "src/a.py:3-5  [function: handle]  (score 0.89)\n"
        "  3  def handle():\n"
        "  4      return 1\n"
        "\n"
        "README.md  [file: python, 9 lines]  (score 0.89)\n"
        "    Project readme\n"
        "\n"
    )
    assert "first" not in err  # nothing was left out


def test_search_files_mode_lists_unique_paths(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    hits = [_result("a.py"), _result("a.py", start_line=9), _result("b.py")]
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", _search_result(tmp_path, hits))
    code, out, _ = _run(capsys, "q", "--files")
    assert (code, out) == (0, "a.py\nb.py\n")


def test_search_in_a_subdirectory_names_the_index_it_used(monkeypatch, capsys, tmp_path):
    result = _search_result(tmp_path, [_result()], IndexInfo(), prefix="src")
    run = _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", result)
    _code, _out, err = _run(capsys, "q", "-p", "some/src")
    assert run.await_args.kwargs["path"] == "some/src"  # resolved by the operation
    assert err == f"Note: using the index of {tmp_path} for src/\n"


def test_color_rules(monkeypatch, capsys):
    tty = MagicMock()
    tty.isatty.return_value = True
    assert use_color(False, tty)
    assert not use_color(True, tty)
    assert not use_color(False, io.StringIO())
    monkeypatch.setenv("NO_COLOR", "1")
    assert not use_color(False, tty)
    Printer(color=True).hits([Hit("/r", _result())])
    assert "\x1b[35m" in capsys.readouterr().out


def test_indexed_text_cannot_control_the_terminal(capsys):
    """Paths and code are untrusted; only the printer may add escape sequences."""
    evil = "x\x1b]0;title\x07\x1b[31mred\x9b2J\u202e.py"
    hits = [
        Hit("/r", _result(evil, name=evil, content=evil)),
        Hit("/r", _result(evil, point_type="file", summary=evil)),
    ]
    for printer in (Printer(), Printer(fmt="markdown"), Printer(files_only=True)):
        printer.hits(hits)
    printer.heading(evil)
    printer.note(evil)
    printed = capsys.readouterr()
    assert "xred.py" in printed.out
    assert not any(char in printed.out + printed.err for char in "\x1b\x07\x9b\u202e")


def test_snippet_lines_are_numbered_like_the_file(capsys):
    """Python's splitlines() also breaks lines at form feeds, which old sources contain."""
    Printer().hits([Hit("/r", _result(content="a\n\x0cb\r\nc", start_line=9, end_line=11))])
    assert "   9  a\n  10  b\n  11  c\n" in capsys.readouterr().out


def test_markdown_fence_outgrows_the_code(capsys):
    code = "```sh\nls\n```"
    Printer(fmt="markdown").hits([Hit("/r", _result(content=code, language="markdown"))])
    assert f"````markdown\n{code}\n````\n" in capsys.readouterr().out


def test_multi_repo_grouped(monkeypatch, capsys, tmp_path):
    sections = [
        MultiSearchSection(path="/abs/a", source="a", index=NOTE_INDEX, results=[_result()]),
        MultiSearchSection(path="b", source="b", error=OpError("offline", "qdrant_error")),
    ]
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(False, sections, truncated=True, warning="W"),
    )
    code, out, err = _run(capsys, "q", "-p", "a", "-p", "b", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["truncated"] is True
    (result,) = payload["results"]
    assert (result["source"], result["file"]) == ("a", "/abs/a/src/a.py")
    assert payload["skipped"] == [{"path": "b", "error": "offline"}]
    assert payload["notes"] == ["W", f"a: {NOTE_INDEX.note}", "skipped b: offline"]
    assert "skipped b: offline" in err
    assert run.await_args.args == ("q", ["a", "b"])
    assert run.await_args.kwargs["global_ranking"] is False
    code, out, _err = _run(capsys, "q", "-p", "a", "-p", "b")
    assert out.startswith("==> a <==\n\n/abs/a/src/a.py:3-5") and "==> b" not in out


def test_multi_repo_global_json(monkeypatch, capsys):
    hits = [GlobalSearchHit(1, "a", "/abs/a", 0.016, _result())]
    sections = [
        MultiSearchSection(path="/abs/a", source="a"),
        MultiSearchSection(path="b", source="b", error=OpError("down", "embedding_service_error")),
    ]
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(True, sections, hits=hits),
    )
    code, out, err = _run(capsys, "q", "-p", "a", "-p", "b", "--global", "--json")
    payload = json.loads(out)
    assert code == 0
    (result,) = payload["results"]
    assert (result["rank"], result["source"], result["rrf_score"]) == (1, "a", 0.016)
    assert result["file"] == "/abs/a/src/a.py"
    assert payload["skipped"] == [{"path": "b", "error": "down"}]
    assert "skipped b" in err


@pytest.mark.parametrize("fmt", ["text", "markdown"])
def test_global_ranking_shows_rank_instead_of_incomparable_scores(fmt, monkeypatch, capsys):
    hits = [GlobalSearchHit(1, "a", "/abs/a", 0.016, _result())]
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(True, [], hits=hits),
    )
    code, out, _ = _run(capsys, "q", "-p", "a", "-p", "b", "--global", "-f", fmt)
    assert code == 0 and "rank 1" in out and "score" not in out


@pytest.mark.parametrize("option", [("--prefix", "src"), ("--exclude", "t"), ("--since", "main")])
def test_multi_repo_rejects_single_repo_filters(option, capsys):
    status, code, message = _run_json_error(capsys, "q", "-p", "a", "-p", "b", *option)
    assert (status, code) == (2, "invalid_input") and option[0] in message


def test_changed_json_includes_counts_and_reason(monkeypatch, capsys, tmp_path):
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_changed",
        _changed(tmp_path, index=NOTE_INDEX),
    )
    code, out, err = _run(capsys, "search", "retry", "--since", "main", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["results"] == []
    assert (payload["since"], payload["changed_files"]) == ("main", 1)
    assert "codesearch index --force" in payload["notes"][-1]
    assert "No matches" in err


def test_changed_without_changes(monkeypatch, capsys, tmp_path):
    result = _changed(tmp_path, changed=(), since="HEAD~10")
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", result)
    code, out, err = _run(capsys, "x", "--since", "HEAD~10")
    assert (code, out) == (0, "") and "No files changed since 'HEAD~10'" in err


def test_since_combines_with_every_filter(monkeypatch, capsys, tmp_path):
    """These options used to be rejected together with --since."""
    run = _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", _changed(tmp_path))
    options = "-p repo -l python --prefix src --exclude test --exclude gen -m chunk -n 3".split()
    assert _run(capsys, "q", "--since", "3.days.ago", *options, "--global")[0] == 0
    run.assert_awaited_once_with(
        "q",
        since="3.days.ago",
        path="repo",
        language="python",
        path_prefix="src",
        exclude_paths=["test", "gen"],
        mode="chunk",
        limit=3,
    )


@pytest.mark.parametrize("source", ["inline", "file", "stdin", "dash"])
def test_similar_snippet_sources(source, monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.similar.run_find_similar",
        _search_result(tmp_path, [_result()], IndexInfo(), warning="keyword only"),
    )
    snippet = tmp_path / "s.py"
    snippet.write_text("def x(): pass")
    monkeypatch.setattr(sys, "stdin", io.StringIO("def x(): pass"))
    argv = {
        "inline": ["similar", "def x(): pass"],
        "file": ["similar", "-F", str(snippet)],
        "stdin": ["similar"],
        "dash": ["similar", "-"],
    }[source]
    code, out, err = _run(capsys, *argv, "--json", "--include-self")
    assert code == 0 and json.loads(out)["notes"] == ["keyword only"]
    assert run.await_args.args == ("def x(): pass", None)
    assert run.await_args.kwargs["exclude_self"] is False
    assert run.await_args.kwargs["source"] == (str(snippet) if source == "file" else None)
    assert "keyword only" in err


def test_similar_snippet_conflicts(monkeypatch, capsys, tmp_path):
    snippet = tmp_path / "s.py"
    snippet.write_text("x")
    assert _run(capsys, "similar", "code", "-F", str(snippet))[0] == 2
    assert _run(capsys, "similar", "-F", str(tmp_path / "missing.py"))[0] == 2


def test_refs_json(monkeypatch, capsys, tmp_path):
    result = ReferencesOpResult(path=str(tmp_path), symbol="Widget")
    run = _fake(monkeypatch, "mcp_codesearch.ops.similar.run_find_references", result)
    code, out, err = _run(capsys, "refs", "Widget", "--include-definition", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["results"] == [] and payload["symbol"] == "Widget"
    assert run.await_args.kwargs == {"limit": 20, "include_definition": True}
    assert payload["notes"] == ["no references found for 'Widget'"]
    assert "no references found" in err


# --------------------------------------------------------------------------- #
# Management commands
# --------------------------------------------------------------------------- #


def test_status_json_and_explicit_path(monkeypatch, capsys):
    fields = "model dimension namespace active_embedding_profile fingerprint document_fingerprint"
    identity = dict.fromkeys(fields.split(), "x")
    status = {"indexed": False, "path": "/p", "embedding_identity": identity}
    run = _fake(monkeypatch, "mcp_codesearch.ops.indexing.run_index_status", status)
    code, out, _ = _run(capsys, "status", "-p", status["path"], "--json")
    assert code == 0 and json.loads(out) == status
    assert run.await_args.args == ("/p",)
    text = _run(capsys, "status", "-p", status["path"])[1]
    assert text.startswith("Not indexed: /p\nRun 'codesearch index' to index it.\n")
    status["updating"] = True
    text = _run(capsys, "status", "-p", status["path"])[1]
    assert text.startswith("Not indexed: /p\nAnother process has just begun to index it.\n")


def test_index_text_and_json(monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.indexing.run_index",
        IndexOpResult(str(tmp_path), False, 0, 0, None),
    )
    code, out, _ = _run(capsys, "index")
    assert (code, out) == (0, f"Index up to date: {tmp_path}\n")
    run.return_value = IndexOpResult(str(tmp_path), True, 3, 9, STATS)
    code, out, _ = _run(capsys, "index", "--force", "--json")
    payload = json.loads(out)
    assert payload["force"] is True and payload["stats"]["chunks_indexed"] == 9
    assert (payload["path"], payload["files_indexed"]) == (str(tmp_path), 3)
    assert run.await_args.kwargs == {"force": True}


def test_preview_json(monkeypatch, capsys, tmp_path):
    result = PreviewOpResult(str(tmp_path), 3, 30, {"python": ["b.py", "a.py"], "go": ["m.go"]})
    _fake(monkeypatch, "mcp_codesearch.ops.indexing.run_preview_index", result)
    code, out, err = _run(capsys, "index", "--dry-run", "--show-files", "-n", "2", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["languages"] == {"python": 2, "go": 1}
    assert payload["results"] == ["a.py", "b.py"] and payload["truncated"] is True
    assert "only the first 2 files" in err
    code, out, err = _run(capsys, "index", "--dry-run", "--json")
    assert "results" not in json.loads(out) and err == ""


@pytest.mark.parametrize(
    "options",
    [
        ("--dry-run", "--force"),
        ("--dry-run", "--repair-vocab"),
        ("--force", "--repair-vocab"),
        ("--show-files",),
        ("-n", "4"),
        ("--apply",),
        ("--full",),
        ("--repair-vocab", "-p", "."),
    ],
)
def test_index_rejects_incompatible_options(options, monkeypatch, capsys):
    handlers = [
        _fake(monkeypatch, f"mcp_codesearch.ops.indexing.{name}")
        for name in ("run_index", "run_preview_index", "run_repair_vocabulary")
    ]
    assert _run_json_error(capsys, "index", *options)[:2] == (2, "invalid_input")
    for handler in handlers:
        handler.assert_not_awaited()


@pytest.mark.parametrize(
    "argv", [["collections"], ["collections", "ls"], ["collections", "list"], ["ls"], ["list"]]
)
def test_collections_list(argv, monkeypatch, capsys):
    entries = [CollectionEntry("c1", None, "orphan"), CollectionEntry("c0", "/old", "retained")]
    _fake(monkeypatch, "mcp_codesearch.ops.collections.run_list_collections", entries)
    code, out, _ = _run(capsys, *argv)
    assert code == 0 and "'codesearch collections cleanup'" in out and "c0: /old" in out
    code, out, _ = _run(capsys, *argv, "--json")
    assert json.loads(out) == {
        "results": [
            {"name": "c1", "path": None, "state": "orphan"},
            {"name": "c0", "path": "/old", "state": "retained"},
        ],
        "truncated": False,
        "notes": [],
    }


@pytest.mark.parametrize("action", ["rm", "delete"])
@pytest.mark.parametrize(
    ("target", "arguments"),
    [
        (["/repo"], ("/repo", None)),
        (["-p", "/repo"], ("/repo", None)),
        (["--path", "/repo"], ("/repo", None)),
        (["--id", "csg_x"], (None, "csg_x")),
        ([""], ("", None)),  # for the operation to reject
    ],
)
def test_collections_delete(action, target, arguments, monkeypatch, capsys):
    result = DeleteCollectionResult("/repo", "csg_x", by_id=False, deleted=True)
    run = _fake(monkeypatch, "mcp_codesearch.ops.collections.run_delete_collection", result)
    code, out, _ = _run(capsys, "collections", action, *target)
    assert (code, out) == (0, "Deleted the index of /repo\n")
    run.assert_awaited_once_with(*arguments)
    _code, out, _ = _run(capsys, "collections", action, *target, "--json")
    assert json.loads(out) == vars(result)


@pytest.mark.parametrize("target", [["/a", "-p", "/b"], ["/a", "--id", "c"], ["-p", "/a", "/b"]])
def test_collections_delete_takes_one_target(target, capsys):
    assert _run_json_error(capsys, "collections", "rm", *target)[:2] == (2, "invalid_input")


def test_collections_cleanup_and_retire(monkeypatch, capsys):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.collections.run_cleanup_orphans",
        CleanupOrphansResult(total=2, valid=["a"], deleted=["b"]),
    )
    code, out, _ = _run(capsys, "collections", "cleanup", "--apply", "--json")
    assert code == 0 and json.loads(out)["deleted"] == ["b"]
    assert run.await_args.kwargs == {"dry_run": False}
    run.return_value = CleanupOrphansResult(total=2, dry_run=True, valid=["a"], orphans=["b"])
    code, out, _ = _run(capsys, "collections", "cleanup")
    assert code == 0 and "Dry run: would delete 1" in out and "--apply" in out
    assert run.await_args.kwargs == {"dry_run": True}

    plan = {
        "collections": ["c"],
        "vocabulary_files": [],
        "journal": {"index_intents": 0, "journal_metadata": 0},
        "complete": False,
        "deleted_collections": [],
        "skipped_collections": [],
    }
    retire = _fake(
        monkeypatch, "mcp_codesearch.ops.collections.run_retire_embedding_generation", plan
    )
    code, out, _ = _run(capsys, "collections", "retire", "f" * 64)
    assert code == 0 and "Rerun with --apply to delete." in out
    assert retire.await_args.kwargs == {"dry_run": True}


def test_vocab_json(monkeypatch, capsys):
    run = _fake(
        monkeypatch, "mcp_codesearch.ops.indexing.run_repair_vocabulary", VocabularyRepairStats()
    )
    code, out, _ = _run(capsys, "index", "--repair-vocab", "--full", "--json")
    assert code == 0 and json.loads(out)["repair"] is False
    run.assert_awaited_once_with(repair=False, full=True)


# --------------------------------------------------------------------------- #
# Errors, exit codes, lifecycle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (OpError("bad input", "invalid_input"), 2, "invalid_input"),
        (OpError("no such index", "not_found"), 1, "not_found"),
        (EmbeddingInputTooLongError(0, "query", 9000, 8192, "tokens"), 2, "invalid_input"),
        (EmbeddingInputRejectedError(400, "too many tokens"), 2, "invalid_input"),
        (EmbeddingRequestTooLargeError("rejected (413)"), 2, "invalid_input"),
        (EmbeddingServiceError("rejected"), 1, "embedding_service_error"),
        (QdrantConnectionError("refused"), 1, "qdrant_error"),
        (IndexBusyError("another process is updating this index"), 1, "conflict"),
        (RuntimeError("kaput"), 1, "internal_error"),
    ],
)
def test_errors_have_a_code_and_a_status(error, status, code, monkeypatch, capsys, _isolate):
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", raises=error)
    assert _run_json_error(capsys, "q")[:2] == (status, code)
    _isolate.assert_awaited_once()
    assert _run(capsys, "q", "-f", "json")[0] == status
    status_text, out, err = _run(capsys, "q")
    assert (status_text, out) == (status, "")
    assert err.startswith("Error: ") and str(error) in err


def test_interrupt_exits_130(monkeypatch, capsys, _isolate):
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", raises=KeyboardInterrupt())
    assert _run(capsys, "q", "--json")[0] == 130
    _isolate.assert_awaited_once()


@pytest.mark.parametrize(
    "argv", [["--help"], ["skill"], ["ls", "--json"], ["ls"], ["index", "--dry-run"]]
)
def test_closed_pipe_ends_quietly(argv, tmp_path):
    """As in ``codesearch ... | head -1``, which used to end in a traceback."""
    for i in range(200):
        (tmp_path / f"{i}.py").write_text("x = 1\n")
    code = (
        "import sys\n"
        "from unittest.mock import AsyncMock\n"
        "from mcp_codesearch import cli\n"
        "from mcp_codesearch.ops import collections\n"
        "from mcp_codesearch.ops.models import CollectionEntry\n"
        "entries = [CollectionEntry('c' * 80, '/p', 'valid')] * 5000\n"
        "collections.run_list_collections = AsyncMock(return_value=entries)\n"
        "sys.stdin.readline()\n"  # the reader has gone by now
        f"sys.exit(cli.main({argv!r}))"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    process.stdout.close()
    process.stdin.write("\n")
    process.stdin.close()
    err = process.stderr.read()
    process.stderr.close()
    assert (process.wait(timeout=60), err) == (0, "")


def test_skill_prints_bundled_guide(capsys):
    code, out, _ = _run(capsys, "skill")
    assert code == 0 and out.startswith("---\nname: codesearch\n")
    code, out, _ = _run(capsys, "skill", "--path")
    assert code == 0 and out.strip().endswith("SKILL.md")


def test_skill_and_help_describe_exact_phrases_for_a_shell(capsys):
    """Without quotes of their own, the shell removes those that make a phrase exact."""
    for argv in (["skill"], ["--help"]):
        assert "'\"exact phrase\"'" in _run(capsys, *argv)[1]


def _hide_mcp(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mcp_codesearch.server":
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_mcp_command_without_mcp_package(monkeypatch, capsys):
    _hide_mcp(monkeypatch)
    code, out, err = _run(capsys, "mcp")
    assert (code, out) == (2, "") and "pip install mcp" in err


def test_mcp_command_runs_server(monkeypatch):
    server_main = MagicMock()
    monkeypatch.setattr("mcp_codesearch.server.main", server_main)
    assert cli.main(["mcp"]) == 0
    server_main.assert_called_once()


def test_mcp_codesearch_entry_without_mcp_package(monkeypatch, capsys):
    _hide_mcp(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        entry.main([])
    assert exc.value.code == 2 and "pip install mcp" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Review regressions
# --------------------------------------------------------------------------- #


class _RecordingStdin(io.StringIO):
    loop_running: bool | None = None

    def isatty(self) -> bool:
        return False

    def read(self, *args: object) -> str:
        try:
            asyncio.get_running_loop()
            type(self).loop_running = True
        except RuntimeError:
            type(self).loop_running = False
        return "def x(): pass"


def test_similar_reads_stdin_before_the_event_loop(monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch, "mcp_codesearch.ops.similar.run_find_similar", _search_result(tmp_path)
    )
    monkeypatch.setattr(sys, "stdin", _RecordingStdin())
    assert _run(capsys, "similar", "-q")[0] == 0
    assert _RecordingStdin.loop_running is False
    assert run.await_args.args[0] == "def x(): pass"


def test_similar_ctrl_c_while_reading_stdin(monkeypatch, capsys, _isolate):
    stdin = MagicMock()
    stdin.isatty.return_value = False
    stdin.read.side_effect = KeyboardInterrupt
    monkeypatch.setattr(sys, "stdin", stdin)
    run = _fake(monkeypatch, "mcp_codesearch.ops.similar.run_find_similar")
    assert _run(capsys, "similar") == (130, "", "")
    run.assert_not_awaited()


@pytest.mark.parametrize(
    "argv",
    [
        ["status", "/a", "-p", "/b"],
        ["index", "/a", "--path", "/b"],
        ["index", "--dry-run", "-p", ""],
        ["status", ""],
        ["status", "-p", " "],
        ["search", "q", "-p", ""],
        ["search", "q", "-p", "", "-p", "x"],
        ["search", "q", "-p", "/no/such/directory"],
        ["refs", "Foo", "-p", ""],
        ["similar", "x", "-p", ""],
        ["collections", "rm", ""],
    ],
)
def test_conflicting_or_empty_paths_exit_2(argv, monkeypatch, capsys):
    """Before any backend is contacted."""
    for name in ("storage", "embedder", "indexing_service", "search_service"):
        _fake(
            monkeypatch,
            f"mcp_codesearch.singletons.get_{name}",
            raises=AssertionError("reached backend"),
        )
    code, out, err = _run(capsys, *argv)
    assert (code, out) == (2, "") and "reached backend" not in err


def test_json_replaces_non_finite_scores(monkeypatch, capsys, tmp_path):
    hits = [_result(score=float("nan")), _result("b.py", score=float("inf"))]
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", _search_result(tmp_path, hits))
    code, out, _ = _run(capsys, "q", "--json", "-q")
    assert code == 0
    assert [r["score"] for r in json.loads(out)["results"]] == [None, None]


def test_output_survives_undecodable_file_names(monkeypatch):
    out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")  # strict, like a real stdout
    monkeypatch.setattr(sys, "stdout", out)
    hit = Hit("/r", _result("bad\udcff.py", score=float("nan")))
    for printer in (Printer(), Printer(fmt="json"), Printer(files_only=True)):
        printer.found([hit], truncated=False, notes=[])
    out.flush()
    text = out.buffer.getvalue().decode("utf-8")  # type: ignore[attr-defined]
    assert text.count("bad\ufffd.py") == 4 and '"score": null' in text


def test_errors_of_several_lines_stay_readable(monkeypatch, capsys):
    error = OpError("first\n  second", "internal_error")
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", raises=error)
    assert _run(capsys, "q", "--since", "HEAD~10") == (1, "", "Error: first\n  second\n")
