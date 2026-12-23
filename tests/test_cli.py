"""Tests for the ``codesearch`` command line.

Operations are replaced with fakes, so these exercise argument handling, output
contracts, exit codes, and lifecycle without any backend.
"""

from __future__ import annotations

import builtins
import io
import json
import logging
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_codesearch import __version__, cli
from mcp_codesearch.cli_format import Hit, Printer, use_color
from mcp_codesearch.ops.models import (
    ChangedSearchOpResult,
    CleanupOrphansResult,
    CollectionEntry,
    CollectionsListResult,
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
    SimilarOpResult,
)
from mcp_codesearch.services.indexing_service import IndexingStats, VocabularyRepairStats
from mcp_codesearch.services.search_service import SearchResponse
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
def _isolate(monkeypatch, tmp_path):
    """Restore logging, stub backend cleanup, and pin the git-root lookup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    cleanup = AsyncMock()
    monkeypatch.setattr("mcp_codesearch.singletons.cleanup_resources", cleanup)
    monkeypatch.setattr(cli, "resolve_target_path", lambda p: p or str(tmp_path))
    monkeypatch.delenv("NO_COLOR", raising=False)
    yield cleanup
    root.handlers[:] = handlers
    root.setLevel(level)


def _fake(monkeypatch, target: str, value: object = None, *, raises: BaseException | None = None):
    mock = AsyncMock(return_value=value, side_effect=raises)
    monkeypatch.setattr(target, mock)
    return mock


def _search_result(tmp_path, results=None, index=NOTE_INDEX, lang="typescript"):
    response = SearchResponse(
        formatted_output="", raw_results=results or [], inferred_language=lang
    )
    return SearchOpResult(str(tmp_path), index, response)


def _run(capsys, *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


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


@pytest.mark.parametrize("argv", [["--help"], ["--version"], ["skill"], ["skill", "--path"]])
def test_cold_commands_do_not_load_backends(argv):
    out = _probe(
        "import sys\nfrom mcp_codesearch import cli\n"
        f"code = cli.main({argv!r})\n"
        "print(code, sorted(m for m in ('qdrant_client', 'vector_core', 'mcp', 'asyncio')"
        " if m in sys.modules))"
    )
    assert out.splitlines()[-1] == "0 []"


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


def test_intermixed_options_and_query_tokens_in_changed(monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_changed",
        ChangedSearchOpResult(str(tmp_path), "main", {"a.py"}),
    )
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


def test_empty_argv_prints_usage(capsys):
    code, out, err = _run(capsys)
    assert code == 2 and out == "" and "usage: codesearch" in err


def test_version_and_help(capsys):
    assert _run(capsys, "--version")[:2] == (0, f"codesearch {__version__}\n")
    code, out, _ = _run(capsys, "--help")
    assert code == 0 and "Exit status" in out
    advertised = {line.split()[0] for line in out.splitlines() if line.startswith("    ")}
    assert advertised == {
        "search", "similar", "refs", "index", "status", "collections", "mcp", "skill"
    }
    for old in ("changed", "preview", "vocab"):
        assert _parse(old).query == [old]


# --------------------------------------------------------------------------- #
# Search output contracts
# --------------------------------------------------------------------------- #


def test_search_json_is_strict_with_notes_on_stderr(monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_code_search",
        _search_result(tmp_path, [_result()]),
    )
    code, out, err = _run(capsys, "auth", "middleware", "--json")
    assert code == 0
    payload = json.loads(out)
    assert payload["query"] == "auth middleware"
    assert payload["index_note"].startswith("indexed 3 files")
    assert payload["language_hint"] == "typescript"
    assert payload["results"][0]["file"] == str(tmp_path / "src/a.py")
    assert "indexed 3 files" in err and "-l typescript" in err
    assert run.await_args.kwargs["use_cache"] is False


def test_search_zero_hits_json_and_quiet(monkeypatch, capsys, tmp_path):
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_code_search",
        _search_result(tmp_path, [], IndexInfo(), None),
    )
    code, out, err = _run(capsys, "search", "nothing", "-f", "json", "-q")
    assert code == 0 and err == ""
    assert json.loads(out) == {
        "query": "nothing",
        "path": str(tmp_path),
        "index_note": None,
        "language_hint": None,
        "results": [],
    }


def test_search_text_output(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    file_hit = _result("README.md", point_type="file", summary="Project\nreadme", line_count=9)
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_code_search",
        _search_result(tmp_path, [_result(), file_hit]),
    )
    code, out, _ = _run(capsys, "auth")
    assert code == 0
    assert "src/a.py:3-5  [function: handle]  (score 0.89)" in out
    assert "  3  def handle():" in out and "  4      return 1" in out
    assert "README.md  [file: python, 9 lines]" in out and "    Project readme" in out
    assert "\x1b[" not in out


def test_search_files_mode_lists_unique_paths(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    hits = [_result("a.py"), _result("a.py", start_line=9), _result("b.py")]
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", _search_result(tmp_path, hits))
    code, out, _ = _run(capsys, "q", "--files")
    assert (code, out) == (0, "a.py\nb.py\n")


def test_color_rules(monkeypatch):
    tty = MagicMock()
    tty.isatty.return_value = True
    assert use_color(False, tty)
    assert not use_color(True, tty)
    assert not use_color(False, io.StringIO())
    monkeypatch.setenv("NO_COLOR", "1")
    assert not use_color(False, tty)
    buffer = io.StringIO()
    Printer(color=True, out=buffer).hits([Hit("/r", _result())])
    assert "\x1b[35m" in buffer.getvalue()


def test_multi_repo_grouped_json(monkeypatch, capsys, tmp_path):
    sections = [
        MultiSearchSection("a", "/abs/a", NOTE_INDEX, [_result()]),
        MultiSearchSection("b", "/abs/b", error=OpError("offline", "unavailable")),
    ]
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(False, sections=sections),
    )
    code, out, err = _run(capsys, "q", "-p", "a", "-p", "b", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["global"] is False
    assert [s["error"] for s in payload["sections"]] == [None, "offline"]
    assert payload["sections"][0]["results"][0]["file"] == "/abs/a/src/a.py"
    assert "b: offline" in err
    assert run.await_args.kwargs["global_ranking"] is False


def test_multi_repo_global_json(monkeypatch, capsys):
    hits = [GlobalSearchHit(1, "a", "/abs/a", 0.016, _result())]
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(True, hits=hits, skipped=[("b", "embedding service unavailable")]),
    )
    code, out, err = _run(capsys, "q", "-p", "a", "-p", "b", "--global", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["global"] is True
    assert payload["results"][0]["rank"] == 1 and payload["results"][0]["source"] == "a"
    assert payload["skipped"] == [{"path": "b", "error": "embedding service unavailable"}]
    assert "skipped b" in err


def test_multi_repo_all_failed_is_an_error(monkeypatch, capsys):
    sections = [MultiSearchSection(p, p, error=OpError("down", "unavailable")) for p in "ab"]
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(False, sections=sections),
    )
    code, out, err = _run(capsys, "q", "-p", "a", "-p", "b", "--json")
    assert (code, out) == (1, "") and "a: down" in err


def test_multi_repo_rejects_single_repo_filters(capsys):
    code, out, _ = _run(capsys, "q", "-p", "a", "-p", "b", "--prefix", "src")
    assert (code, out) == (2, "")


def test_changed_json_includes_note(monkeypatch, capsys, tmp_path):
    result = ChangedSearchOpResult(str(tmp_path), "main", {"a.py"}, NOTE_INDEX)
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", result)
    code, out, err = _run(capsys, "search", "retry", "--since", "main", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["changed_files"] == 1 and payload["results"] == []
    assert "codesearch index --force" in payload["note"] and "\n" not in payload["note"]
    assert "No matches" in err


def test_changed_without_changes(monkeypatch, capsys, tmp_path):
    result = ChangedSearchOpResult(str(tmp_path), "HEAD", set())
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", result)
    code, out, err = _run(capsys, "x", "--since", "HEAD~10")
    assert (code, out) == (0, "") and "no files changed since 'HEAD~10'" in err


@pytest.mark.parametrize(
    "options",
    [("-p", "a", "-p", "b"), ("--global",), ("-l", "python"), ("--prefix", "src"),
     ("--exclude", "test"), ("-m", "file")],
)
def test_since_rejects_incompatible_options(options, monkeypatch, capsys):
    run = _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed")
    code, out, err = _run(capsys, "q", "--since", "main", *options, "--json")
    assert (code, out) == (2, "") and "--since" in err
    run.assert_not_awaited()


@pytest.mark.parametrize("source", ["inline", "file", "stdin", "dash"])
def test_similar_snippet_sources(source, monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.similar.run_find_similar",
        SimilarOpResult(str(tmp_path), IndexInfo(), [_result()], "keyword only"),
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
    assert code == 0 and json.loads(out)["warning"] == "keyword only"
    assert run.await_args.args[0] == "def x(): pass"
    assert run.await_args.kwargs["exclude_self"] is False
    assert "keyword only" in err


def test_similar_snippet_conflicts(monkeypatch, capsys, tmp_path):
    snippet = tmp_path / "s.py"
    snippet.write_text("x")
    assert _run(capsys, "similar", "code", "-F", str(snippet))[0] == 2
    assert _run(capsys, "similar", "-F", str(tmp_path / "missing.py"))[0] == 2


def test_refs_json(monkeypatch, capsys, tmp_path):
    result = ReferencesOpResult(str(tmp_path), "Widget", IndexInfo(), [])
    run = _fake(monkeypatch, "mcp_codesearch.ops.similar.run_find_references", result)
    code, out, err = _run(capsys, "refs", "Widget", "--include-definition", "--json")
    assert code == 0 and json.loads(out)["results"] == []
    assert run.await_args.kwargs == {"limit": 20, "include_definition": True}
    assert "no references found" in err


# --------------------------------------------------------------------------- #
# Management commands
# --------------------------------------------------------------------------- #


def test_status_json_and_explicit_path(monkeypatch, capsys, tmp_path):
    status = {"indexed": False, "path": "/p", "embedding_identity": {}}
    run = _fake(monkeypatch, "mcp_codesearch.ops.indexing.run_index_status", status)
    code, out, _ = _run(capsys, "status", "-p", status["path"], "--json")
    assert code == 0 and json.loads(out) == status
    assert run.await_args.args == ("/p",)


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
    assert run.await_args.kwargs == {"force": True}


def test_preview_json(monkeypatch, capsys, tmp_path):
    result = PreviewOpResult(str(tmp_path), 3, 30, {"python": ["b.py", "a.py"], "go": ["m.go"]})
    _fake(monkeypatch, "mcp_codesearch.ops.indexing.run_preview_index", result)
    code, out, _ = _run(capsys, "index", "--dry-run", "--show-files", "-n", "2", "--json")
    payload = json.loads(out)
    assert code == 0 and payload["languages"] == {"python": 2, "go": 1}
    assert payload["files"] == ["a.py", "b.py"]


@pytest.mark.parametrize(
    "options",
    [("--dry-run", "--force"), ("--dry-run", "--repair-vocab"), ("--force", "--repair-vocab"),
     ("--show-files",), ("-n", "4"), ("--apply",), ("--full",), ("--repair-vocab", "-p", ".")],
)
def test_index_rejects_incompatible_options(options, monkeypatch, capsys):
    handlers = [
        _fake(monkeypatch, f"mcp_codesearch.ops.indexing.{name}")
        for name in ("run_index", "run_preview_index", "run_repair_vocabulary")
    ]
    assert _run(capsys, "index", *options, "--json")[:2] == (2, "")
    for handler in handlers:
        handler.assert_not_awaited()


@pytest.mark.parametrize(("list_action", "delete_action"), [("ls", "rm"), ("list", "delete")])
def test_collections_list_and_delete(list_action, delete_action, monkeypatch, capsys):
    listing = CollectionsListResult([CollectionEntry("c1", None, "orphan")])
    _fake(monkeypatch, "mcp_codesearch.ops.collections.run_list_collections", listing)
    code, out, _ = _run(capsys, "collections")
    assert code == 0 and "'codesearch collections cleanup'" in out
    code, out, _ = _run(capsys, "collections", list_action, "--json")
    assert json.loads(out)["collections"] == [{"name": "c1", "path": None, "state": "orphan"}]

    delete = _fake(
        monkeypatch,
        "mcp_codesearch.ops.collections.run_delete_collection",
        DeleteCollectionResult("csg_x", by_id=True, deleted=False),
    )
    code, out, err = _run(capsys, "collections", delete_action, "--id", "csg_x")
    assert (code, out) == (1, "") and "no collection csg_x" in err
    assert delete.await_args.args == ("", "csg_x")


def test_collections_cleanup_and_retire(monkeypatch, capsys):
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.collections.run_cleanup_orphans",
        CleanupOrphansResult(total=2, valid=["a"], deleted=["b"]),
    )
    code, out, _ = _run(capsys, "collections", "cleanup", "--apply", "--json")
    assert code == 0 and json.loads(out)["deleted"] == ["b"]

    plan = {
        "collections": ["c"],
        "vocabulary_files": [],
        "journal": {"index_intents": 0, "journal_metadata": 0},
        "complete": False,
        "deleted_collections": [],
        "skipped_collections": ["c"],
    }
    retire = _fake(
        monkeypatch, "mcp_codesearch.ops.collections.run_retire_embedding_generation", plan
    )
    code, out, _ = _run(capsys, "collections", "retire", "f" * 64)
    assert code == 0 and "Rerun with --apply to delete." in out
    assert retire.await_args.kwargs == {"dry_run": True}
    code, out, err = _run(capsys, "collections", "retire", "f" * 64, "--apply")
    assert (code, out) == (1, "") and "in use" in err


def test_vocab_json_and_failures(monkeypatch, capsys):
    run = _fake(
        monkeypatch, "mcp_codesearch.ops.indexing.run_repair_vocabulary", VocabularyRepairStats()
    )
    code, out, _ = _run(capsys, "index", "--repair-vocab", "--full", "--json")
    assert code == 0 and json.loads(out)["repair"] is False
    run.assert_awaited_once_with(repair=False, full=True)
    run.return_value = VocabularyRepairStats(failures=["c: boom"])
    code, out, err = _run(capsys, "index", "--repair-vocab", "--apply", "--json")
    assert (code, out) == (1, "") and "c: boom" in err
    assert run.await_args.kwargs == {"repair": True, "full": False}


# --------------------------------------------------------------------------- #
# Errors, exit codes, lifecycle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (OpError("bad input", "validation"), 2),
        (OpError("Qdrant down", "unavailable"), 1),
        (RuntimeError("kaput"), 1),
        (KeyboardInterrupt(), 130),
    ],
)
def test_exit_codes_and_cleanup(error, code, monkeypatch, capsys, _isolate):
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", raises=error)
    status, out, err = _run(capsys, "q", "--json")
    assert status == code and out == ""
    assert err.strip() == "interrupted" if code == 130 else err.startswith("codesearch: error:")
    _isolate.assert_awaited_once()


def test_resolve_target_path(monkeypatch, tmp_path):
    monkeypatch.undo()  # use the real resolver
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    monkeypatch.chdir(repo / "sub")
    assert cli.resolve_target_path(None) == str(repo.resolve())
    assert cli.resolve_target_path(".") == str((repo / "sub").resolve())
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    assert cli.resolve_target_path(None) == str(plain.resolve())


def test_skill_prints_bundled_guide(capsys):
    code, out, _ = _run(capsys, "skill")
    assert code == 0 and out.startswith("---\nname: codesearch\n")
    code, out, _ = _run(capsys, "skill", "--path")
    assert code == 0 and out.strip().endswith("SKILL.md")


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
    from mcp_codesearch import __main__ as entry  # noqa: PLC0415

    _hide_mcp(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["mcp-codesearch"])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 2 and "pip install mcp" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Review regressions
# --------------------------------------------------------------------------- #


def test_collections_cleanup_is_dry_run_unless_apply(monkeypatch, capsys):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.collections.run_cleanup_orphans",
        CleanupOrphansResult(total=2, dry_run=True, valid=["a"], orphans=["b"]),
    )
    code, out, _ = _run(capsys, "collections", "cleanup")
    assert code == 0 and "Dry run: would delete 1" in out and "--apply" in out
    assert run.await_args.kwargs == {"dry_run": True}
    _run(capsys, "collections", "cleanup", "--apply")
    assert run.await_args.kwargs == {"dry_run": False}


def test_collections_cleanup_partial_failure_keeps_stdout_empty(monkeypatch, capsys):
    _fake(
        monkeypatch,
        "mcp_codesearch.ops.collections.run_cleanup_orphans",
        CleanupOrphansResult(total=2, deleted=["a"], failed=["b: lock timeout"]),
    )
    code, out, err = _run(capsys, "collections", "cleanup", "--apply", "--json")
    assert (code, out) == (1, "")
    assert err.startswith("codesearch: error: failed to delete 1") and "b: lock timeout" in err


class _RecordingStdin(io.StringIO):
    loop_running: bool | None = None

    def isatty(self) -> bool:
        return False

    def read(self, *args: object) -> str:
        import asyncio  # noqa: PLC0415

        try:
            asyncio.get_running_loop()
            type(self).loop_running = True
        except RuntimeError:
            type(self).loop_running = False
        return "def x(): pass"


def test_similar_reads_stdin_before_the_event_loop(monkeypatch, capsys, tmp_path):
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.similar.run_find_similar",
        SimilarOpResult(str(tmp_path), IndexInfo(), []),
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
    code, out, err = _run(capsys, "similar")
    assert (code, out, err) == (130, "", "interrupted\n")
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
        ["refs", "Foo", "-p", ""],
    ],
)
def test_conflicting_or_empty_paths_exit_2(argv, monkeypatch, capsys):
    for name in (
        "indexing.run_index_status",
        "indexing.run_index",
        "indexing.run_preview_index",
        "search.run_code_search",
        "search.run_search_multiple",
        "similar.run_find_references",
    ):
        _fake(monkeypatch, f"mcp_codesearch.ops.{name}", raises=AssertionError("reached backend"))
    code, out, err = _run(capsys, *argv)
    assert (code, out) == (2, "") and "reached backend" not in err


def test_multi_repo_paths_expand_user_and_keep_index_notes(monkeypatch, capsys):
    monkeypatch.setenv("HOME", "/home/someone")
    run = _fake(
        monkeypatch,
        "mcp_codesearch.ops.search.run_search_multiple",
        MultiSearchOpResult(True, indexes={"/home/someone/a": NOTE_INDEX, "b": IndexInfo()}),
    )
    code, out, err = _run(capsys, "q", "-p", "~/a", "-p", "b", "--global", "--json")
    assert code == 0
    assert run.await_args.args[1] == ["/home/someone/a", "b"]
    assert json.loads(out)["index_notes"] == {"/home/someone/a": NOTE_INDEX.note}
    assert f"/home/someone/a: {NOTE_INDEX.note}" in err


def test_json_replaces_non_finite_scores(monkeypatch, capsys, tmp_path):
    hits = [_result(score=float("nan")), _result("b.py", score=float("inf"))]
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_code_search", _search_result(tmp_path, hits))
    code, out, _ = _run(capsys, "q", "--json", "-q")
    assert code == 0
    assert [r["score"] for r in json.loads(out)["results"]] == [None, None]


def test_output_survives_undecodable_file_names():
    out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")  # strict, like a real stdout
    printer = Printer(out=out)
    printer.hits([Hit("/r", _result("bad\udcff.py"))])
    printer.json({"file": "bad\udcff.py", "score": float("nan")})
    out.flush()
    text = out.buffer.getvalue().decode("utf-8")  # type: ignore[attr-defined]
    assert "bad\ufffd.py" in text and '"score": null' in text


def test_errors_print_one_prefixed_line_with_indented_details(monkeypatch, capsys):
    error = OpError("Git command failed.\n\nExamples:\n  - HEAD~10", "git")
    _fake(monkeypatch, "mcp_codesearch.ops.search.run_search_changed", raises=error)
    code, out, err = _run(capsys, "q", "--since", "HEAD~10")
    assert (code, out) == (1, "")
    assert err == "codesearch: error: Git command failed.\n  Examples:\n  - HEAD~10\n"
