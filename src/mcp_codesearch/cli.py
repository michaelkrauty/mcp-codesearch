"""``codesearch``: find code from the command line.

Results go to stdout and everything else to stderr, except that with ``--json`` errors
are on stdout too. What a command needs is loaded when it runs, so that all start fast.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

from mcp_codesearch import __version__, log
from mcp_codesearch.errors import CodesearchError

_DESCRIPTION = """\
Find code by what it does, by name or by exact text. The index updates itself.

usage: codesearch [search] QUERY... [-p PATH] [-n N] [-l LANG] [--since WHEN]
       codesearch similar [CODE | -F FILE]    code like a snippet, or on stdin
       codesearch refs NAME                   lines that mention a name
       codesearch index | status              update or describe the index
       codesearch mcp | skill                 serve agents, or tell them how to use this
"""
_SYNTAX = """\
query syntax:
  retry with backoff        code about this; names in the query count more
  WorkerPool.reset          the definition of a name, and where it is used
  fn:NAME, class:NAME       definitions whose name contains NAME
  '"exact phrase"'          exact text; the shell needs the outer quotes
  path:PART, -path:PART     only, or not, where the path contains PART
  file:GLOB                 only files with such a name, as in file:*.py
  scope:test, scope:impl    only tests, or everything else

Without -p, the Git repository around the current directory is searched. To search for a
word that is a command, put -- before it.

exit status: 0 success, also if nothing is found; 1 failure; 2 wrong usage; 130 interrupted
"""

# Query syntax that looks like an option.
_EXCLUSION = re.compile(r"-path:", re.IGNORECASE)
_FLAGS = frozenset("--json -q --quiet -v --verbose --no-color".split())


def _positive(value: str) -> int:
    if not value.isdecimal() or not int(value):
        raise argparse.ArgumentTypeError(f"expected a positive number, not {value!r}")
    return int(value)


class _Parser(argparse.ArgumentParser):
    """Reports errors in the usage like any others, and starts fast."""

    _shows_help = False

    def error(self, message: str) -> NoReturn:
        raise CodesearchError(f"{message}. See '{self.prog} --help'.")

    def format_help(self) -> str:
        self._shows_help = True
        return super().format_help()

    def _get_formatter(self) -> Any:
        """What formats the help. Each new option is tried with it, but it takes long to load."""
        return super()._get_formatter() if self._shows_help else _Untried()


class _Untried:
    def __getattr__(self, name: str) -> Callable[..., str]:
        return lambda *_: ""


def _parser(command: str) -> argparse.ArgumentParser:
    """The parser for the arguments of a command."""
    is_search = command == "search"
    parser = _Parser(
        prog="codesearch" if is_search else f"codesearch {command}",
        usage=argparse.SUPPRESS if is_search else None,
        description=_DESCRIPTION if is_search else _COMMANDS[command].__doc__,
        epilog=_SYNTAX if is_search else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    add = parser.add_argument
    if is_search:
        add("query", nargs="*", help=argparse.SUPPRESS)
        add(
            "--since",
            metavar="WHEN",
            help="only files changed since a revision, date or time, "
            "such as main, 2026-12-01 or 3.days.ago",
        )
    elif command == "similar":
        add("code", nargs="?", help="the snippet; without it, or as -, it is read from stdin")
        add("-F", "--file", help="read the snippet from a file, which is then left out")
    elif command == "refs":
        add("name", help="a function, class, variable or the like")
    elif command == "index":
        add("--force", action="store_true", help="make the index from scratch")
        add("--dry-run", action="store_true", help="only list the files")
    elif command == "status":
        add("--all", action="store_true", help="list the indexes of all codebases")
    elif command == "skill":
        add("--path", action="store_true", help="print only where the file is")
        return parser
    if command == "mcp":
        return parser
    if is_search:
        add("-p", "--path", action="append", help="a codebase or a part of one; can be repeated")
    else:
        add("-p", "--path", help="a codebase or a part of one")
    if command in ("search", "similar", "refs"):
        add(
            "-n",
            "--limit",
            type=_positive,
            default=50 if command == "refs" else 10,
            metavar="N",
            help="show up to N hits (default: %(default)s)",
        )
        add("-l", "--lang", metavar="LANG", help="only this language, as python or .py")
        add("--files", action="store_true", help="print only the paths of files")
    add("--json", action="store_true", help="print one JSON object, also for errors")
    add("--no-color", action="store_true", help="print no color, as with NO_COLOR")
    add("-q", "--quiet", action="store_true", help="print no notes")
    add("-v", "--verbose", action="store_true", help="print what is done")
    if is_search:
        add("--version", action="store_true", help="print the version")
    return parser


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


def _search(args: argparse.Namespace) -> None:
    """Find code by what it does, by name or by exact text."""
    if args.version:
        print(f"codesearch {__version__}")
        return
    from mcp_codesearch import ops, render  # noqa: PLC0415

    result = ops.search(
        " ".join(args.query),
        args.path or (),
        limit=args.limit,
        language=args.lang,
        since=args.since,
        per_file=args.files,
    )
    _show(args, result, render.code)


def _similar(args: argparse.Namespace) -> None:
    """Find code like a snippet."""
    from mcp_codesearch import ops, render  # noqa: PLC0415

    if args.file and args.code:
        raise CodesearchError("give either a snippet or a file, not both")
    if args.file:
        try:
            code = Path(args.file).read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            raise CodesearchError(f"cannot read {args.file}: {e.strerror}") from e
    elif args.code in (None, "-"):
        if sys.stdin.isatty():
            raise CodesearchError("give a snippet, a file with -F, or code on stdin")
        code = sys.stdin.read()
    else:
        code = args.code
    result = ops.similar(
        code,
        args.path,
        file=args.file,
        limit=args.limit,
        language=args.lang,
        per_file=args.files,
    )
    _show(args, result, render.code)


def _refs(args: argparse.Namespace) -> None:
    """Find the lines that mention a name, first where it is defined."""
    from mcp_codesearch import ops, render  # noqa: PLC0415

    result = ops.references(
        args.name, args.path, limit=args.limit, language=args.lang, per_file=args.files
    )
    _show(args, result, render.lines)


def _show(args: argparse.Namespace, result: Any, layout: Callable[..., str]) -> None:
    from mcp_codesearch import render  # noqa: PLC0415

    if not args.quiet:
        for note in result.notes:
            print(f"Note: {render.printable(note)}", file=sys.stderr)
    if args.json:
        print(render.as_json(result))
    elif result.hits:
        color = not args.no_color and not os.environ.get("NO_COLOR") and sys.stdout.isatty()
        paint = render.colored if color else render.plain
        print((render.files if args.files else layout)(result, paint))


def _index(args: argparse.Namespace) -> None:
    """Update the index of a codebase, which every search does as well."""
    from mcp_codesearch import ops, render  # noqa: PLC0415

    if args.dry_run:
        found = ops.preview(args.path)
        summary = ", ".join(f"{count} {name}" for name, count in found["languages"].items())
        _report(args, found, "\n".join(map(render.printable, found["files"])))
        if not args.quiet:
            print(f"Note: {len(found['files'])} files ({summary})", file=sys.stderr)
        return
    done = ops.index(args.path, force=args.force)
    changes = ", ".join(f"{done[key]} {key}" for key in ("added", "modified", "deleted"))
    _report(args, done, f"{_describe(done)}\n{changes} in {done['seconds']:.1f} s")


def _status(args: argparse.Namespace) -> None:
    """Describe the index of a codebase, or list all."""
    from mcp_codesearch import ops  # noqa: PLC0415

    if args.all:
        from mcp_codesearch.index.store import summaries  # noqa: PLC0415

        found = [summary._asdict() for summary in summaries()]
        _report(args, {"results": found}, "\n".join(map(_describe, found)))
        return
    status = ops.status(args.path)
    waiting = ", ".join(f"{count} {change}" for change, count in status["pending"].items() if count)
    pending = f"The next search will update it: {waiting}." if waiting else "It is up to date."
    _report(args, status, f"{_describe(status)}\n{status['index_file']}\n{pending}")


def _describe(index: dict[str, Any]) -> str:
    from mcp_codesearch import render  # noqa: PLC0415

    counts = f"{index['files']} files, {index['chunks']} chunks, {render.size(index['bytes'])}"
    return f"{render.printable(index['path'])}: {counts}"


def _report(args: argparse.Namespace, value: Any, text: str) -> None:
    from mcp_codesearch import render  # noqa: PLC0415

    if args.json or text:
        print(render.dump(value) if args.json else text)


def _mcp(args: argparse.Namespace) -> None:  # noqa: ARG001
    """Run the MCP server on stdin and stdout."""
    from mcp_codesearch.server import main as serve  # noqa: PLC0415

    gc.enable()
    serve()


def _skill(args: argparse.Namespace) -> None:
    """Print how to use this command, for coding agents."""
    here = Path(__file__).resolve()
    paths = (here.with_name("SKILL.md"), here.parents[2] / "skills" / "codesearch" / "SKILL.md")
    path = next(path for path in paths if path.is_file())  # the latter in a source checkout
    print(path if args.path else path.read_text(encoding="utf-8").rstrip("\n"))


_COMMANDS = {
    "search": _search,
    "similar": _similar,
    "refs": _refs,
    "index": _index,
    "status": _status,
    "mcp": _mcp,
    "skill": _skill,
}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def run() -> NoReturn:
    """Run the command line as a process of its own, which leaves it to the system to clean up.

    To look for memory that can be freed, and to free all at the end, takes a fifth of the
    time of a search.
    """
    gc.disable()
    status = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit status."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    # One that is closed is None, and what is printed there would come out of the other one.
    sys.stdout = sys.stdout or open(os.devnull, "w")
    sys.stderr = sys.stderr or open(os.devnull, "w")
    try:
        try:
            return _run(arguments)
        finally:
            sys.stdout.flush()
    except BrokenPipeError:
        # Whoever read this has seen enough. The interpreter flushes once more at the end.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130


def _split(arguments: list[str]) -> tuple[str, list[str], list[str]]:
    """The command, its arguments, and the words after ``--``, which are neither."""
    words = []
    if "--" in arguments:
        end = arguments.index("--")
        arguments, words = arguments[:end], arguments[end + 1 :]
    # Options for all commands can stand before it. Without a command, it is a search.
    place = next((i for i, word in enumerate(arguments) if word not in _FLAGS), 0)
    if arguments and arguments[place] in _COMMANDS:
        return arguments[place], arguments[:place] + arguments[place + 1 :], words
    return "search", arguments, words


def _run(arguments: list[str]) -> int:
    command, arguments, words = _split(arguments or ["--help"])
    try:
        if command == "search":
            # A space in front makes it a word for the parser, as it is one for the query.
            spaced = [f" {word}" if _EXCLUSION.match(word) else word for word in arguments]
            args = _parser(command).parse_intermixed_args(spaced)
            args.query += words
        else:
            args = _parser(command).parse_args([*arguments, *(["--", *words] if words else [])])
        log.quiet, log.verbose = getattr(args, "quiet", False), getattr(args, "verbose", False)
        _COMMANDS[command](args)
        return 0
    except SystemExit as e:  # after --help
        return int(e.code or 0)
    except BrokenPipeError:
        raise
    except Exception as e:
        return _fail(e, json_mode="--json" in arguments)


def _fail(error: Exception, *, json_mode: bool) -> int:
    """Report an error, and return the exit status for it."""
    if isinstance(error, CodesearchError):
        code, message = error.code, str(error)
    else:
        code, message = "internal_error", f"{type(error).__name__}: {error}"
        if log.verbose:
            import traceback  # noqa: PLC0415

            traceback.print_exception(error)
    message = message.encode(errors="backslashreplace").decode()
    if json_mode:
        from mcp_codesearch.render import dump  # noqa: PLC0415

        print(dump({"error": {"code": code, "message": message}}))
    else:
        print(f"Error: {message}", file=sys.stderr)
    return 2 if code == "invalid_input" else 1


if __name__ == "__main__":
    run()
