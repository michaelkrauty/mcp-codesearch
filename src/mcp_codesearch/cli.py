"""``codesearch``: semantic code search from the command line.

Only the standard library, and conventions of vector-core that need nothing else,
are imported at module level, so ``--help``, ``--version`` and ``skill`` start
instantly. Backends load inside the command handlers, and only ``codesearch mcp``
imports the MCP SDK.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Awaitable, Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from vector_core.cli_utils import (
    emit_error,
    emit_json,
    make_list_envelope,
    run_cli,
    suggest_command,
    warn_truncated,
)

from mcp_codesearch import __version__

if TYPE_CHECKING:
    from mcp_codesearch.cli_format import Printer
    from mcp_codesearch.ops.models import MultiSearchOpResult, SearchOpResult

COMMANDS = frozenset("search similar refs status index collections mcp skill".split())
_COLLECTION_COMMANDS = frozenset("ls list rm delete cleanup retire".split())

# Query syntax that would otherwise parse as an option (``-path:test`` reads as ``-p ath:test``).
_EXCLUDE_TOKEN = "-path:"
# Options that only a search has, those that take a value first.
_SEARCH_VALUE_OPTIONS = frozenset(
    "-m --mode -n --limit -l --lang --language --prefix --exclude -f --format --since".split()
)
_SEARCH_OPTIONS = _SEARCH_VALUE_OPTIONS | {"--global", "--files"}
# Options that consume the next argument, so implicit-search routing can skip
# their values when looking for the first positional.
_VALUE_OPTIONS = _SEARCH_VALUE_OPTIONS | {"-p", "--path", "-F", "--file"}

_SHORT_USAGE = """\
usage: codesearch [search] QUERY [-p PATH] [-n N] [-l LANG] [--json]
       codesearch COMMAND [options]

commands: search similar refs status index collections mcp skill
Run 'codesearch --help' for details.
"""

_EPILOG = """\
A query that is not a command name runs a search, so 'codesearch auth middleware'
equals 'codesearch search auth middleware'. Use 'codesearch -- QUERY' to search
for a word that is also a command name.

Query syntax: fn:NAME, class:NAME, struct:NAME, path:PART, -path:PART, file:GLOB,
scope:function|class|test|impl. fn:NAME class:NAME finds a method of a class.
A phrase in double quotes, alone or with filters, matches exactly; the shell needs
quotes of its own around them: '"exact phrase"' or '"exact phrase" path:src'.

Without -p, or with '-p .', commands use the root of the enclosing Git repository,
or the current directory outside of one. A search with -p in part of an indexed
codebase uses the index of that codebase.

With --json, stdout holds one JSON object, also for an error:
{"error": {"code": ..., "message": ...}}.

Exit status: 0 success (including no results), 1 runtime error, 2 usage error,
130 interrupted.
"""

Handler = Callable[[argparse.Namespace, "Printer"], Awaitable[int]]


def _is_option(arg: str) -> bool:
    """Whether ``arg`` is an option, and not ``-`` or query syntax that looks like one."""
    is_query = arg.lower().startswith(_EXCLUDE_TOKEN)
    return arg.startswith("-") and arg != "-" and not is_query


def _split_option(option: str) -> tuple[list[str], str]:
    """Return the options that one argument holds, and the value it has for the last.

    ``--limit=5`` and ``-n5`` are one option with its value, and ``-qn5`` are two.
    """
    if option.startswith("--"):
        name, _, value = option.partition("=")
        return [name], value
    names = []
    for end, letter in enumerate(option[1:], 2):
        names.append(f"-{letter}")
        if names[-1] in _VALUE_OPTIONS:
            return names, option[end:].removeprefix("=")
    return names, ""


def _takes_next(option: str) -> bool:
    """Whether the value of an option is the next argument: in ``-n 5`` and ``-qn 5``."""
    names, value = _split_option(option)
    return names[-1] in _VALUE_OPTIONS and not value and "=" not in option


def _partition(args: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split arguments into options with their values and positionals, preserving order."""
    options: list[str] = []
    positionals: list[str] = []
    rest = iter(args)
    for arg in rest:
        if arg == "--":
            positionals.extend(rest)
        elif not _is_option(arg):
            positionals.append(arg)
        elif _takes_next(arg) and (value := next(rest, None)) is not None:
            if value == "--":  # the value is missing, which the parser will report
                options.append(arg)
                positionals.extend(rest)
            else:
                options += [arg, value]
        else:
            options.append(arg)
    return options, positionals


def _first_positional(args: Sequence[str]) -> int | None:
    """Index of the first argument that is neither an option nor the value of one."""
    skip = False
    for i, arg in enumerate(args):
        if skip:
            skip = False
        elif arg == "--" or not _is_option(arg):
            return i
        else:
            skip = _takes_next(arg)
    return None


def route_argv(argv: Sequence[str]) -> list[str]:
    """Prepare argv for the parser.

    Inserts ``search`` when the first positional is not a command name. For
    search, gathers intermixed options before ``--`` and query tokens (including
    ``-path:PATTERN``) after it. A lone ``help`` shows the help, and a lone ``ls``
    or ``list`` the collections, as in related tools.
    """
    args = list(argv)
    first = _first_positional(args)
    if first is None:
        return args
    word = args[first]
    if word in COMMANDS and word != "search":
        return args

    before: list[str] = []
    if word == "search":
        before, args = args[:first], args[first + 1 :]
    options, positionals = _partition(args)
    if word != "--" and positionals == [word]:
        if word == "help":
            return ["--help"]
        if word in ("ls", "list"):
            return ["collections", "ls", *options]
    return [*before, "search", *options, *(["--", *positionals] if positionals else [])]


def _one_edit_apart(a: str, b: str) -> bool:
    """Whether two words differ by one letter that is extra, missing, wrong or swapped."""
    short, long = sorted((a, b), key=len)
    i = next((i for i, (x, y) in enumerate(zip(short, long, strict=False)) if x != y), len(short))
    swapped = short[i : i + 2] == long[i : i + 2][::-1] and short[i + 2 :] == long[i + 2 :]
    return swapped or long[i + 1 :] in (short[i:], short[i + 1 :])


def _mistyped_command(argv: Sequence[str]) -> str | None:
    """The command that a lone word most likely stands for.

    Searching for it instead could index the current directory. The words have to be
    almost equal, as a query can be any word, and an option that only a search has
    settles it.
    """
    options, words = _partition(argv)
    if (
        not words
        or words[0] in COMMANDS
        or "--" in argv
        or any(
            _SEARCH_OPTIONS.intersection(_split_option(option)[0])
            for option in options
            if _is_option(option)
        )
    ):
        return None
    command = suggest_command(words[0], COMMANDS)
    if command is None or len(command) < 4 or not _one_edit_apart(words[0].lower(), command):
        return None
    lone = len(words) == 1 or (command == "collections" and words[1] in _COLLECTION_COMMANDS)
    return command if lone else None


def _wants_json(routed: Sequence[str]) -> bool:
    """Whether to print JSON, which a usage error must know before parsing succeeds."""
    end = routed.index("--") if "--" in routed else len(routed)
    for option, following in pairwise([*routed[:end], ""]):
        if _is_option(option):
            names, value = _split_option(option)
            if names[-1] in ("-f", "--format") and (value or following) == "json":
                return True
    return "--json" in routed[:end]


def _query(args: argparse.Namespace) -> str:
    return " ".join(args.query)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def _add_global_options(parser: argparse.ArgumentParser, *, level: int) -> None:
    """Add the options accepted both before and after a command.

    Subcommand copies (``level`` > 0) default to SUPPRESS so that an option given
    before the command is not reset by the subcommand parser's defaults, and
    count ``-v`` into a per-level destination that :func:`main` sums.
    """

    def default(value: object) -> object:
        return argparse.SUPPRESS if level else value

    parser.add_argument(
        "--json",
        action="store_true",
        default=default(False),
        help="print JSON to stdout, including errors",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=default(False),
        help="suppress status notes and hints on stderr",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        dest=f"verbose_{level}" if level else "verbose",
        action="count",
        default=default(0),
        help="log to stderr (-v info, -vv debug)",
    )
    parser.add_argument(
        "--no-color", action="store_true", default=default(False), help="disable color"
    )
    parser.add_argument("--version", action="version", version=f"codesearch {__version__}")


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-f",
        "--format",
        choices=("text", "markdown", "json"),
        help="output format (default: text)",
    )
    parser.add_argument(
        "--files", action="store_true", help="print matching file paths only, one per line"
    )


def build_parser(*, json_errors: bool = False) -> argparse.ArgumentParser:  # noqa: PLR0915
    class Parser(argparse.ArgumentParser):
        """Used for every subcommand too."""

        def error(self, message: str) -> NoReturn:
            if json_errors:
                emit_error("invalid_input", message, json_mode=True)
                self.exit(2)
            super().error(message)

    parser = Parser(
        prog="codesearch",
        description="Semantic code search over locally indexed codebases.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    _add_global_options(parser, level=0)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    def command(
        name: str,
        help_text: str,
        group: Any = commands,
        level: int = 1,
        aliases: Sequence[str] = (),
    ) -> argparse.ArgumentParser:
        sub: argparse.ArgumentParser = group.add_parser(
            name, help=help_text, description=help_text, allow_abbrev=False, aliases=aliases
        )
        _add_global_options(sub, level=level)
        return sub

    def path_option(sub: argparse.ArgumentParser, **kwargs: Any) -> None:
        sub.add_argument(
            "-p",
            "--path",
            help="codebase (default: Git root, or current directory)",
            **kwargs,
        )

    search = command("search", "semantic search (the default command)")
    search.add_argument("query", nargs="+", help="natural language or query syntax")
    path_option(search, action="append", metavar="PATH")
    search.add_argument(
        "--global",
        dest="global_rank",
        action="store_true",
        help="with several -p paths, rank all results together instead of per codebase",
    )
    search.add_argument(
        "--since",
        metavar="WHEN",
        help="only files changed since a revision, an ISO date, or a time such as 3.days.ago",
    )
    search.add_argument("-m", "--mode", choices=("both", "chunk", "file"), default="both")
    search.add_argument("-n", "--limit", type=_positive_int, default=10)
    search.add_argument(
        "-l",
        "--lang",
        "--language",
        dest="lang",
        metavar="LANG",
        help="language or file extension, such as python or ts",
    )
    search.add_argument(
        "--prefix", metavar="PATH", help="only this directory or file below the searched path"
    )
    search.add_argument(
        "--exclude", action="append", metavar="PATTERN", help="skip paths containing PATTERN"
    )
    _add_output_options(search)

    similar = command("similar", "find code similar to a snippet")
    similar.add_argument("code", nargs="?", help="snippet; '-' or omitted reads stdin")
    similar.add_argument("-F", "--file", help="read the snippet from a file")
    path_option(similar)
    similar.add_argument("-n", "--limit", type=_positive_int, default=10)
    similar.add_argument(
        "-l",
        "--lang",
        "--language",
        dest="lang",
        metavar="LANG",
        help="language or file extension, such as python or ts",
    )
    similar.add_argument(
        "--include-self", action="store_true", help="keep the file or the snippet itself"
    )
    _add_output_options(similar)

    refs = command("refs", "find references to a symbol")
    refs.add_argument("symbol")
    path_option(refs)
    refs.add_argument("-n", "--limit", type=_positive_int, default=20)
    refs.add_argument("--include-definition", action="store_true")
    _add_output_options(refs)

    path_option(command("status", "show the status of an index"))
    index = command("index", "index code or audit the sparse vocabulary")
    path_option(index)
    index_mode = index.add_mutually_exclusive_group()
    index_mode.add_argument("--force", action="store_true", help="rebuild from scratch")
    index_mode.add_argument("--dry-run", action="store_true", help="preview what would be indexed")
    index_mode.add_argument(
        "--repair-vocab", action="store_true", help="audit the global vocabulary"
    )
    index.add_argument("--show-files", action="store_true", help="with --dry-run, list file paths")
    index.add_argument("-n", "--limit", type=_positive_int, help="dry-run file limit (default: 50)")
    index.add_argument("--apply", action="store_true", help="with --repair-vocab, fix mismatches")
    index.add_argument(
        "--full", action="store_true", help="with --apply, rebuild all contributions"
    )

    collections = command("collections", "manage indexed codebases (default: ls)")
    actions = collections.add_subparsers(dest="action", metavar="ACTION")
    command("ls", "list indexed codebases", actions, 2, aliases=("list",)).set_defaults(action="ls")
    delete = command("rm", "delete one codebase's index", actions, 2, aliases=("delete",))
    delete.set_defaults(action="rm")
    target = delete.add_mutually_exclusive_group(required=True)
    target.add_argument("path", nargs="?", metavar="PATH", help="codebase root")
    target.add_argument("-p", "--path", dest="path_option", metavar="PATH", help="the same")
    target.add_argument("--id", dest="collection_id", help="collection ID, for orphans")
    cleanup = command(
        "cleanup", "find, and with --apply delete, collections whose codebase is gone", actions, 2
    )
    cleanup.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    retire = command("retire", "remove an unused embedding generation", actions, 2)
    retire.add_argument("fingerprint", help="64-character identity from a collection name")
    retire.add_argument("--apply", action="store_true", help="delete (default: dry run)")

    command("mcp", "run the MCP server on stdio")
    skill = command("skill", "print the bundled agent skill (SKILL.md)")
    skill.add_argument("--path", dest="show_path", action="store_true", help="print its path")
    return parser


# --------------------------------------------------------------------------- #
# Command handlers. Each imports its backend lazily.
# --------------------------------------------------------------------------- #


def _notes(result: SearchOpResult) -> list[str]:
    """What to know about the hits in one codebase, most important first."""
    scope = f"using the index of {result.path} for {result.prefix}/" if result.prefix else ""
    return [note for note in (result.warning, scope, result.index.note) if note]


def _print_found(
    out: Printer, result: SearchOpResult, *, notes: Sequence[str] = (), empty: str, **details: Any
) -> int:
    """Print the hits in one codebase, or ``empty`` as a note."""
    from mcp_codesearch.cli_format import Hit  # noqa: PLC0415

    out.found(
        [Hit(result.path, r) for r in result.results],
        truncated=result.truncated,
        notes=[*_notes(result), *notes, *([] if result.results else [empty])],
        path=result.path,
        **details,
    )
    return 0


async def _cmd_search(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import search as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    query = _query(args)
    paths = args.path or []
    if len(paths) > 1:
        if args.since is not None or args.prefix is not None or args.exclude:
            raise OpError("--since, --prefix and --exclude need a single -p path", "invalid_input")
        found = await ops.run_search_multiple(
            query,
            paths,
            mode=args.mode,
            limit=args.limit,
            language=args.lang,
            global_ranking=args.global_rank,
        )
        return _print_multiple(found, out, query)
    if args.global_rank:
        out.note("--global has no effect with fewer than two -p paths")

    options: dict[str, Any] = {
        "path": paths[0] if paths else None,
        "mode": args.mode,
        "limit": args.limit,
        "language": args.lang,
        "path_prefix": args.prefix,
        "exclude_paths": args.exclude,
    }
    if args.since is not None:
        changed = await ops.run_search_changed(query, since=args.since, **options)
        return _print_found(
            out,
            changed,
            empty=ops.changed_no_match_message(changed, "'codesearch index --force'"),
            query=query,
            since=args.since,
            changed_files=len(changed.changed_files),
        )
    result = await ops.run_code_search(query, **options)
    language = result.inferred_language
    hint = [f"query suggests {language} code; add -l {language} to filter"] if language else []
    return _print_found(out, result, notes=hint, empty="no results", query=query)


def _print_multiple(found: MultiSearchOpResult, out: Printer, query: str) -> int:
    from mcp_codesearch.cli_format import Hit  # noqa: PLC0415
    from mcp_codesearch.ops.reports import multiple_hits  # noqa: PLC0415

    def by_codebase() -> None:
        for section in found.sections:
            if section.error is None:
                out.heading(section.source)
                out.hits([Hit(section.path, r) for r in section.results])

    notes = [found.warning] if found.warning else []
    for section in found.sections:
        if section.error is not None:
            notes.append(f"skipped {section.source}: {section.error.message}")
        else:
            notes += [f"{section.source}: {n}" for n in _notes(section) if n != section.warning]
    out.found(
        [Hit(root, result, extra) for root, result, extra in multiple_hits(found)],
        truncated=found.truncated,
        notes=notes,
        render=None if found.global_ranking else by_codebase,
        query=query,
        skipped=[{"path": source, "error": error.message} for source, error in found.failed],
    )
    return 0


def _read_snippet(args: argparse.Namespace) -> str:
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    if args.file:
        if args.code is not None:
            raise OpError("give either a snippet or -F FILE, not both", "invalid_input")
        try:
            return Path(args.file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise OpError(f"cannot read {args.file}: {e}", "invalid_input") from e
    if args.code is not None and args.code != "-":
        return str(args.code)
    if args.code == "-" or not sys.stdin.isatty():
        return sys.stdin.read()
    raise OpError("give a snippet, -F FILE, or pipe code on stdin", "invalid_input")


async def _cmd_similar(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import similar as ops  # noqa: PLC0415

    result = await ops.run_find_similar(
        args.snippet,
        args.path,
        limit=args.limit,
        language=args.lang,
        exclude_self=not args.include_self,
        source=args.file,
    )
    return _print_found(out, result, empty="no results")


async def _cmd_refs(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import similar as ops  # noqa: PLC0415

    result = await ops.run_find_references(
        args.symbol,
        args.path,
        limit=args.limit,
        include_definition=args.include_definition,
    )
    empty = f"no references found for {result.symbol!r}"
    return _print_found(out, result, empty=empty, symbol=result.symbol)


async def _cmd_status(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import indexing as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_status  # noqa: PLC0415

    status = await ops.run_index_status(args.path)
    out.emit(status, lambda: format_status(status, "Run 'codesearch index' to index it."))
    return 0


async def _cmd_index(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import indexing as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import IndexInfo, OpError  # noqa: PLC0415

    if not args.dry_run and (args.show_files or args.limit is not None):
        raise OpError("--show-files and --limit require --dry-run", "invalid_input")
    if not args.repair_vocab and (args.apply or args.full):
        raise OpError("--apply and --full require --repair-vocab", "invalid_input")
    if args.repair_vocab:
        if args.path is not None:
            raise OpError("--repair-vocab is global and does not accept -p", "invalid_input")
        return await _repair_vocab(args, out)
    if args.dry_run:
        return await _preview_index(args, out)

    result = await ops.run_index(args.path, force=args.force)
    if out.is_json:
        stats = result.stats.model_dump() if result.stats else None
        emit_json({**vars(result), "stats": stats})
        return 0
    info = IndexInfo(result.files_indexed, result.chunks_indexed, result.stats)
    if result.force:
        took = f" in {result.stats.indexing_time_ms}ms" if result.stats else ""
        out.text(
            f"Re-indexed {result.path}: {result.files_indexed} files, "
            f"{result.chunks_indexed} chunks{took}"
        )
    elif info.changed:
        out.text(f"{result.path}: {info.note}")
    else:
        out.text(f"Index up to date: {result.path}")
    return 0


async def _preview_index(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import indexing as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_preview  # noqa: PLC0415

    result = await ops.run_preview_index(args.path)
    limit = args.limit or 50
    payload: dict[str, Any] = {
        "path": result.path,
        "total_files": result.total_files,
        "total_bytes": result.total_bytes,
        "languages": {lang: len(f) for lang, f in result.files_by_language.items()},
    }
    if args.show_files:
        truncated = result.total_files > limit
        payload = make_list_envelope(result.all_files[:limit], truncated=truncated, **payload)
        if truncated and not out.quiet:
            warn_truncated(limit, "files", hint="use -n for more")
    out.emit(payload, lambda: format_preview(result, args.show_files, limit))
    return 0


async def _collections_list(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_collections  # noqa: PLC0415

    entries = await ops.run_list_collections()
    out.emit(
        make_list_envelope([vars(entry) for entry in entries]),
        lambda: format_collections(entries, "'codesearch collections cleanup'"),
    )
    return 0


async def _collections_delete(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415

    path = args.path if args.path is not None else args.path_option
    result = await ops.run_delete_collection(path, args.collection_id)
    what = "collection" if result.by_id else "the index of"
    out.emit(result, lambda: f"Deleted {what} {result.target}")
    return 0


async def _collections_cleanup(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_cleanup  # noqa: PLC0415

    result = await ops.run_cleanup_orphans(dry_run=not args.apply)
    out.emit(result, lambda: format_cleanup(result, "Rerun with --apply to delete."))
    return 0


async def _collections_retire(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_retire  # noqa: PLC0415

    dry_run = not args.apply
    result = await ops.run_retire_embedding_generation(args.fingerprint, dry_run=dry_run)
    out.emit(
        {"fingerprint": args.fingerprint, "dry_run": dry_run, **result},
        lambda: format_retire(result, args.fingerprint, dry_run, "Rerun with --apply to delete."),
    )
    return 0


_COLLECTION_ACTIONS: dict[str, Handler] = {
    "ls": _collections_list,
    "rm": _collections_delete,
    "cleanup": _collections_cleanup,
    "retire": _collections_retire,
}


async def _cmd_collections(args: argparse.Namespace, out: Printer) -> int:
    return await _COLLECTION_ACTIONS[args.action or "ls"](args, out)


async def _repair_vocab(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import indexing as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_vocab_report  # noqa: PLC0415

    stats = await ops.run_repair_vocabulary(repair=args.apply, full=args.full)
    out.emit(
        {"repair": args.apply, "full": args.full, **stats.model_dump()},
        lambda: format_vocab_report(stats, args.apply),
    )
    return 0


_HANDLERS: dict[str, Handler] = {
    "search": _cmd_search,
    "similar": _cmd_similar,
    "refs": _cmd_refs,
    "status": _cmd_status,
    "index": _cmd_index,
    "collections": _cmd_collections,
}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def read_skill() -> tuple[str, str]:
    """Return the bundled SKILL.md as ``(text, location)``."""
    from importlib.resources import files  # noqa: PLC0415

    bundled = files("mcp_codesearch").joinpath("SKILL.md")
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8"), str(bundled)
    # Editable installs and source checkouts: the copy at the repository root.
    source = Path(__file__).resolve().parents[2] / "skills" / "codesearch" / "SKILL.md"
    return source.read_text(encoding="utf-8"), str(source)


def _print_skill(show_path: bool) -> int:
    text, location = read_skill()
    sys.stdout.write(f"{location}\n" if show_path else text)
    return 0


def _run_mcp(json_mode: bool) -> int:
    try:
        from mcp_codesearch.server import main as server_main  # noqa: PLC0415
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] != "mcp":
            raise
        emit_error(
            "internal_error",
            "the MCP server needs the 'mcp' package; install it with: pip install mcp",
            json_mode=json_mode,
        )
        return 2
    server_main()
    return 0


def _configure_logging(verbose: int, quiet: bool) -> None:
    import logging  # noqa: PLC0415

    if verbose >= 2:
        level = logging.DEBUG
    elif verbose == 1:
        level = logging.INFO
    else:
        level = logging.ERROR if quiet else logging.WARNING
    logging.basicConfig(
        level=level, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s", force=True
    )


async def _execute(handler: Handler, args: argparse.Namespace, out: Printer) -> int:
    """Run one handler in the event loop and release backend resources after."""
    try:
        return await handler(args, out)
    finally:
        singletons = sys.modules.get("mcp_codesearch.singletons")
        if singletons is not None:
            await singletons.cleanup_resources()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``codesearch`` command line and return its exit status."""
    return run_cli(lambda: _main(sys.argv[1:] if argv is None else argv))


def _main(argv: Sequence[str]) -> int:
    routed = route_argv(argv)
    json_mode = _wants_json(routed)
    if command := _mistyped_command(argv):
        word = _partition(argv)[1][0]
        emit_error(
            "invalid_input",
            f"unknown command {word!r}, did you mean {command!r}? "
            f"To search for the word, run: codesearch -- {word}",
            json_mode=json_mode,
        )
        return 2
    try:
        args = build_parser(json_errors=json_mode).parse_args(routed)
    except SystemExit as e:  # --help, --version, and usage errors
        return e.code if isinstance(e.code, int) else 2

    if args.command is None:
        if json_mode:
            emit_error("invalid_input", "give a query or a command", json_mode=True)
        else:
            sys.stderr.write(_SHORT_USAGE)
        return 2
    if args.command == "skill":  # no backend, no event loop
        return _print_skill(args.show_path)
    if args.command == "mcp":
        return _run_mcp(json_mode)

    args.verbose += getattr(args, "verbose_1", 0) + getattr(args, "verbose_2", 0)
    return _run_backend_command(args)


def _run_backend_command(args: argparse.Namespace) -> int:
    import asyncio  # noqa: PLC0415
    import logging  # noqa: PLC0415

    from mcp_codesearch.cli_format import Printer, use_color  # noqa: PLC0415

    _configure_logging(args.verbose, args.quiet)
    fmt = getattr(args, "format", None) or "text"
    out = Printer(
        fmt="json" if args.json else fmt,
        quiet=args.quiet,
        color=use_color(args.no_color, sys.stdout),
        files_only=getattr(args, "files", False),
    )
    try:
        if args.command == "similar":
            # Read stdin before the event loop starts: a blocking read inside
            # asyncio.run() would hold off the first Ctrl-C until EOF.
            args.snippet = _read_snippet(args)
        return asyncio.run(_execute(_HANDLERS[args.command], args, out))
    except BrokenPipeError:  # whoever read stdout is satisfied
        raise
    except Exception as e:
        from mcp_codesearch.ops._common import as_op_error  # noqa: PLC0415

        logging.getLogger(__name__).debug("command failed", exc_info=True)
        error = as_op_error(e)
        emit_error(error.code, error.message, json_mode=out.is_json)
        return error.exit_code


if __name__ == "__main__":
    sys.exit(main())
