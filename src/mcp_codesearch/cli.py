"""``codesearch``: semantic code search from the command line.

Only the standard library is imported at module level, so ``--help``,
``--version`` and ``skill`` start instantly. Backends load inside the command
handlers, and only ``codesearch mcp`` imports the MCP SDK.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp_codesearch import __version__

if TYPE_CHECKING:
    from mcp_codesearch.cli_format import Printer
    from mcp_codesearch.ops.models import MultiSearchOpResult

COMMANDS = frozenset("search similar refs status index collections mcp skill".split())

# Query syntax that would otherwise parse as an option (``-path:test`` reads as ``-p ath:test``).
_EXCLUDE_TOKEN = "-path:"
_QUERY_VALUE_OPTIONS = frozenset(
    (
        "-p --path -m --mode -n --limit -l --lang --language --prefix --exclude -f --format --since"
    ).split()
)

# Options that consume the next argument, so implicit-search routing can skip
# their values when looking for the first positional.
_VALUE_OPTIONS = _QUERY_VALUE_OPTIONS | frozenset({"-F", "--file"})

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

Query syntax: fn:NAME, class:NAME, struct:NAME, path:PREFIX, -path:PATTERN,
file:GLOB, scope:function|class, "exact phrase".

Without -p, commands use the enclosing git repository root, or the current
directory outside a repository.

Exit status: 0 success (including no results), 1 runtime error, 2 usage error,
130 interrupted.
"""

Handler = Callable[[argparse.Namespace, "Printer"], Awaitable[int]]


def resolve_target_path(explicit: str | None) -> str:
    """Codebase root to operate on.

    An explicit path is used as given. Otherwise the enclosing git repository
    root is used, so running from a subdirectory reuses the repository's index
    instead of creating a second one; outside a repository, the current directory.
    """
    if explicit is not None:
        return str(Path(explicit).expanduser().resolve())
    import subprocess  # noqa: PLC0415

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        proc = None
    if proc is not None and proc.returncode == 0 and proc.stdout.strip():
        return str(Path(proc.stdout.strip()).resolve())
    return str(Path.cwd().resolve())


def _is_query_token(arg: str) -> bool:
    """Whether ``arg`` is query syntax that merely looks like an option."""
    return arg.startswith(_EXCLUDE_TOKEN) and len(arg) > len(_EXCLUDE_TOKEN)


def _partition_query_args(
    rest: Sequence[str], value_opts: frozenset[str]
) -> tuple[list[str], list[str]]:
    """Split query command args into options and positionals, preserving order."""
    options: list[str] = []
    positionals: list[str] = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--":
            positionals.extend(rest[i + 1 :])
            break
        if arg.startswith("-") and arg != "-" and not _is_query_token(arg):
            options.append(arg)
            if arg in value_opts and i + 1 < len(rest) and rest[i + 1] != "--":
                options.append(rest[i + 1])
                i += 2
                continue
        else:
            positionals.append(arg)
        i += 1
    return options, positionals


def route_argv(argv: Sequence[str]) -> list[str]:
    """Prepare argv for the parser.

    Inserts ``search`` when the first positional is not a command name. For
    search, gathers intermixed options before ``--`` and query tokens (including
    ``-path:PATTERN``) after it.
    """
    args = list(argv)
    pre_cmd: list[str]
    cmd: str
    rest: list[str]
    skip = False
    for idx, arg in enumerate(args):
        if skip:
            skip = False
        elif arg == "--":
            pre_cmd, cmd, rest = [], "search", args
            break
        elif arg.startswith("-") and arg != "-" and not _is_query_token(arg):
            skip = arg in _VALUE_OPTIONS
        elif arg in COMMANDS:
            if arg != "search":
                return args
            pre_cmd, cmd, rest = args[:idx], arg, args[idx + 1 :]
            break
        else:
            pre_cmd, cmd, rest = [], "search", args
            break
    else:
        return args

    options, positionals = _partition_query_args(rest, _QUERY_VALUE_OPTIONS)
    if positionals:
        return [*pre_cmd, cmd, *options, "--", *positionals]
    return [*pre_cmd, cmd, *options]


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
        "--json", action="store_true", default=default(False), help="print JSON to stdout"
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


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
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
            help="codebase root (default: git root, or current directory)",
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
    search.add_argument("--since", metavar="REV", help="only files changed since REV or N.unit.ago")
    search.add_argument("-m", "--mode", choices=("both", "chunk", "file"), default="both")
    search.add_argument("-n", "--limit", type=_positive_int, default=10)
    search.add_argument("-l", "--lang", "--language", dest="lang", metavar="LANG")
    search.add_argument("--prefix", metavar="PATH_PREFIX", help="only paths under this prefix")
    search.add_argument(
        "--exclude", action="append", metavar="PATTERN", help="skip paths containing PATTERN"
    )
    _add_output_options(search)

    similar = command("similar", "find code similar to a snippet")
    similar.add_argument("code", nargs="?", help="snippet; '-' or omitted reads stdin")
    similar.add_argument("-F", "--file", help="read the snippet from a file")
    path_option(similar)
    similar.add_argument("-n", "--limit", type=_positive_int, default=10)
    similar.add_argument("-l", "--lang", "--language", dest="lang", metavar="LANG")
    similar.add_argument(
        "--include-self", action="store_true", help="keep exact matches of the snippet"
    )
    _add_output_options(similar)

    refs = command("refs", "find references to a symbol")
    refs.add_argument("symbol")
    path_option(refs)
    refs.add_argument("-n", "--limit", type=_positive_int, default=20)
    refs.add_argument("--include-definition", action="store_true")
    _add_output_options(refs)

    path_option(command("status", "show index status"))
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
    target.add_argument("--path", help="codebase root")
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


def _hits(root: str, results: list[Any]) -> list[Any]:
    from mcp_codesearch.cli_format import Hit  # noqa: PLC0415

    return [Hit(root, r) for r in results]


async def _cmd_search(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import search as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    query = _query(args)
    paths = args.path or []
    if args.since is not None:
        if len(paths) > 1 or args.global_rank:
            raise OpError(
                "--since cannot be combined with multiple -p paths or --global", "validation"
            )
        if args.lang is not None or args.prefix is not None or args.exclude or args.mode != "both":
            raise OpError(
                "--since does not support -l, --prefix, --exclude, or -m other than both",
                "validation",
            )
        return await _search_changed(args, out, query, paths[0] if paths else None)
    if len(paths) > 1:
        return await _search_many(args, out, query, paths)
    if args.global_rank:
        out.note("--global has no effect with fewer than two -p paths")

    result = await ops.run_code_search(
        query,
        _target(paths[0] if paths else None),
        mode=args.mode,
        limit=args.limit,
        language=args.lang,
        path_prefix=args.prefix,
        exclude_paths=args.exclude,
        use_cache=False,
    )
    hint = result.inferred_language
    out.note(result.index.note)
    out.note(f"query suggests {hint} code; add -l {hint} to filter" if hint else "")
    hits = _hits(result.path, result.results)
    if out.is_json:
        out.json(
            {
                "query": query,
                "path": result.path,
                "index_note": result.index.note or None,
                "language_hint": hint,
                "results": [h.to_json() for h in hits],
            }
        )
    else:
        out.hits(hits)
    if not hits:
        out.note("no results")
    return 0


async def _search_many(args: argparse.Namespace, out: Printer, query: str, paths: list[str]) -> int:
    from mcp_codesearch.ops import search as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    if args.prefix or args.exclude:
        raise OpError("--prefix and --exclude need a single -p path", "validation")
    if not all(p.strip() for p in paths):
        raise OpError("path cannot be empty", "validation")
    result = await ops.run_search_multiple(
        query,
        [str(Path(p).expanduser()) for p in paths],
        mode=args.mode,
        limit=args.limit,
        language=args.lang,
        global_ranking=args.global_rank,
        use_cache=False,
    )
    if result.global_ranking:
        _print_global(result, out, query, len(paths))
    else:
        _print_grouped(result, out, query)
    return 0


def _print_global(result: MultiSearchOpResult, out: Printer, query: str, n_paths: int) -> None:
    from mcp_codesearch.cli_format import Hit  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    if len(result.skipped) == n_paths:
        raise OpError("; ".join(f"{p}: {reason}" for p, reason in result.skipped), "index")
    for path, reason in result.skipped:
        out.note(f"skipped {path}: {reason}")
    notes = {path: index.note for path, index in result.indexes.items() if index.note}
    for path, note in notes.items():
        out.note(f"{path}: {note}")
    hits = [
        Hit(
            h.abs_source,
            h.result,
            {"rank": h.rank, "source": h.source, "rrf_score": round(h.rrf_score, 6)},
        )
        for h in result.hits
    ]
    if out.is_json:
        out.json(
            {
                "query": query,
                "global": True,
                "index_notes": notes,
                "results": [h.to_json() for h in hits],
                "skipped": [{"path": p, "error": reason} for p, reason in result.skipped],
            }
        )
    else:
        out.hits(hits)


def _print_grouped(result: MultiSearchOpResult, out: Printer, query: str) -> None:
    from mcp_codesearch.ops import search as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    sections = result.sections
    failed = [(s.path, s.error) for s in sections if s.error is not None]
    if len(failed) == len(sections):
        raise OpError(
            "; ".join(f"{path}: {ops._first_line(error.message)}" for path, error in failed),
            failed[0][1].code,
        )
    for s in sections:
        if s.error is not None:
            out.note(f"{s.path}: {s.error.message}")
        elif s.index.note:
            out.note(f"{s.path}: {s.index.note}")
    if out.is_json:
        out.json(
            {
                "query": query,
                "global": False,
                "sections": [
                    {
                        "path": s.path,
                        "root": s.abs_path,
                        "index_note": s.index.note or None,
                        "error": s.error.message if s.error else None,
                        "results": [h.to_json() for h in _hits(s.abs_path, s.results)],
                    }
                    for s in sections
                ],
            }
        )
        return
    for s in sections:
        if s.error is None:
            out.heading(s.path)
            out.hits(_hits(s.abs_path, s.results))


async def _search_changed(
    args: argparse.Namespace, out: Printer, query: str, path: str | None
) -> int:
    from mcp_codesearch.ops import search as ops  # noqa: PLC0415

    result = await ops.run_search_changed(query, _target(path), since=args.since, limit=args.limit)
    note = ""
    if not result.changed_files:
        note = f"no files changed since '{args.since}'"
    elif not result.results:
        note = ops.changed_no_match_message(result, "'codesearch index --force'")
    out.note(result.index.note)
    out.note(note)
    hits = _hits(result.path, result.results)
    if out.is_json:
        out.json(
            {
                "query": query,
                "path": result.path,
                "since": args.since,
                "changed_files": len(result.changed_files),
                "index_note": result.index.note or None,
                "note": " ".join(note.split()) or None,
                "results": [h.to_json() for h in hits],
            }
        )
    else:
        out.hits(hits)
    return 0


def _read_snippet(args: argparse.Namespace) -> str:
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    if args.file:
        if args.code is not None:
            raise OpError("give either a snippet or -F FILE, not both", "validation")
        try:
            return Path(args.file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise OpError(f"cannot read {args.file}: {e}", "validation") from e
    if args.code is not None and args.code != "-":
        return str(args.code)
    if args.code == "-" or not sys.stdin.isatty():
        return sys.stdin.read()
    raise OpError("give a snippet, -F FILE, or pipe code on stdin", "validation")


async def _cmd_similar(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import similar as ops  # noqa: PLC0415

    result = await ops.run_find_similar(
        args.snippet,
        _target(args.path),
        limit=args.limit,
        language=args.lang,
        exclude_self=not args.include_self,
    )
    out.note(result.index.note)
    out.note(result.fallback_warning)
    hits = _hits(result.path, result.results)
    if out.is_json:
        out.json(
            {
                "path": result.path,
                "index_note": result.index.note or None,
                "warning": result.fallback_warning or None,
                "results": [h.to_json() for h in hits],
            }
        )
    else:
        out.hits(hits)
    if not hits:
        out.note("no results")
    return 0


async def _cmd_refs(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import similar as ops  # noqa: PLC0415

    result = await ops.run_find_references(
        args.symbol,
        _target(args.path),
        limit=args.limit,
        include_definition=args.include_definition,
    )
    out.note(result.index.note)
    hits = _hits(result.path, result.results)
    if out.is_json:
        out.json(
            {
                "symbol": result.symbol,
                "path": result.path,
                "index_note": result.index.note or None,
                "results": [h.to_json() for h in hits],
            }
        )
    else:
        out.hits(hits)
    if not hits:
        out.note(f"no references found for '{result.symbol}'")
    return 0


def _target(explicit: str | None) -> str:
    """Resolve an optional ``-p`` path, rejecting an empty one."""
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    if explicit is not None and not explicit.strip():
        raise OpError("path cannot be empty", "validation")
    return resolve_target_path(explicit)


async def _cmd_status(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import indexing as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_status  # noqa: PLC0415

    status = await ops.run_index_status(_target(args.path))
    out.emit(status, lambda: format_status(status, "Run 'codesearch index' to index it."))
    return 0


async def _cmd_index(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import indexing as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import IndexInfo, OpError  # noqa: PLC0415

    if not args.dry_run and (args.show_files or args.limit is not None):
        raise OpError("--show-files and --limit require --dry-run", "validation")
    if not args.repair_vocab and (args.apply or args.full):
        raise OpError("--apply and --full require --repair-vocab", "validation")
    if args.repair_vocab:
        if args.path is not None:
            raise OpError("--repair-vocab is global and does not accept -p", "validation")
        return await _repair_vocab(args, out)
    if args.dry_run:
        return await _preview_index(args, out)

    result = await ops.run_index(_target(args.path), force=args.force)
    if out.is_json:
        out.json(
            {
                "path": result.path,
                "force": result.force,
                "files_indexed": result.files_indexed,
                "chunks_indexed": result.chunks_indexed,
                "stats": result.stats.model_dump() if result.stats else None,
            }
        )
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

    result = await ops.run_preview_index(_target(args.path))
    limit = args.limit or 50
    if out.is_json:
        payload: dict[str, Any] = {
            "path": result.path,
            "total_files": result.total_files,
            "total_bytes": result.total_bytes,
            "languages": {lang: len(f) for lang, f in result.files_by_language.items()},
        }
        if args.show_files:
            payload["files"] = result.all_files[:limit]
        out.json(payload)
    else:
        out.text(format_preview(result, args.show_files, limit))
    return 0


async def _collections_list(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_collections  # noqa: PLC0415

    listing = await ops.run_list_collections()
    out.emit(listing, lambda: format_collections(listing, "'codesearch collections cleanup'"))
    return 0


async def _collections_delete(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    result = await ops.run_delete_collection(args.path or "", args.collection_id or "")
    what = "collection" if result.by_id else "index for"
    if not result.deleted:
        raise OpError(f"no {what} {result.target}", "not_found")
    out.emit(result, lambda: f"Deleted {what} {result.target}")
    return 0


async def _collections_cleanup(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_cleanup  # noqa: PLC0415

    result = await ops.run_cleanup_orphans(dry_run=not args.apply)
    if result.failed:
        raise OpError(
            f"failed to delete {len(result.failed)} collection(s): "
            + "; ".join(result.failed)
            + f" (deleted {len(result.deleted)})",
            "index",
        )
    out.emit(result, lambda: format_cleanup(result, "Rerun with --apply to delete."))
    return 0


async def _collections_retire(args: argparse.Namespace, out: Printer) -> int:
    from mcp_codesearch.ops import collections as ops  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_retire  # noqa: PLC0415

    dry_run = not args.apply
    result = await ops.run_retire_embedding_generation(args.fingerprint, dry_run=dry_run)
    if not dry_run and not result["complete"]:
        busy = ", ".join(result["skipped_collections"]) or "unknown"
        raise OpError(
            f"generation {args.fingerprint} is in use (busy: {busy}); nothing deleted",
            "unavailable",
        )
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
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415
    from mcp_codesearch.ops.reports import format_vocab_report  # noqa: PLC0415

    stats = await ops.run_repair_vocabulary(repair=args.apply, full=args.full)
    if stats.failures:
        action = "repair" if args.apply else "audit"
        raise OpError(
            f"vocabulary {action} had {len(stats.failures)} failure(s): "
            + "; ".join(stats.failures),
            "index",
        )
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


def _error(message: str) -> None:
    """Write a failure to stderr: one prefixed line, details indented below it."""
    first, *rest = message.strip().splitlines() or ["unknown error"]
    details = [f"  {line.strip()}" for line in rest if line.strip()]
    sys.stderr.write("\n".join([f"codesearch: error: {first}", *details]) + "\n")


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


def _run_mcp() -> int:
    try:
        from mcp_codesearch.server import main as server_main  # noqa: PLC0415
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] != "mcp":
            raise
        _error("the MCP server needs the 'mcp' package; install it with: pip install mcp")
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
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    try:
        return await handler(args, out)
    except OpError as e:
        _error(e.message)
        return e.exit_code
    except Exception as e:
        import logging  # noqa: PLC0415

        logging.getLogger(__name__).debug("command failed", exc_info=True)
        _error(f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)
        return 1
    finally:
        singletons = sys.modules.get("mcp_codesearch.singletons")
        if singletons is not None:
            await singletons.cleanup_resources()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``codesearch`` command line and return its exit status."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        sys.stderr.write(_SHORT_USAGE)
        return 2
    try:
        args = build_parser().parse_args(route_argv(raw))
    except SystemExit as e:  # --help, --version, and usage errors
        return e.code if isinstance(e.code, int) else 2

    if args.command is None:
        sys.stderr.write(_SHORT_USAGE)
        return 2
    if args.command in ("skill", "mcp"):  # no backend, no event loop
        return _print_skill(args.show_path) if args.command == "skill" else _run_mcp()

    args.verbose += getattr(args, "verbose_1", 0) + getattr(args, "verbose_2", 0)
    try:
        return _run_backend_command(args)
    except KeyboardInterrupt:
        sys.stderr.write("interrupted\n")
        return 130


def _run_backend_command(args: argparse.Namespace) -> int:
    import asyncio  # noqa: PLC0415

    from mcp_codesearch.cli_format import Printer, use_color  # noqa: PLC0415
    from mcp_codesearch.ops.models import OpError  # noqa: PLC0415

    _configure_logging(args.verbose, args.quiet)
    fmt = getattr(args, "format", None) or "text"
    out = Printer(
        fmt="json" if args.json else fmt,
        quiet=args.quiet,
        color=use_color(args.no_color, sys.stdout),
        files_only=getattr(args, "files", False),
    )
    if args.command == "similar":
        # Read stdin before the event loop starts: a blocking read inside
        # asyncio.run() would hold off the first Ctrl-C until EOF.
        try:
            args.snippet = _read_snippet(args)
        except OpError as e:
            _error(e.message)
            return e.exit_code
    return asyncio.run(_execute(_HANDLERS[args.command], args, out))


if __name__ == "__main__":
    sys.exit(main())
