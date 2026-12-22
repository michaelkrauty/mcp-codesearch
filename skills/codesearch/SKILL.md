---
name: codesearch
description: Semantic code search from the shell. Use to find code by what it does ("where are retries handled", "auth middleware"), to locate symbols, usages, and similar code, or to search only recently changed files, when you do not know the exact text to grep for.
---

# codesearch

`codesearch` ranks indexed code by meaning, not by literal text. It indexes a codebase on first use and updates the index incrementally on every later call, so there is no setup step.

## When to use it

- Use `codesearch` when you know what the code does but not what it is called, when exploring an unfamiliar codebase, or when grep returns too much or nothing.
- Use `grep`/`rg` for exact strings, identifiers you already know, and exhaustive "every occurrence" checks. Semantic results are ranked and capped by `-n`, not exhaustive.

## Commands

```bash
codesearch "retry with exponential backoff"     # search (the default command)
codesearch auth middleware -n 5 -l python        # unquoted words form one query
codesearch search "parse config" -p ../other    # explicit search, explicit codebase
codesearch "rate limit" -p repo_a -p repo_b     # several codebases, grouped per codebase
codesearch "rate limit" -p a -p b --global       # several codebases, one fused ranking
codesearch changed "error handling" --since main # only files changed since a revision
codesearch similar -F snippet.py                 # code similar to a snippet (or inline, or stdin)
codesearch refs UserService --include-definition # chunks that mention a symbol
codesearch status                                # index status and embedding identity
codesearch index [--force]                       # update now, or rebuild from scratch
codesearch preview --show-files                  # what would be indexed
codesearch collections [list|delete|cleanup|retire]  # cleanup/retire: dry run unless --apply
codesearch vocab [--repair [--full]]             # audit or repair the sparse vocabulary
```

Search options: `-m both|chunk|file`, `-n N` (default 10), `-l LANG`, `--prefix PATH`, `--exclude PATTERN` (repeatable), `-f text|markdown|json`, `--files` (matching file paths only, one per line).

Without `-p`, commands run against the enclosing git repository root (outside a repository, the current directory), so a subdirectory reuses the repository's index. Paths in text output are relative to the current directory when inside it.

To search for a word that is also a command name, put `--` first: `codesearch -- status`.

## Query syntax

- `fn:name` / `function:name`, `class:name`, `struct:name`: symbols by name
- `path:src/api`, `-path:test`: include or exclude by path
- `file:*.rs`: filename glob
- `scope:function`, `scope:class`: restrict chunk types
- `"exact phrase"`
- Combine freely: `fn:validate path:src/auth -path:test`

## Output contract for agents

- `--json` prints one JSON object on stdout, including when there are zero results. Each result has `path` (relative to the codebase root), `file` (absolute), `score`, `type`, `language`, `chunk_type`, `name`, `start_line`, `end_line`, and `content`.
- Index updates, language hints, and warnings go to stderr, never stdout. In JSON they also appear as fields such as `index_note`, `language_hint`, and `warning`. `-q` silences the stderr notes.
- Global options (`--json`, `-q`, `-v`, `--no-color`) work before or after the command.
- Exit status: `0` success (including no results), `1` runtime failure (backend unavailable, git error, index problem, partial cleanup or vocabulary failure), `2` invalid usage, `130` interrupted. On any non-zero exit, stdout is empty and stderr starts with a `codesearch: error:` line.

## Tips

- Describe behavior in plain words; add `-l LANG` or `path:` when the codebase mixes languages or layers.
- `-m file` finds the right files fast; `-m chunk` returns functions and classes.
- If an error says the index was built with a different embedding identity, run the `codesearch index --force` command it prints.
- `codesearch mcp` runs the same engine as an MCP server on stdio, for clients that prefer MCP tools.
