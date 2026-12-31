# mcp-codesearch

Find code by what it does, by name or by exact text. It is a command line tool, `codesearch`, and an MCP server with the same searches for agents.

```console
$ codesearch where are failed requests retried
src/client.py:138-161  function Client._post
138      async def _post(self, payload: dict) -> Response:
139          """Send a request, and wait longer after each failure."""
140          for attempt in range(self.retries + 1):
...
```

- **Nothing to set up.** No server, no API key, no GPU. It reads your files and keeps an index in your cache directory.
- **Fast.** On a codebase of 1,800 files and 38 MB, a search takes 0.07 seconds of CPU time, including the check for files that have changed. The first one builds the index, which takes 29 seconds of CPU time, shared by 8 processes.
- **Good results.** It combines keywords, the meaning of words from a small embedding model that is part of the package, and what it knows about code: definitions, file names, tests. On the [benchmark of semble](https://github.com/MinishLab/semble/tree/main/benchmarks), with 1,249 questions about 63 repositories in 19 languages, it reaches an NDCG@10 of 0.864, about the same as semble itself with 0.856.

## Installation

It needs Python 3.12 or later, on Linux or macOS.

```bash
uv tool install git+https://github.com/michaelkrauty/mcp-codesearch
```

`pipx install` and `pip install` work as well.

## Command line

```bash
codesearch retry with backoff                # by what it does; quotes are not needed
codesearch WorkerPool.reset                  # by name: the definition, and where it is used
codesearch 'fn:parse path:src -path:test'    # definitions with "parse" in the name, below src
codesearch '"connection refused"'            # exact text; the outer quotes are for the shell
codesearch error handling --since main       # only in files changed since a revision or date
codesearch rate limit -p repo-a -p repo-b    # several codebases, or parts of them
codesearch similar -F snippet.py             # code like that in a file, or on stdin
codesearch refs WorkerPool                   # lines with a name, and what they are part of
```

The first hits are shown with their code, short functions as a whole and long classes by their members, and further hits only with their place. The best hit for a description also brings what else fits it in the same file, up to 100 lines together, unless several codebases are searched at once. Useful options are `-n` for the number of hits, `-l` for a language, `--files` for paths only, and `--json`. `codesearch --help` lists all of them.

| Query | Finds |
|---|---|
| `retry with backoff` | Code about this. Names in the query count more. |
| `WorkerPool`, `WorkerPool.reset` | The definitions with exactly this name, and the first ten places that use them: one line for each function, without comments, strings and imports, and tests last. A plain word such as `reset` can also be a description, so at most three definitions with this name come first, and then everything else. |
| `"exact phrase"` | Exact text, in any case if the phrase has no capital letters. Beside other words, code with the phrase comes first. |
| `fn:NAME`, `class:NAME` | Definitions whose name contains `NAME`, those with exactly this name first and with the places that use them. `class:` includes structs, interfaces, enums and the like. Together they find a method of a class. |
| `path:PART`, `-path:PART` | Only, or not, where the path contains `PART`. With a slash, `PART` has to begin at the start of a name: `path:src/` |
| `file:GLOB` | Only files with such a name: `file:*.py` |
| `scope:test`, `scope:impl` | Only tests, or everything else |

Filters can be combined with each other and with everything else.

A codebase is the Git repository around the current directory, or around the path given with `-p`. If that path is only a part of the repository, the search is limited to it. Outside of a repository, a codebase is the directory itself.

Results go to stdout and notes to stderr. The exit status is 0 for success, also if nothing is found, 1 for a failure, 2 for wrong usage and 130 after an interrupt. With `--json`, stdout has one object. For a search, it is `{"results": [...], "truncated": false, "notes": []}`, with `uses` and `more_uses` in addition if a definition is used somewhere, and with `more_in_file` in a result if more of its file fits the query. For an error of any command `{"error": {"code": "...", "message": "..."}}`. The codes are `invalid_input`, `conflict`, `git_error`, `index_error` and `internal_error`.

`codesearch skill` prints a short guide for coding agents that use the command.

## MCP server

```bash
claude mcp add codesearch -- codesearch mcp
```

Other clients need the command `codesearch` with the argument `mcp`, or the command `mcp-codesearch`. The server supports stateless requests of MCP `2026-07-28` and older clients.

| Tool | Description |
|---|---|
| `code_search` | Find code with the same queries as on the command line |
| `find_similar` | Find code like a snippet |
| `find_references` | Find the lines that mention a name |

All of them only read your files. They return the same text as the command, or JSON with `output_format="json"`.

## What is indexed

In a Git repository, all files that are tracked or not ignored, and those of repositories and submodules inside of it. Elsewhere, all files that are not hidden and that no `.gitignore` leaves out. A file named `.codesearchignore`, with the same syntax, leaves out more, also what is tracked.

Not indexed are dependencies such as `node_modules`, lock files, minified code and other files with very long lines, symbolic links, files over 1 MB, and those that are not in a known language. `codesearch index --dry-run` lists what can be. A directory that is left out, such as `node_modules/some-package`, can still be searched if it is given with `-p`.

Definitions are found with [tree-sitter](https://tree-sitter.github.io/) in Bash, C, C++, C#, CUDA, Dart, Erlang, GDScript, GLSL, Go, GraphQL, Haskell, HLSL, Java, JavaScript, Julia, Kotlin, Lua, Objective-C, OCaml, Perl, PHP, PowerShell, Protocol Buffers, Python, R, Ruby, Rust, Scala, Solidity, SQL, Swift, TypeScript, WGSL and Zig, and by the look of the lines in other languages. Markdown hits name their section, as `Setup > Credentials`, and of Jupyter notebooks the code is indexed.

## The index

Each codebase has one SQLite file in `~/.cache/codesearch`. Every search updates it first, so there is nothing to maintain: a damaged index is built again, a new work tree of a repository starts from the index of another one, and whenever a new index is made, those whose codebase is gone are deleted. `codesearch status` describes the index of a codebase, and with `--all` lists them all. `codesearch index --force` builds one from scratch. If the cache directory cannot be written, as in the sandbox of an agent, the index is in a temporary directory.

| Environment variable | Default | |
|---|---|---|
| `CODESEARCH_CACHE_DIR` | `~/.cache/codesearch` | Where the indexes are |
| `CODESEARCH_MAX_FILE_SIZE_KB` | `1000` | The largest file to index |

## How it works

Files are cut into pieces of about 20 lines along their syntax. For each piece, the index has the words, with identifiers also split into their parts, and one vector of 128 bytes: the mean of the vectors of its words, which come from a static embedding model. Thus nothing has to run a neural network, neither for the index nor for a query.

A search takes the best pieces by keywords ([BM25](https://www.sqlite.org/fts5.html#the_bm25_function)), sorts them by meaning too, and combines both orders. Then definitions of what the query names move up, as do files whose path matches the query, while tests, examples and documentation move down.

The uses of a name are read from the files: the index tells which of them have its words, and the syntax what is a comment, a string or an import. What `pool.reset()` calls cannot be known without the types of the language. For `WorkerPool.reset`, it counts as a use because `pool` is a part of the name of the class.

The way to cut files and to rank hits follows [semble](https://github.com/MinishLab/semble), and the embedding model is [blink-code-16M](https://huggingface.co/minishlab/blink-code-16M), both by [Minish](https://minish.ai).

## Development

```bash
uv sync
uv run pytest
uv run ruff check
uv run mypy src
```

## License

Apache-2.0. For the embedding model and what is based on semble, see [their license](src/mcp_codesearch/data/NOTICE).
