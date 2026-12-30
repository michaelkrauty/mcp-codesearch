# mcp-codesearch

Semantic code search with AST-aware chunking, hybrid vectors, and query syntax, available as the `codesearch` command line tool and as an MCP server (`mcp-codesearch`, or `codesearch mcp`). Both share one index.

The MCP server supports stateless MCP `2026-07-28` requests and legacy MCP clients from the same stdio server through the official Python SDK v2.

## Prerequisites

- **Python 3.12+**
- **Linux or macOS** (uses POSIX file locking via vector-core; not compatible with Windows)
- [Qdrant](https://qdrant.tech/) vector database 1.16 or later (default: `localhost:6333`)
- An OpenAI-compatible embedding API (e.g., llama.cpp, Ollama, or any `/v1/embeddings` endpoint; default: `localhost:8080`)

## Installation

Requires [vector-core](https://github.com/michaelkrauty/vector-core).

```bash
pip install git+https://github.com/michaelkrauty/vector-core.git@v2.0.3
pip install git+https://github.com/michaelkrauty/mcp-codesearch.git
```

Or clone both repos and install locally:

```bash
git clone https://github.com/michaelkrauty/vector-core.git
git clone https://github.com/michaelkrauty/mcp-codesearch.git
pip install -e vector-core/
pip install -e mcp-codesearch/
```

The opt-in `VECTOR_EMBEDDING_INPUT_ENCODING=token_ids` mode requires the `tokenizer` extra: install it with `pip install 'vector-core[tokenizer] @ git+https://github.com/michaelkrauty/vector-core.git@v2.0.3'` or `uv sync --extra tokenizer` in a checkout, and configure the matching local tokenizer. Text remains the default input encoding.

## Quick Start

### Command line

```bash
codesearch "retry with exponential backoff"      # search the current git repository
codesearch auth middleware -n 5 -l python         # unquoted words form one query
codesearch '"exact phrase"'                       # double quotes inside single ones for the shell
codesearch "rate limit" -p repo_a -p repo_b --global
codesearch "error handling" --since main --prefix src
codesearch similar -F snippet.py
codesearch refs UserService
codesearch status
codesearch index --force
codesearch index --dry-run --show-files
codesearch index --repair-vocab
codesearch collections ls
codesearch collections rm path/to/repo  # delete an index
codesearch collections cleanup          # dry run; add --apply to delete
```

A query that is not a command name runs a search (`codesearch -- status` searches for the word "status"). A lone word that is almost a command name, such as `statsu`, is reported as a mistake instead of being searched for. The first search indexes the codebase; later calls update the index incrementally.

`--files` prints matching file paths only. Global options (`--json`, `-q`, `-v`, `--no-color`) work before or after the command. Index updates, hints, and warnings go to stderr, unless `-q` silences them. Exit status is `0` on success (including no results and a closed pipe), `1` on a runtime failure, `2` on invalid usage, and `130` when interrupted. Collection cleanup, retirement, and vocabulary repair are read-only unless `--apply` is given. Use `codesearch <cmd> --help` for command options.

### Which index is used

Without a path, or with `.`, the CLI and the MCP tools use the root of the enclosing Git repository, or the current directory outside of one. A repository or an index of the home directory does not count for the directories below it.

Any other path is taken as given. If it lies in a codebase that is already indexed, a search uses that index and returns only what is below the path, instead of indexing the same files again. This stops at the root of a Git repository, so a nested repository gets an index of its own, and it leaves out directories that the ignore rules of the codebase exclude. `codesearch index -p DIR` always makes `DIR` the root of an index.

`--prefix` and `path_prefix` are relative to the path that is searched, or absolute, and cannot lead out of it.

### JSON output

For scripts and agents, `--json` prints one JSON object on stdout. Searches and lists, from the CLI and from MCP tools with `output_format="json"`, have the same form:

```json
{"results": [], "truncated": false, "notes": []}
```

`truncated` tells that more was found than the limit admits, and `notes` holds what otherwise goes to stderr, such as index updates or the reason for an empty result. Further fields describe the search, such as `path`, the directory that the paths of the results are relative to. A search over several codebases tells for each result the `source`, which is the path as given, and the `root` that its path is relative to. It lists codebases it could not search in `skipped`.

An error is an object too, on stdout in the CLI and marked as an error in MCP:

```json
{"error": {"code": "invalid_input", "message": "path does not exist: /missing"}}
```

The codes are `invalid_input`, `not_found`, `conflict`, `index_error`, `git_error`, `embedding_service_error`, `qdrant_error` and `internal_error`. Missing, invalid and unknown arguments of an MCP tool are `invalid_input`, and so is text that the embedding service rejects, for example because it is too long.

### Agent skill

`codesearch skill` prints a usage guide for coding agents (the same file as [`skills/codesearch/SKILL.md`](skills/codesearch/SKILL.md)); `codesearch skill --path` prints where it is installed.

### MCP server

Run `codesearch mcp` (or `mcp-codesearch`) to start the stdio server.

```bash
# Register with Claude Code:
claude mcp add codesearch -- mcp-codesearch

# Or add to your MCP client config (e.g., claude_desktop_config.json):
# {
#   "mcpServers": {
#     "codesearch": {
#       "command": "mcp-codesearch",
#       "env": {
#         "VECTOR_QDRANT_URL": "http://localhost:6333",
#         "VECTOR_EMBEDDING_URL": "http://localhost:8080",
#         "VECTOR_EMBEDDING_MODEL": "your-model-name",
#         "VECTOR_EMBEDDING_DIM": "768"
#       }
#     }
#   }
# }
```

## Features

- **Hybrid Search**: Dense embeddings + sparse BM25 with RRF fusion; keyword search alone, with a warning, while the embedding service is unavailable
- **AST-Aware Chunking**: Tree-sitter extracts functions, classes, methods with context
- **Complete Source Coverage**: Source gaps and oversized symbols are indexed as lossless spans, including single-line and Unicode source
- **18 Languages with AST Support**: Python, JS/TS, Go, Rust, Java, C/C++, Ruby, PHP, Swift, Kotlin, Scala, C#, SQL, JSON, YAML, TOML (line-based fallback for Bash, HTML, CSS, and other file types)
- **Query Syntax**: `function:name`, `class:name`, `file:pattern`, `path:part`, `-path:exclude`, `scope:function`
- **Incremental Indexing**: Change detection via mtime+size before hashing
- **Resumable Indexing**: Durable batch journal resumes interrupted builds without discarding completed work
- **Persistent Embedding Reuse**: Exact-input cache avoids recomputation across clones and worktrees
- **Cross-Process Coordination**: Global embedding capacity and consistent search/index snapshots
- **Progress-Aware Operations**: Long tool calls emit MCP progress heartbeats so compatible clients can extend request deadlines while indexing continues
- **Query Preprocessing**: Synonym expansion (`fn` → `function`, `db` → `database`)
- **Flexible Ignores**: Nested `.gitignore`, `.git/info/exclude`, and `.codesearchignore` (gitignore syntax) honored at every directory level

## MCP Tools (6)

| Tool | Description |
|------|-------------|
| `code_search` | Search with auto-indexing; use `paths` for multiple codebases or `since` for Git changes, which combines with every filter |
| `find_similar` | Find code similar to a snippet |
| `find_references` | Find indexed uses of a symbol |
| `index_codebase` | Index incrementally, rebuild with `force`, preview with `dry_run`, or audit and repair with `repair_vocab` |
| `index_status` | Check file count, pending changes, and embedding identity |
| `manage_collections` | List, delete, clean up, or retire collections; only lists and previews unless `dry_run=False` |

Annotations tell clients that the first three tools and `index_status` are read-only, and that `manage_collections` can delete.

## Query Syntax

```bash
# Natural language (semantic search)
code_search("websocket reconnection logic")

# Function search
code_search("function:handleRequest")
code_search("fn:handleRequest")  # alias

# Class search
code_search("class:WebSocketClient")
code_search("cls:WebSocketClient")  # alias

# Path filtering: path: and -path: match any part of the directories, so path:src
# also finds lib/mysrc/. Use path_prefix (--prefix) for a real path prefix.
code_search("auth path:src/services")
code_search("test -path:vendor -path:node_modules")
code_search("auth", path_prefix="src/services")

# Filename filtering (glob, case-insensitive, matches filename only)
# Pushed into the retrieval layer when possible, so a match in the named
# file is found even if it would rank below the candidate pool
code_search("connection pooling file:db.py")
code_search("schema migration file:*.sql")

# Struct search (Rust, C, Go)
code_search("struct:Message")

# Combined
code_search("function:process_data path:src -path:test")

# A method of a class
code_search("fn:reset class:WorkerPool")

# Exact phrase in double quotes, alone or with filters
code_search('"exact function name"')
code_search('"exact function name" path:src file:*.py')
```

A query of one word also looks up what is defined under that name, and puts it first. Use `fn:NAME` or `class:NAME` to restrict named results to functions and methods or to types. Inside a quoted phrase, even `path:src` or `fn:run` is literal text. A phrase can contain quotes, and a query that starts and ends with one is a single phrase: `"join(" ")"` finds `join(" ")`. Several phrases side by side, such as `"first" "second"`, are an error. Quotes among other words do not ask for an exact match.

The language filter (`-l`, `language`) takes a name or a file extension in any case, such as `typescript`, `ts` or `tsx`. An unknown one is an error that lists the languages.

`codesearch similar -F FILE` leaves out the file itself if it is in the codebase, but shows copies elsewhere. For any other snippet, the CLI and `find_similar` leave out the chunks it contains. `--include-self` or `exclude_self=False` keeps them.

### Synonym Expansion

Common abbreviations automatically expanded:
- `fn`, `func` → `function`
- `cls` → `class`
- `db` → `database`
- `ws` → `websocket`
- `auth` → `authentication`, `authorization`
- `req`, `res` → `request`, `response`

### Additional Query Syntax

```bash
# Alternative function search aliases
code_search("def:processData")
code_search("method:handleRequest")

# Type/struct alias
code_search("type:UserConfig")

# Scope filters (restrict to chunk types)
code_search("error scope:function")    # Only function chunks
code_search("model scope:class")       # Only class chunks
code_search("validate scope:test")     # Only test functions
code_search("handler scope:impl")      # Non-test code only
# scope:method is an alias for scope:function; scope:struct, scope:enum,
# scope:interface, scope:type and scope:module are aliases for scope:class
```

## Search Modes

| Mode | Description |
|------|-------------|
| `file` | Best summary or source match per file, returned with its overview |
| `chunk` | Function/class-level results (detailed) |
| `both` | Combined ranking (default) |

With `--global`, results from multiple roots show their rank in the combined list. In file mode, a file reachable through two roots is listed only once, even if a different passage won in each root. Filters that cannot be applied directly by the index can require a wider search. Chunk searches, references and similarity searches retry with up to 1,000 candidates when too few survive. Use a text search for an exhaustive list of occurrences.

## Source chunks

Tree-sitter extracts semantic units:
- Functions (with docstrings)
- Classes (with methods if small, or overview + separate methods if large)
- Methods (with parent class context)
- Modules (imports, top-level statements)

C# chunks include named types, methods, constructors, operators, properties, fields and events. Top-level statements and other text outside definitions remain searchable.

Markdown splits at ATX headings (`#` through `######`) outside fenced code blocks. A hit shows the heading path, such as `Setup > Credentials`. Each title in the path is limited to 80 characters without shortening the source text. Tiny parent and child sections can share a chunk. Long sections split into overlapping line windows within the same section. Files without these headings use ordinary line windows.

On the first incremental index after upgrading from 3.0, only Markdown and C# files need new chunks without a source edit. There is no need to force a rebuild. `codesearch index --dry-run --show-files` lists all discoverable files, not just the changes.

AST definitions are supplemented with source spans for every uncovered region, including module-level statements and attributes in large classes. Auxiliary summaries do not replace source coverage. All source chunks are partitioned without dropping text to fit the complete formatted embedding budget, including role and import prefixes. Each segment has its own dense and sparse vectors, complete stored content, language and symbol metadata, and UTF-8 byte offsets. File searches rank matching summaries and source chunks, then return the strongest match per file.

Embedding inputs are complete or rejected explicitly. Configure the deployment's supported token budget and tokenizer through vector-core; oversized queries produce an input error rather than silently searching a prefix. Text and Markdown results show previews, while JSON exposes full stored segments and their byte offsets. Indexing preparation failures are reported and do not mark failed files complete.

## Path Boosting

The path decides between hits of about the same relevance. Source directories (`src/`, `lib/`, `core/`, `app/`, `pkg/`) move a hit up by about one place, while tests, mocks, and vendored or generated code move it down by up to about four. Exact matches always come first.

## Git Integration

`code_search(since=...)` and `codesearch QUERY --since WHEN` search only files changed since a Git revision or time, including uncommitted changes and untracked files that are not ignored. They combine with the language, path, and mode filters.

```bash
code_search("auth logic", since="HEAD~5")      # also HEAD^, a tag or a commit
code_search("database", since="main")          # since HEAD diverged from main
code_search("retry", since="@{u}")             # not pushed yet
code_search("fix", since="2026-12-01")         # from the start of that day
code_search("config", since="3.days.ago", path_prefix="src")
```

The changed files are applied as a retrieval-layer filter, so results are ranked
within them rather than intersected against a bounded whole-codebase
candidate pool (change sets over 500 files fall back to post-filtering).

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `VECTOR_QDRANT_URL` | `http://localhost:6333` | Qdrant server |
| `VECTOR_EMBEDDING_URL` | `http://localhost:8080` | OpenAI-compatible embeddings API |
| `VECTOR_EMBEDDING_MODEL` | *(required)* | Embedding model name (e.g., `nomic-embed-text`, `text-embedding-3-small`) |
| `VECTOR_EMBEDDING_DIM` | `0` | Vector dimension of your model (e.g., `768`, `1536`); `0` asks the API at startup |
| `VECTOR_EMBEDDING_CACHE_NAMESPACE` | *(unset)* | Stable deployed model revision; setting it enables persistent exact-input embedding reuse |
| `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` | `0` | Active embedding HTTP attempts across local MCP processes; `0` disables the global limit |
| `VECTOR_EMBEDDING_QUERY_RETRY_TIMEOUT_SECONDS` | `5` | How long a search, including the index update before it, keeps retrying while the embedding service is unavailable |
| `VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS` | `600` | The same for `codesearch index` and `index_codebase`, which can outlast a restart of the service |

> **Changing the embedding model.** Restart the MCP server after changing embedding configuration. The next search builds a separate index from source files, with its own sparse vocabulary; no forced rebuild is required. The embedding identity includes the model, deployment namespace, endpoint, verified vector dimension, and input preprocessing. Previous collections and vocabulary databases are retained, including legacy indexes whose provenance is unknown. `manage_collections()` shows retained generations, while status, repair, deletion, and orphan cleanup operate only on the configured identity. Returning to a previous configuration reuses that generation after reconciling source edits and deletions. Change `VECTOR_EMBEDDING_CACHE_NAMESPACE` whenever the same model name serves different weights or behavior.

The storage identity also includes the indexing-representation suffix `:codesearch-source-v1` in its preprocessing field. This suffix is applied once and remains frozen for a storage instance; it does not alter the embedding client's identity or cache keys. Changing the source policy selects a separate collection and vocabulary even when the embedding model and source files are unchanged. Collection metadata records `source_policy_version`. Full-source generations are rebuilt from source files, never from earlier truncated payloads; unavailable source roots and their retained generations remain untouched.

### Embedding profiles

Instead of environment variables, embedding settings can come from a named profile in vector-core's `~/.config/vector-core/embedding.toml`. An `mcp-codesearch` entry under `[servers]` overrides the active profile for this server:

```toml
active = "small"

[servers]
mcp-codesearch = "code"

[profiles.small]
url = "http://localhost:8080"
model = "small-embedder"
dim = 768

[profiles.code]
url = "http://localhost:8080"
model = "code-embedder"
dim = 1024
cache_namespace = "code-v1"
```

`VECTOR_EMBEDDING_*` variables override profile values. Remove `VECTOR_EMBEDDING_MODEL` when using profiles: if it names a different model, the profile is ignored. `index_status` shows the profile and embedding identity in use.

### Retiring a generation

`manage_collections(action="retire", fingerprint=...)` lists the collections, vocabulary, and journal entries of a generation you no longer need; pass `dry_run=False` to delete them. The fingerprint is the 64-character part of the collection name shown by `manage_collections()`. The active generation is refused, and if any collection or lock in the generation is still in use, nothing is deleted. Stop servers still configured for the old generation first.

Codesearch-specific settings (configured via environment variables with the `CODESEARCH_` prefix):

| Variable | Default | Description |
|----------|---------|-------------|
| `CODESEARCH_CLASS_SPLIT_THRESHOLD` | `50` | Lines threshold for splitting large classes |
| `CODESEARCH_CHUNK_MIN_LINES` | `10` | Merge chunks smaller than this |
| `CODESEARCH_CHUNK_MAX_LINES` | `500` | Max lines per fallback chunk |
| `CODESEARCH_CHUNK_OVERLAP_LINES` | `25` | Overlap between fallback chunks |
| `CODESEARCH_BM25_B` | `0.4` | How much keyword search discounts long chunks, from `0` (not at all) to `1`; replaces `VECTOR_BM25_B` here and applies to files indexed from then on |
| `CODESEARCH_SEARCH_CACHE_MAX_SIZE` | `100` | Max cached search results |
| `CODESEARCH_SEARCH_CACHE_TTL_SECONDS` | `300` | Search cache TTL (seconds) |
| `CODESEARCH_SEARCH_CACHE_EVICTION_RATIO` | `0.2` | Fraction of cache to evict when full |
| `CODESEARCH_UPSERT_BATCH_TIMEOUT` | `300` | Batch operation timeout (seconds) |
| `CODESEARCH_UPSERT_CONCURRENCY` | `1` | Max concurrent upsert batches |
| `CODESEARCH_CONSISTENCY_NAMESPACE` | *(derived)* | Optional stable journal/lock identity when equivalent Qdrant URLs are used by different processes |

## Change Detection

Fast incremental updates:
1. Check mtime + size (skip unchanged files)
2. Hash only modified files
3. Re-index only changed chunks

Avoids full re-embedding on every search.

A first index of a large codebase can take hours. While another process works on
it, a search waits a few seconds, then uses what is stored so far, with a note that
the results can be incomplete. `codesearch status` shows the progress.

Files that cannot be read for the moment, such as those on a network share that is
offline, stay in the index as they were, and a warning names them.

Interrupted full indexes retain complete batches. The next search resumes files
that are absent or were part of an ambiguous write rather than rebuilding the
whole collection. Qdrant and the shared sparse vocabulary are coordinated by a
durable intent journal; searches run against one settled generation.

## Vocabulary Repair

```bash
# Read-only consistency audit
index_codebase(repair_vocab=true)

# Repair count mismatches and remove registrations with no collection
index_codebase(repair_vocab=true, apply=true)

# Reconstruct every live contribution, including same-count frequency drift
index_codebase(repair_vocab=true, apply=true, full=true)
```

If the vocabulary itself is gone, for example along with a deleted cache
directory, an index cannot be repaired. Searching it then asks for a rebuild with
`index_codebase(force=true)`.

Qdrant's stored sparse indices are authoritative during reconstruction, so the
repair preserves existing append-only token IDs and does not require dense
re-embedding. Pending interrupted operations are recovered first. Collections
are processed safely one at a time; repeat the audit if indexing changed the
collection set concurrently.

Point writes and deletes use Qdrant's server-confirmed, strong ordering, and
local cancellation waits for accepted requests to finish before recovery. Hard
process-crash recovery assumes the Qdrant transport does not deliver an older
request to the permanent leader after the later strong-ordered recovery delete.

## Ignoring files

File discovery honors gitignore-syntax exclude rules at **every** directory level:

- **`.gitignore`**: nested `.gitignore` files are respected, matching git semantics (deeper files override shallower, `!` negations re-include).
- **`.git/info/exclude`**: repo-local excludes that are not committed to git.
- **`.codesearchignore`**: exclude paths from indexing *without* changing git's behavior. Same syntax as `.gitignore`; useful for vendored code, generated files, or large data you want tracked by git but kept out of the index.

Ignored directories are pruned during traversal, so excluded subtrees cost nothing. The global `core.excludesFile` is intentionally not consulted, so indexing stays reproducible regardless of per-machine git configuration.

Complete coverage applies to discovered UTF-8 source: hidden paths, symlinks, dependency/build directories, unsupported extensions, empty or unreadable files and ordinary files above `VECTOR_MAX_FILE_SIZE_KB` (default 500 KB) remain outside discovery. Invalid UTF-8 is skipped with an explicit warning rather than replaced with invented source characters; original newline sequences are preserved. Notebook coverage remains code-cell-only. Use `index_codebase(dry_run=True)` to inspect the selected files before indexing.

## Storage

| Data | Location |
|------|----------|
| Index | Qdrant collection `csg_{embedding_identity}_{path_hash}` |
| Metadata | Stored in Qdrant point payloads |
| Sparse vocabulary | `~/.cache/vector-core/codesearch_vocabulary_{embedding_identity}.db` |
| Embedding cache | `~/.cache/vector-core/embeddings.db` when a namespace is configured |
| Recovery journal | `~/.cache/vector-core/codesearch_index_journal_v2.db` |

Each indexed codebase gets a unique collection for its path and embedding identity. Retained generations are never automatically deleted.

## Supported Languages

**Full tree-sitter AST support (18 languages):**
Python, JavaScript, TypeScript, Go, Rust, Java, C, C++, Ruby, PHP, Swift, Kotlin, Scala, C#, SQL, JSON, YAML, TOML

**Section and line fallback:** Markdown uses heading paths. Files without a usable parser or recognized sections use line windows.

**Jupyter notebooks (`.ipynb`):** Notebooks are indexed by their *code*. Code cells are extracted (markdown, raw, and output cells are skipped) and chunked as Python with full AST support, so a notebook's functions and classes are searchable just like any other source file. Code-less or unparseable notebooks are skipped.

## Tests

`uv run pytest` uses temporary data and ignores normal service settings. To run integration tests, set `MCP_CODESEARCH_TEST_QDRANT_URL` to a disposable Qdrant instance. Full indexing and search tests also need `MCP_CODESEARCH_TEST_EMBEDDING_URL` and, if required by the endpoint, `MCP_CODESEARCH_TEST_EMBEDDING_MODEL`. The tests create and delete collections and probe the model to determine its vector size.

## Dependencies

Requires vector-core components:
- EmbeddingClient, GlobalVocabulary (embeddings)
- QdrantStorage, HybridSearcher (storage)

External libraries:
- tree-sitter-language-pack (AST parsing)
- pathspec (.gitignore / .codesearchignore support)
