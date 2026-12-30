# Changelog

## [4.3.0] - 2026-12-30

### Changed

- A search needs about half of the CPU time, such as 0.07 instead of 0.13 seconds in a codebase of 1,800 files. It only loads the modules and the words of the model that it needs, and leaves it to the system to clean up behind it.
- The uses of a name that occurs in many files are found up to five times as fast, and an exact phrase about twice as fast.

## [4.2.1] - 2026-12-30

### Fixed

- The log of changes beside an index (`*.db-wal`) grew with every change of the code, without an end, as SQLite only starts it over in a process that goes on writing, and every search is a process of its own. Each search had to read all of it. Now it is emptied when it has more than 4 MB.

## [4.2.0] - 2026-12-30

### Changed

- The answer to a question is in the output more often, so that no file has to be opened. The best hit for a description now brings what else fits it in the same file, up to 100 lines together. With 106 questions about 12 projects, the lines with the answer were shown in 73 cases instead of 51, and the output was no longer than before. With `--json`, these places are in `more_in_file` of this result. In a search in several codebases at once, nothing changes.

### Fixed

- Matches directly after a function that was already shown could be missing from the results.
- A hit that filled the output to the last line was not shown.
- A long function or class that was found by an exact phrase was shown without the line that has it.
- A short Rust module could be shown together with the tests in it, even with `scope:impl`.

## [4.1.0] - 2026-12-30

### Added

- A query that is only a name, such as `WorkerPool.reset`, shows the definitions with exactly this name, and then the first places that use them: one line for each function, without comments, strings and imports, and tests last. `fn:NAME` and `class:NAME` show these places too, if something has that name. With `--json`, they are in `uses`.
- A plain word such as `reset` can be a name as well: up to three definitions with this name come first.
- A class of more than 100 lines is shown by its beginning and the lines where its members begin.

### Changed

- Of several definitions with the same name, one in a file that is called like it comes first, and then the longest. Those in tests, examples and the like still come last, and those in benchmarks now do, too.

### Fixed

- `fn:NAME` failed with a `TypeError` if a function and a method on the same line had the same name.
- A search could find nothing if another process ran `codesearch index --force` at the same moment.

## [4.0.0] - 2026-12-30

codesearch no longer needs Qdrant, an embedding server or a GPU. It has a new engine: one SQLite file for each codebase, and a static embedding model that is part of the package. The first search in a codebase takes seconds instead of minutes to days, depending on the embedding server. Later ones take about 0.13 seconds of CPU time instead of 1.5, and do not wait for embeddings after edits. Results are better too: with the subjects of 376 commits in Rich and pytest as queries, the first changed file has a mean reciprocal rank of 0.64 and 0.77, compared to 0.58 and 0.74 with the old engine and a transformer model.

There is nothing to migrate: the first search builds the new index. What is left of the old one can be deleted: the Qdrant collections whose names start with `csg_` or `codesearch_`, and the files `codesearch_*.db` in the cache directory of vector-core. If you installed with the extra `tokenizer`, install again without it.

### Added

- `codesearch` shows the code of the first hits instead of their first six lines, and short functions as a whole, so that it seldom has to be read again.
- `codesearch refs` shows each line that mentions a name, with the function or class it is in, first where the name is defined.
- A path given with `-p` can be a file, or a directory that Git ignores.
- `fn:Pool.reset` finds a method by its class. A quoted value of a filter can contain spaces. `scope:test` and `scope:impl` know the test modules in Rust files.
- 75 languages and formats instead of 25, with definitions in 35 of them instead of 18.
- A new work tree of a repository starts from the index of another one.
- The index is in a temporary directory if the cache directory cannot be written, as in the sandbox of an agent.

### Changed

- The index covers a whole repository, also if the search is limited to a part of it. `-p .` limits it to the current directory; without `-p`, all of the repository is searched.
- Several codebases are always searched for one common ranking.
- Files up to 1 MB are indexed. The settings are `CODESEARCH_CACHE_DIR` and `CODESEARCH_MAX_FILE_SIZE_KB`. Those of vector-core have no effect any more.
- `path:` also looks at the names of files, as `-path:` does. A phrase in quotes beside other words brings the code with it to the top.
- `codesearch index --dry-run` lists all files. `codesearch status --all` lists the indexes. Those of codebases that are gone are deleted by themselves.
- In JSON, a result has `file`, `path`, `start_line`, `end_line`, `language`, `kind`, `name`, `score` and `content`.

### Removed

- The options `--mode`, `--global`, `--prefix`, `--exclude`, `--format`, `--include-self`, `--include-definition`, `--repair-vocab`, `--apply`, `--full` and `--show-files`, and the command `collections`. Use `--files` for files instead of pieces, `-p` for a part of a codebase, and `-path:PART` to leave something out.
- The MCP tools `index_codebase`, `index_status` and `manage_collections`, and the parameters `mode`, `global_ranking`, `path_prefix`, `exclude_paths`, `exclude_self` and `include_definition`. `path` of `code_search` takes a list instead of `paths`.

## [3.2.2] - 2026-12-29

This release uses vector-core 2.0.3. Existing indexes need no rebuild.

### Fixed

- Searches work while another process builds or updates the index, which can take hours for a large codebase. After a few seconds they use what is stored so far and say that the results can be incomplete. `codesearch status` then shows the progress, with `"updating": true` in JSON. All of them used to wait silently for up to an hour and then fail.
- `codesearch index` says when it waits for another process. Deleting an index that is being updated fails after a few seconds instead of an hour.

## [3.2.1] - 2026-12-26

This release uses vector-core 2.0.3. Existing indexes need no rebuild.

### Fixed

- Interrupting a forced rebuild could erase the record of an earlier unfinished write. Ordinary indexing now retains that record so it can remove stale hits for files deleted between attempts.

### Changed

- Search and collection listings make fewer Qdrant requests. Indexing reuses collection metadata within the current operation and avoids recreating text indexes that already exist.
- The skill shows how to request just file paths or read whole matching chunks.

## [3.2.0] - 2026-12-26

This release uses vector-core 2.0.2. Existing indexes keep working, and nothing is embedded again. The Go and front matter changes apply to files as they change, or to all of them after `codesearch index --force`.

### Added

- A quoted phrase can stand beside filters: `'"exact phrase" path:src'`. It used to turn into a search by meaning. Empty quotes and queries of several phrases are errors.
- The language filter accepts file extensions and common short names in any case, such as `ts`, `py` or `cs`. An unknown language is an error that lists the supported ones, where it used to find nothing.
- `fn:Reset class:WorkerPool` finds a method of a class. It could not match before.

### Fixed

- `codesearch similar -F FILE` leaves out the file itself, and `find_similar` leaves out every chunk of the snippet. Only a chunk equal to the whole snippet was left out before.
- Go types have names, also in grouped declarations, so `struct:NAME` and file summaries find them. Go methods record the type they belong to.
- Go imports come from import declarations only, not from other strings near the top of the file.
- Comments in the YAML front matter of a Markdown file are no longer headings.

## [3.1.0] - 2026-12-26

This release uses vector-core 2.0.1. The next incremental index refreshes Markdown and C# files. Unchanged files in other languages need no work. Embedding fingerprints are unchanged.

### Added

- Markdown hits show a path such as `Setup > Credentials`. ATX headings outside code fences start sections. Long sections split within their boundaries, and a short introduction can share a hit with its first subsection.
- C# indexing recognizes named types and members, including constructors, operators, properties, fields and events. Statements outside definitions stay searchable.

### Fixed

- Quoted phrases keep literal filter syntax. Function and type searches check the declaration kind, and directory filters no longer match filenames.
- When filters discard most of the first results, searches, references and similar-code lookups try a wider set of candidates. A cached search no longer confuses different lists of excluded paths.
- A global file search lists a file reached through two roots only once. The CLI shows the combined rank rather than an unrelated local score. MCP results report truncation.

## [3.0.0] - 2026-12-23

Existing indexes keep working, and nothing is embedded again. Keyword search benefits from the new tokens and weights in files as they change, or in all of them after `codesearch index --force`.

### Breaking changes

- Needs vector-core 2.0.0 and Qdrant 1.16 or later.
- JSON output of every search and list has one form, `{"results", "truncated", "notes"}` with further fields, in the CLI and in the MCP tools. `notes` replaces `index_note`, `index_notes`, `language_hint`, `note` and `warning`. A search over several codebases names the `source` and the `root` of each result instead of nesting them in `sections`, and `collections ls` and `index --dry-run --show-files` list in `results` too.
- With `--json`, errors are on stdout as `{"error": {"code", "message"}}`. Otherwise they start with `Error:` on stderr.
- MCP tools mark a failure as an error and describe it with the same object, instead of returning text that starts with `Error:`. They no longer send results a second time as structured content.
- MCP tools reject arguments they do not have. A misspelled `dry_run` used to be ignored, and the tool did what it should only have shown.
- The path `.`, which is the default of the MCP tools, stands for the root of the enclosing Git repository, as leaving out `-p` already did in the CLI.
- `manage_collections(action="delete")` previews unless `dry_run=False`, like the other actions. It used to delete whatever `dry_run` said.
- `--prefix` and `path_prefix` are real path prefixes: `src` no longer finds `lib/mysrc/`. `path:src` in a query still does.
- A lone word that is almost a command name, such as `statsu`, is an error, as a search for it could index the current directory. `codesearch -- statsu` searches for it.
- `CODESEARCH_DELETION_CONCURRENCY` is gone. It had no effect.

### Added

- `--since` and `since` combine with the language, mode, prefix and exclusion filters, and accept `HEAD^`, `main~1`, `@{u}` and ISO dates.
- Searching part of an indexed codebase, such as `-p repo/src`, uses its index instead of building another one. Nested repositories stay separate.
- A query of one word puts what is defined under that name first.
- Results say so when they are keyword matches only because the embedding service is unavailable.
- `CODESEARCH_BM25_B` sets how much keyword search discounts long chunks. The default of 0.4 suits code better than vector-core's 0.75, which hides constants that are defined in long blocks.
- `codesearch help`, `codesearch ls`, a positional path for `collections rm`, and `mcp-codesearch --version`.
- MCP tools have annotations that tell which of them only read.

### Changed

- Path preferences, such as for source code over tests, only decide between hits of similar relevance. They used to outweigh the relevance of every hybrid search result.
- Searches no longer scan the collection for the exact text of every query, which could take a tenth of a second. The scan is left for queries whose words the index does not know.
- Listing the files of a codebase is about three to six times faster, and commands load only the backends they need, which speeds up the start of `index --dry-run` just as much.
- A search waits seconds instead of minutes for an embedding service that is down. Only indexing commands outlast a restart of it.
- Unavailable services are reported in the same way by every command.

### Fixed

- `--since` misses neither files whose names are not ASCII nor untracked files, and with a time, uncommitted changes count too.
- JSON output of the MCP tools is valid also when there are notes or several codebases.
- Markdown output leaves code as it is. Every line got a `> ` inside the code block, and code with a fence of its own ended the block early.
- `codesearch foo -qn 5` no longer searches for `foo 5`.
- A closed pipe, as with `| head`, ends the CLI quietly.
- `mcp-codesearch --version` no longer starts the server, and its help no longer calls the embedding dimension required.
- `index_codebase` no longer advises MCP clients to run a shell command.
- Keyword matches found during an outage are not served from the cache after it.
- An index whose vocabulary was deleted along with the cache directory asks to be rebuilt. It used to fail with a list of numbers, or to count wrong words. `--force` rebuilds it also if its first build was interrupted, and it no longer blocks other codebases.
- Files that cannot be read for the moment stay in the index. A failure to read a directory used to delete everything below it.
- A single ranking of several codebases no longer drops all but one of the segments that are on the same line.
- Text that the embedding service rejects, for example because it is too long, is reported as invalid input, with exit status 2.
- A file whose name is not valid UTF-8 is skipped with a warning. It used to stop the whole codebase from being indexed.
- Escape sequences in indexed files cannot control the terminal.
- Searching a small codebase no longer logs a warning about a result without a path.

## [2.0.0] - 2026-12-22

### Breaking changes

- CLI: `changed` becomes `search --since REV`, `preview` becomes `index --dry-run`, and `vocab` becomes `index --repair-vocab`. Use `--apply` to repair vocabulary and `-p` to set the path for `index` and `status`.
- MCP: `code_search` replaces `search_multiple` and `search_changed` with `paths` and `since`. `index_codebase` replaces `force_reindex`, `preview_index`, and `repair_vocabulary` with `force`, `dry_run`, and `repair_vocab`. `manage_collections` replaces `list_collections`, `delete_collection`, `cleanup_orphans`, and `retire_embedding_generation` with the `list`, `delete`, `cleanup`, and `retire` actions.
- MCP orphan cleanup now previews by default. Set `dry_run=False` to delete, as with generation retirement.

### Changed

- `collections ls` and `collections rm` are the primary CLI actions; `list` and `delete` still work as aliases.
- Shorten the bundled skill and point to command help for details.

## [1.12.2] - 2026-12-22

### Changed

- Pin `vector-core` to `v1.14.0` (multimodal profile compatibility and transport error handling).

## [1.12.1] - 2026-12-22

### Fixed

- Pin `tree-sitter-language-pack>=0.13.0,<1` so unpinned installs (`uv tool install`, `uvx`, `pip install`) do not pull `1.x`/`2.x`, which removed `get_parser()` and broke indexing.

## [1.12.0] - 2026-12-22

### Added

- `codesearch` command line tool covering every MCP tool: `search` (the default command, with several `-p` paths for multi-codebase search and `--global` for one fused ranking), `changed`, `similar` (inline, `-F FILE`, or stdin), `refs`, `status`, `index [--force]`, `preview`, `collections list|delete|cleanup|retire` (`cleanup` and `retire` are dry runs unless `--apply` is given), and `vocab`. Text output is terminal-friendly with optional color; `--json` prints one JSON object on stdout with index notes, hints, and warnings on stderr; exit status distinguishes runtime failures (`1`) from invalid usage (`2`). Without `-p`, commands use the enclosing git repository root.
- `codesearch mcp` runs the MCP server, equivalent to `mcp-codesearch`.
- An agent skill at `skills/codesearch/SKILL.md`, shipped in the wheel and printed by `codesearch skill`.

### Changed

- The MCP tools are thin wrappers over a new `mcp_codesearch.ops` layer, which returns typed results and does not import the MCP SDK. Tool names, parameters, descriptions, and output text are unchanged.
- `mcp-codesearch --help` lists `repair_vocabulary` and mentions the command line tool. Both entry points report a missing `mcp` package with a clear message and exit status `2`.

## [1.11.0] - 2026-12-07

### Added

- Embedding profiles: the `mcp-codesearch` entry under `[servers]` in vector-core's `embedding.toml` selects this server's profile.
- `retire_embedding_generation` removes the collections, sparse vocabulary, and journal entries of an embedding generation that is no longer used. It is a dry run by default, refuses the active generation, and leaves the generation unchanged if any collection or lock is still in use.
- `index_status` shows the embedding model, dimension, namespace, profile, and fingerprints.

### Changed

- Pin vector-core to v1.13.0.

### Fixed

- Creating or force-rebuilding an index checks the embedding backend first. A misconfigured model or dimension no longer leaves an empty collection behind or deletes an existing index.

## [1.10.9] - 2026-11-02

### Changed

- Pin vector-core to v1.12.1. Its fix concerns glossary searches, which code search does not use; no behavior changes here.

## [1.10.8] - 2026-11-02

### Changed

- Pin vector-core to v1.12.0. Its change lets an already-bound client confirm its embedding-collection binding without the collection lock, which code search does not use; no indexing or search behavior changes here.

## [1.10.7] - 2026-11-01

### Changed

- Pin vector-core to v1.11.0. With `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` set, query embeddings now go ahead of document embeddings at the cross-process limit, so a code search no longer waits behind the queued batches of a bulk re-index in another process sharing the embedding backend; it waits only for requests already in flight. Code search's own indexing embeds documents and yields to waiting searches in other servers. Restart every server process that shares the backend so all of them observe the new priority.

## [1.10.6] - 2026-11-01

### Changed

- Pin vector-core to v1.10.2, which makes fuzzy matching of query terms that are not in the vocabulary about a hundred times faster and stops it from resolving a term to one that no indexed chunk contains any more. Code search builds the sparse query while it holds the lock that index commits wait for, so each misspelled or unfamiliar identifier in a search used to hold up indexing for about half a second; it now takes a few milliseconds. Search results are otherwise unchanged. vector-core now depends on `rapidfuzz`.

## [1.10.5] - 2026-11-01

### Changed

- Pin vector-core to v1.10.1, which fixes `database is locked` errors when several processes open the same new SQLite store at once. The code search vocabulary and embedding cache databases are among the stores affected.

## [1.10.4] - 2026-11-01

### Fixed

- The `cleanup_orphans` integration tests no longer act on every collection in the Qdrant they run against. They called `cleanup_orphans()` unscoped, so a full-stack run deleted the server's own orphaned collections along with the test's. A `cleanup_scope` fixture now limits what cleanup can list to the collections each test creates, and the tests assert which collections are kept and which are deleted instead of only that a string came back. (#90)
- Integration tests that need Qdrant or the full stack are gated on it, so the suite skips them instead of failing when the services are not running. The not-found case for deleting by collection ID uses a current-format ID.

## [1.10.3] - 2026-10-31

### Changed

- Pin vector-core to v1.10.0. Its changes (an `on_commit` hook for fragment-group writes, full-text payload index declarations, and the facts vocabulary fix) are additive for code search and change no indexing or search behavior here.

## [1.10.2] - 2026-10-04

### Changed

- Pin vector-core to v1.8.1 for embedding gateway retry fixes.

### Fixed

- Isolate test caches and shared stores before application imports, and require explicit endpoints for tests that access running services.

## [1.10.1] - 2026-10-02

### Changed

- Pin vector-core to v1.8.0 for opt-in tokenizer-derived integer embedding inputs via `VECTOR_EMBEDDING_INPUT_ENCODING=token_ids`, exact serialized request batching, and encoding/tokenizer-scoped identities and caches. Text remains the default input encoding.

## [1.10.0] - 2026-10-02

### Fixed

- Index all discovered source text, including statements outside AST definitions and attributes in large classes. Oversized definitions and single lines are split into independently searchable, lossless source spans using the complete formatted embedding budget. Source offsets, language and symbol metadata remain available on each segment.
- Store and sparsely index complete segment content instead of dropping payload tails. Preparation failures now fail indexing explicitly rather than silently skipping files.
- Preserve original newline sequences for byte-accurate source offsets, and retain those offsets during exact-match retrieval so same-line segments remain distinct.
- File searches include matching source chunks and roll them up to file results, so source-only matches do not depend on auxiliary summaries.
- File retrieval expands its candidate budget until enough distinct files are found or retrieval is exhausted, preventing repeated segments from starving later files. Invalid UTF-8 source is explicitly reported and skipped rather than indexed with fabricated replacement characters.

### Changed

- Update the shared vector-core dependency to v1.7.0 for complete-or-error embedding validation, lossless source-span splitting and explicit backend input rejection.
- Full-source indexes use a separate retained generation and are rebuilt from source. Existing collections remain intact; their truncated payloads are not used as migration sources.

## [1.9.1] - 2026-10-01

### Changed

- Update the shared vector-core dependency to v1.6.1 for embedding migration storage and batch-sizing fixes. Code search continues rebuilding identity-scoped indexes from source files through its existing crash-resumable indexing pipeline.

## [1.9.0] - 2026-10-01

### Fixed

- Embedding configuration changes automatically select a separate physical index and sparse vocabulary. The next search rebuilds from source files using the existing crash-resumable indexing pipeline, while previous collections and vocabularies remain intact. Returning to a previous configuration reconciles source edits and deletions before searching. Legacy indexes with unknown model provenance are preserved rather than stamped with the current model. Addresses #82.
- Collection routing and search-result caches use a frozen embedding identity covering the model, deployment, endpoint, resolved dimension, and preprocessing configuration. Queries use the query embedding role; indexed content uses the document role.
- Vocabulary repair, deletion, and orphan cleanup operate only on the selected embedding generation. Collection inventory also lists retained generations without enrolling them in maintenance.
- Integration fixtures honor the configured Qdrant endpoint instead of silently connecting to a hardcoded server.

## [1.8.0] - 2026-09-04

### Added

- **Dense embeddings can be reused exactly across processes, force rebuilds, clones, and worktrees.** When `VECTOR_EMBEDDING_CACHE_NAMESPACE` identifies the deployed model revision, indexing uses vector-core's persistent content-addressed cache. Keys cover the effective post-truncation text, model, output dimension, cache schema, preprocessing version, and deployment namespace; duplicate inputs are embedded once and scattered back in order. `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` optionally caps active embedding HTTP attempts across local MCP processes sharing the backend.
- **Indexing now has a durable cross-store write-ahead journal.** Full and incremental indexes commit one file batch at a time, preserve completed batches after interruption, and resume missing work instead of deleting a partial collection and starting over. A shared/exclusive consistency lock keeps searches on one settled Qdrant/vocabulary generation, while dense query inference remains outside the lock.
- **New `repair_vocabulary` maintenance tool.** Read-only mode audits Qdrant document counts, vocabulary registrations, and interrupted operations. Repair mode reconstructs mismatched contributions directly from persisted sparse-vector indices, removes registrations whose collection is gone, and rebuilds aggregate document frequencies without changing append-only token IDs. `full=True` also repairs same-count frequency drift.

### Fixed

- **Interrupted indexing and deletion can no longer permanently skew sparse ranking.** Every vocabulary/Qdrant mutation is preceded by a durable intent. Recovery either completes a recorded deletion or derives the exact contribution from the points that actually exist; ambiguous file batches are cleared and rediscovered. Contribution-only legacy registrations are included in cleanup, and existing count mismatches self-heal on collection reuse.
- **A partial full build cannot mix embedding deployments.** Collections record the explicit cache/deployment namespace along with model and dimension. Compatible partial builds resume, while `force_reindex` restarts an incompatible build instead of looping on the same mismatch.
- **Search-result caches are coherent across MCP processes.** Successful mutations advance a shared generation, and each process refreshes stale vocabulary snapshots before searching. Cache lookup and publication happen under the same shared snapshot.
- **Equivalent local Qdrant URLs no longer split the consistency domain.** Common loopback aliases, URL casing, and trailing slashes normalize to one journal/lock identity; deployments using other equivalent host aliases can set `CODESEARCH_CONSISTENCY_NAMESPACE` explicitly.

### Changed

- Qdrant path deletes and point upserts request strong ordering and server-confirmed completion. Local cancellation waits for accepted writes to quiesce before recovery begins; file completion markers are written only after their chunks.
- A short admission lock gives pending writers priority over new readers. Global consistency waits exceed the longest configured Qdrant write budget, and searches release the global lock immediately after generation-aware sparse-vector preparation while retaining collection stability through retrieval.

## [1.7.2] - 2026-09-01

### Fixed

- **Pinned vector-core to v1.4.3 so collection locks retain a stable inode for the lifetime of their lock namespace.** The lock context managers previously unlinked the pathname after release, so a waiter that had already opened the old inode could later acquire it while a new index or delete caller acquired a replacement inode. Both callers could then enter the same collection's protected section concurrently. Normal release and cleanup now leave the empty lock file in place; `flock` is still released when its descriptor closes, including after process death.

## [1.7.1] - 2026-09-01

### Fixed

- Long-running tool calls now report MCP progress every 15 seconds. Clients that reset their request timeout on progress no longer abandon a healthy first index or large incremental update at a fixed deadline, then collide with the still-running index on retry. Filesystem discovery, change detection, chunk preparation, and synchronous vocabulary writes run off the server event loop so heartbeats remain schedulable throughout real indexing. Cached tree-sitter parsers are serialized per language when multiple indexes prepare files concurrently. Cancellation, including repeated shutdown cancellation, still waits for a vocabulary worker before releasing the collection lock, preventing a background write from racing rollback. The heartbeat is a no-op when the client did not request progress and does not add notifications to fast calls.

## [1.7.0] - 2026-08-21

### Added

- **The server now supports the stateless MCP `2026-07-28` protocol.** Modern requests carry their protocol version and client capabilities independently, receive server identity in each result, and use `server/discover` instead of a connection-scoped initialization handshake. The MCP Python SDK v2 supplies the wire validation, required `resultType` and cache metadata, cancellation behavior, and stdio framing.
- Protocol tests exercise modern and legacy negotiation, deterministic `tools/list` ordering, and side-effect-free tool dispatch against the real registered surface without accessing indexed data. They also verify the conservative `ttlMs: 0`, `cacheScope: "private"` defaults used for the static tool list.

### Changed

- Replaced the removed `FastMCP` API with `MCPServer` and now publish the package version through its public constructor instead of mutating the private low-level server.
- Upgraded to `mcp~=2.0.0` and pinned vector-core v1.4.2 for its SDK v2-compatible registration checks. SDK v2 serves `2025-11-25` and earlier handshake-based clients from the same stdio process, so existing clients remain supported while modern clients use the stateless path.

## [1.6.28] - 2026-07-25

### Fixed

- **A failed incremental index no longer takes the existing index down with it.** Indexing removed every changed file's points first and embedded afterwards, so a failure at the embedding step — the slowest part of the run, and the one that depends on a remote service — left those files with no points at all until some later run happened to succeed. Measured against a real collection, a single injected embedding failure took it from 8 points to 1. Retrying did not help: each attempt removed another set of points that nothing added back, so a repository that kept failing kept losing more of its index.

  A batch's outgoing points are now removed only once its replacements have been built and are ready to be written. Everything that can realistically fail happens before anything is destroyed, so the previous index stays queryable throughout. The same injected failure now leaves the collection exactly as it was.

- **A batch upsert that fails no longer leaves its sibling writes running.** `asyncio.gather` re-raises the first failure without stopping the others, and only the timeout path cancelled them. Since the caller treats a raised upsert as "this batch did not land" and clears the batch's points, a task outliving that cleanup could write some of them back — leaving points the vocabulary no longer accounts for, and a file that looks indexed to the next run. Any failure now cancels the rest of the batch before propagating.

### Changed

- **Recovery is scoped to the batch that failed, and depends on how far it got.** The vocabulary delta is committed per batch and must precede that batch's points, because the sparse vectors are computed from it. If the batch fails before its outgoing points were removed, the delta is reversed in full and nothing is deleted — the previous points are all still in place, and the tokens counted from them are still accurate. If it fails after, the affected paths are cleared and only the added tokens are taken back, matching points that really are gone; the next run then re-detects those files as added. A delete that raises is treated as having happened, since Qdrant may have applied it before the response was lost.

  Batches that already completed are not unwound, and batches after the failure are never started, so a failure costs at most one batch rather than every changed file in the run.


## [1.6.27] - 2026-07-25

### Fixed

- **The test suite no longer depends on the developer's ambient environment to pass.** Settings read the embedding dimension from the environment once, at import, and left it at zero when unset, so every test that stored a vector failed with `embedding_dim not yet initialized` — 61 failing or erroring tests on a clean checkout. Tests that build their own vectors only need the dimension to be some consistent number, so the suite defaults one. An explicitly exported dimension still wins, because a developer running against a real embedding service needs the dimension that service actually returns.
- **Tests that require a live embedding service are skipped when one is not reachable, rather than failing.** They exercise indexing and search for real, so without the service they failed at the first embedding call, which says nothing about the code under test. `requires_full_stack` already existed for exactly this purpose but was defined privately inside one test module; it now lives in the integration `conftest` alongside `requires_qdrant` and is applied wherever it belongs. A clean checkout with no services reports 677 passed and 61 skipped; with Qdrant and an embedding service reachable, all 738 run and pass.

### Changed

- **Development dependencies moved from an extra to a PEP 735 dependency group.** `uv sync` installs a dependency group by default but skips an extra unless it is named, so the project environment was left without pytest and `uv run pytest` silently fell through to whatever pytest was on `PATH`. That interpreter brought its own installed `vector-core`, meaning the suite could report on a different copy of the library than the one this project pins. Deployments that want a lean environment can pass `uv sync --no-default-groups`.


## [1.6.26] - 2026-07-25

### Changed

- **Pinned vector-core to v1.4.0.** Every Qdrant request now carries the configured `qdrant_operation_timeout` rather than qdrant-client's five second default, which nothing had been overriding. This server felt that cap during incremental indexing: `delete_by_paths_batch` removes points for changed and deleted files in batches of 100 payload values, and the filter is evaluated without a keyword index on `path`, so the call runs longer the more the working set grows — measured at 7.55s against a collection of roughly 27k points. Past five seconds it failed with `ResponseHandlingException(ReadTimeout(''))`, so indexing a codebase with enough changed files could not complete.

  The failure was not clean. Deletion proceeds batch by batch and the batches that precede the timeout have already been committed, while the incremental path has no rollback, so each failed attempt removed points that nothing then re-added. A repository that tripped this lost a little more of its index on every retry until a run succeeded.

## [1.6.25] - 2026-07-25

### Fixed

- **A tool failure whose exception wraps another now names the wrapped cause instead of only the outer type.** `tool_error_handler` substitutes a message whenever an exception's own `__str__` is empty, but it named just that exception's type, which is not always enough to identify what went wrong. `qdrant_client` reports a transport failure as `ResponseHandlingException(ReadTimeout(''))`, where the wrapper and the exception it carries are both empty-messaged, so the client saw `ResponseHandlingException raised with no message` — a message that cannot distinguish a timeout from a refused connection or a malformed response, and that leaves reading the server's stderr as the only way to find out which. The chain is now walked and named, so the same failure reports `ResponseHandlingException <- ReadTimeout raised with no message`.

  The chain is followed through an explicit `raise ... from`, then through a wrapper holding its cause as its sole argument, and only then through the implicit handling context, which is the order of how deliberately each states a cause. A context suppressed by `raise ... from None` is not reported, since that syntax exists to say the context is not the cause. Traversal stops after four links and on any cycle, so an unusual chain cannot produce an unbounded message or fail to terminate.

  Describing a failure cannot itself fail: an exception whose own `__str__` raises is reported by type alone rather than allowing that second exception to escape and be reported in place of the fault actually being handled.

## [1.6.24] - 2026-07-24

### Changed

- **Pinned vector-core to v1.3.1.** `update_codebase_incremental` can now establish a codebase document count instead of silently discarding it, so a corpus maintained purely by deltas no longer reports zero documents while contributing document frequencies. It also caps a removal at what the codebase actually contributed, keeping the shared aggregate equal to the sum of the per-codebase contributions, and floors counts and frequencies at zero: a negative value made the query weighting `log((total + 1) / (df + 1)) + 1` divide by zero or take the logarithm of a negative number, raising out of `vectorize_query` for every codebase sharing the database.

## [1.6.23] - 2026-07-24

### Fixed

- **Definitions that share a source line are no longer dropped from the index.** A chunk's point ID was derived from its type, path and start line alone. The chunker emits a chunk for a container and another for each definition inside it, so a one-line declaration such as `struct W { void render() {} };`, `class A { foo() {} bar() {} }`, or two arrow functions on one line produced several chunks with identical IDs. Qdrant is keyed on point ID, so only the last one written survived and the rest were silently discarded. Chunk IDs now also carry the chunk's position within its file, which is unique by construction. The loss was invisible in the tool output because chunks are counted before the upsert, so the indexer reported storing every chunk while storing fewer. This is not limited to minified assets: idiomatic single-line C++ structs and compact Java and JavaScript classes all hit it. Python is largely immune because its syntax forces definitions onto separate lines.

  Existing collections need no migration to stay consistent: every indexing path replaces a file's points by deleting them for that path and then upserting, so a file picks up the new IDs the next time it changes, no old-scheme point outlives its file, and file-level point IDs are unchanged. Chunks already lost to a collision come back when their file is re-indexed.

  The shared sparse vocabulary is a different matter. A previously collided file registered a vocabulary document for every chunk the chunker emitted, including the ones Qdrant then discarded, but the removal side can only recover the chunks that survived. Re-indexing such a file therefore adds more documents than it retires, inflating this codebase's document count and the document frequency of the lost chunks' terms, which skews ranking for every codebase sharing the vocabulary database. Running `force_reindex` once on any codebase that contains same-line definitions rebuilds its contribution from scratch and clears that drift; incremental re-indexing alone does not.

### Changed

- `QdrantStorage.upsert_chunk` takes a required `ordinal` argument, the chunk's position within its file, for the same reason. It and `upsert_batch` are write primitives that do not delete anything first; replacing a file's points is the caller's job, as every indexing path in this package already does.

## [1.6.22] - 2026-07-10

### Changed

- **Pinned vector-core to v1.3.0.** Brings in the restored MCP tool registration verification, which had been silently skipped against current FastMCP releases and now genuinely checks that every expected tool registered at startup, and the `find_connections()` fix for duplicate paths on a self-referential fact.

## [1.6.21] - 2026-07-10

### Fixed

- **Incremental indexing now removes exactly the vocabulary contribution that it added for every newly stored chunk.** Chunk registration previously tokenized the full dense-embedding text, including its `Uses:` import prefix, while removal tokenized only the truncated, import-free Qdrant payload. Repeatedly modifying or deleting files with imports therefore leaked document-frequency counts and depressed those tokens' IDF weights across every codebase sharing the vocabulary database. Chunk payloads now retain their small imports list, and vocabulary registration, sparse vectorization, and removal all use the same import-prefixed, payload-bounded text. Dense embeddings continue to use the full chunk. Existing payloads without the imports field remain readable and fall back to their stored content with a warning, so no migration or destructive reindex is required. Their first removal may still omit import or previously truncated tail tokens because those values were never stored. Previously inflated counters are not repaired automatically. After upgrading, run `force_reindex` once for every indexed codebase that may have been updated incrementally to rebuild its contribution to the shared vocabulary; there is no global repair command.
- **Vocabulary removal now reads every stored point for very large files.** `get_stored_content_for_path` previously stopped after the first 1,000 points because it discarded Qdrant's continuation offset. It now follows offsets until the path is exhausted, so files with more than 1,000 points do not lose removal documents.

## [1.6.20] - 2026-07-04

### Fixed

- **Scope-filtered searches no longer drop results.** `search_codebase` widened its retrieval candidate pool to `limit * 10` when a name, path, or file filter was present, and otherwise fetched only `limit * 2`. A `scope:` filter (`scope:test`, `scope:impl`, `scope:function`, `scope:class`, and the struct/enum/interface/type/module aliases) is applied as a post-retrieval filter, so a scope-only query such as `code_search("database connection scope:function")` fetched only `limit * 2` candidates and the scope filter could then leave far fewer than `limit` results, or none, when the candidate pool was dominated by other chunk types. `parsed.scope` is now part of the pool-widening condition, so a scope-filtered query fetches the wider pool like every other post-retrieval filter.

## [1.6.19] - 2026-06-25

### Fixed

- **Exact-phrase search now matches queries whose first or last character is non-word.** The exact-match scan anchored the query with `\b` word boundaries, but a `\b` only holds when the character on the query side is a word character, so a query like `@property`, `@Override`, `#include`, `foo()`, or `C++` never matched at the line-start, whitespace, or bracket positions where those tokens actually appear, and the tool returned "No results found" even when the token was indexed. These are common exact-phrase targets (Python decorators, Java and Spring annotations, C preprocessor directives, call syntax). The boundary is now applied per edge: an edge that is itself a word character keeps the `\b` constraint (so `property` still does not match `properties`), while a non-word edge is treated as its own delimiter and matches whether it abuts whitespace, a line start, or an identifier. This both fixes the line-start cases above and avoids regressing punctuation attached to an identifier (`.then` in `promise.then`, `std::` in `std::vector`), which a symmetric lookaround would have broken. The empty or whitespace-only guard is unchanged.

## [1.6.18] - 2026-06-25

### Fixed

- **A method that returns a named class type is now indexed under the method name, not the return type.** `_get_node_name` returned the first child whose type carried a name, but a Java method orders its return type before its name, and a named return type is itself a name-typed node, so for example `String getName()` was indexed as `String` and `MyType build()` as `MyType`. This corrupted the exact-match name tier: a lookup of the real method name missed it while a search for the return type spuriously matched every such method. The grammar's `name` field is now preferred when present (with the existing Ruby `scope_resolution` handling), so the real name is used; grammars without a `name` field keep the previous child scan. Verified across java, python, go, rust, ruby (plain and namespaced), c, c++, typescript, php, swift, kotlin, and scala with no regression.

## [1.6.17] - 2026-06-20

### Fixed

- **A quote-only query (`"`, `""`, or `" "`) no longer floods results with unrelated matches.** Such a query was detected as a quoted exact phrase, but stripping the quotes left an empty search string that was routed to the exact-match scan. With an empty string, the word-boundary regex compiles to a zero-width `\b\b` pattern that matches every field containing any word, so the tool returned up to `limit` arbitrary results presented as exact-phrase matches. The exact-match search now returns nothing for an empty or whitespace-only query (an empty phrase matches nothing), and the query validation rejects a quote-only query up front with the standard "query cannot be empty" message.

## [1.6.16] - 2026-06-20

### Fixed

- **Ruby classes and modules no longer lose their indexed content to a phantom keyword chunk.** The chunk walker treated any node whose type matched a configured definition type as a definition, but in the Ruby grammar the bare `class` and `module` keyword tokens have those exact node types. Each Ruby `class`/`module` therefore produced a second, anonymous one-line chunk containing just the keyword, which shared a point id with the real class chunk (both start on the same line) and overwrote it in the index, so searching the class returned only the five-byte keyword. The walker now treats only *named* nodes as definitions, which fixes Ruby and hardens every language against keyword-token collisions.
- **Definition names are now extracted for Go methods, Swift and Kotlin functions, Ruby classes and modules, and C/C++ functions.** Name extraction only recognized a few child node types, so these definitions were indexed with no name and `find_references` could not recognize or exclude them. The name nodes those grammars use (`field_identifier`, `simple_identifier`, `constant`, and the identifier nested in a C/C++ `function_declarator`) are now handled.

## [1.6.15] - 2026-06-20

### Changed

- Bump vector-core to v1.2.11 (atomic `index_fact` re-indexing in the shared facts indexer).

## [1.6.14] - 2026-06-20

### Fixed

- **An incremental index whose old-content fetch fails for a changed file no longer over-counts the shared vocabulary.** Before deleting a changed file's points, incremental indexing fetches its old content (in parallel) to know which tokens to remove from the shared global vocabulary. A failed fetch was logged and substituted with an empty token set, but the file's points were still deleted, so its old tokens were never removed: the file then went away (or its hash matched the new content) and was never re-detected, leaving its contribution in the vocabulary permanently and inflating IDF for every codebase that shares it. The run now aborts before deleting anything when any old-content fetch fails. Nothing has been deleted or committed at that point, so the next run re-detects the same changes and retries cleanly, rather than completing with a silent inconsistency.

## [1.6.13] - 2026-06-20

### Changed

- Bump vector-core to v1.2.10 (fixes a `find_connections` duplicate-entity bug in the shared facts graph).

## [1.6.12] - 2026-06-20

### Fixed

- **An incremental index that fails partway no longer double-counts the affected files in the shared vocabulary.** Incremental indexing deletes the changed files' old points, commits the additive token delta to the shared global vocabulary, and only then embeds and upserts the new points. If that upsert failed (for example a transient embedding-backend or Qdrant outage), the vocabulary delta was already durably committed and was never undone, while the changed files' points were already deleted. On the next run those files were re-detected as added and their tokens were counted a second time, inflating document frequencies and skewing IDF-based ranking for every codebase that shares the vocabulary database. The incremental path now rolls back its vocabulary delta (applying the inverse) when a batch fails, mirroring the rollback the full/force-reindex path already had, so a failed run leaves the shared vocabulary unchanged and the next run re-indexes the files cleanly.

## [1.6.11] - 2026-06-20

### Changed

- Bumped `vector-core` to `v1.2.9`. This improves fuzzy query-token matching: vector-core no longer caps fuzzy match candidates before scoring, so a typo or rare token in a search query reliably finds its closest vocabulary term instead of occasionally missing it on a large vocabulary (`vectorize_query` has fuzzy matching on by default, which the search path uses). v1.2.9 also guards against an unscoped fact-source status reset and corrects a latent query field-prefix parser, neither of which mcp-codesearch exercises.

## [1.6.10] - 2026-06-20

### Fixed

- **Decorated Python definitions are now chunked by their real kind, and decorated classes are split into per-method chunks.** A decorated `def` or `class` is wrapped in a `decorated_definition` node. The chunker unwrapped it only to read the name; the chunk-type and container decisions still looked at the wrapper, whose type contains none of the kind keywords, so every decorated function or method was stored as a generic `block` instead of `function`, and every decorated class as `block` instead of `class`. Because the wrapper was not recognized as a container, a decorated class also skipped its `class_overview` chunk and never recursed into its body, so none of its methods were emitted as their own chunks. This silently degraded search: `scope:function` and `scope:class` dropped decorated definitions (decorators like `@property`, `@staticmethod`, `@dataclass`, `@app.route`, and `@pytest.fixture` are pervasive), and a decorated class's methods were absent from the chunk index entirely. The chunker now drives the type, container, overview, and child-traversal decisions off the inner definition node while keeping the chunk content and line range on the outer node so the decorators stay part of the chunk. Existing collections pick up the corrected chunking as their files change or on the next force re-index.

## [1.6.9] - 2026-06-20

### Fixed

- **`cleanup_orphans` no longer deletes a still-valid collection when its codebase path cannot be confirmed.** A collection was treated as an orphan, and deleted, whenever its path could not be determined or did not exist on disk. That swept up cases where the path was merely unreadable at the time: a transient backend error while reading the collection's metadata or inferring its path made the path look unknown, and a codebase on an unmounted removable or network volume made the path look absent, so a temporarily unavailable codebase was mistaken for a deleted one and its index destroyed. A backend error while reading one collection also aborted the entire cleanup. `cleanup_orphans` now deletes a collection only on positive confirmation that the codebase is gone (a path was determined and is confirmed absent on disk). Any uncertainty, an undeterminable path, a backend error, or an inaccessible location (raising `OSError`), keeps the collection and reports it as skipped, and a per-collection error no longer aborts the run. The classification was extracted into a helper for clarity. Note: a codebase on a removable or network volume still looks deleted if the volume is unmounted but readable as an empty mount point, so run `cleanup_orphans` while those volumes are mounted.

## [1.6.8] - 2026-06-20

### Fixed

- **A force re-index that fails partway through no longer corrupts the shared global vocabulary or leaves a partial collection that double-counts on the next access.** A forced full re-index drops the existing collection and rebuilds it, registering the codebase's full token contribution with the shared global vocabulary in Phase 1, before any points are embedded and upserted in Phase 2. If Phase 2 raised (a transient embedding-service or Qdrant error), the old index was already gone, the new collection held few or no points, and the full vocabulary contribution stayed registered, skewing IDF and therefore sparse ranking for every other indexed codebase. Worse, the surviving partial collection steered the next access onto the incremental path, whose additive vocabulary update counted the same tokens a second time. The force path now rolls back on any failure: it removes the codebase's vocabulary contribution and drops the partial collection, leaving a clean "not indexed" state so the next access performs a fresh full index. The rollback is best-effort and the original indexing error still propagates.

## [1.6.7] - 2026-06-20

### Fixed

- **`scope:test` and `scope:impl` now classify results by tokenized path and name matching instead of a bare `"test"` substring.** The filter kept a result for `scope:test` (and dropped it for `scope:impl`) whenever the literal `test` appeared anywhere in its path or symbol name, so files and symbols like `contest`, `latest`, `attestation`, `protest`, and `fastest` were misclassified as tests. A result now counts as a test only when its path, filename, or symbol name carries a `test` or `spec` word on a token boundary (camelCase humps, snake_case, dots, dashes). This recognizes the common conventions across ecosystems, including `tests/` and `__tests__/` directories, `test_foo.py`, `foo_test.go`, `UserServiceTest.java`, `FooSpec.kt`, `tests.py`, `foo.test.ts`, and `bar.spec.js`, while no longer treating substrings such as `contest` or `latest` as tests.
- **`scope:class` now also matches `enum`, type-alias, and `module` chunks.** The indexer emits `enum`, `type`, and `module` chunk types, but the `scope:class` filter only kept `class`, `class_overview`, `struct`, `interface`, and `impl`, so those definitions were silently excluded. They are now included.
- **`scope:struct`, `scope:enum`, `scope:interface`, `scope:type`, and `scope:module` are now recognized and normalized to `scope:class`.** Previously only `scope:function|class|method|test|impl` were parsed; any other scope token was left untouched in the query, applied no filter (a silent no-op), and leaked the literal `scope:...` text into the embedding query. `scope:method` continues to normalize to `scope:function`.

## [1.6.6] - 2026-06-19

### Fixed

- **`search_changed(since="<branch>")` now reports only what changed since the branch diverged, not files the target branch advanced on afterwards.** `_changed_files_since` ran `git diff --name-only <since>`, a two-dot diff against the *tip* of `<since>`. For a branch revision like `main` that has advanced since you branched off it, that set wrongly included files changed on `main` after the divergence and never touched on your branch, so `search_changed` could return matches in files you never modified, contradicting the documented "since diverging from main" intent. It now diffs the working tree against the merge-base of `<since>` and `HEAD`, so the result is exactly what changed on your side of the divergence, including uncommitted work. Ancestor revisions such as `HEAD~10` are unaffected (the merge-base is the revision itself), and relative-time queries (`3.days.ago`) still use `git log --since`.
- Aligned the vendored `SparseVectorizer` IDF test with vector-core 1.2.8, which recomputes IDF for the whole vocabulary on `extend_vocab` (the test still asserted the older new-tokens-only behavior).

## [1.6.5] - 2026-06-19

### Changed

- Bumped `vector-core` to `v1.2.8`. Pure dependency hygiene: v1.2.8 fixes `SparseVectorizer.extend_vocab` IDF recomputation and the `limit=0` semantics of two library list methods, plus two docstring corrections. mcp-codesearch builds sparse vectors through `GlobalVocabulary` (not the standalone `SparseVectorizer`) and never passes `limit=0` to those stores, so no behavior of this server changes. This keeps the pin current with the shared library.

## [1.6.4] - 2026-06-19

### Fixed

- **`find_references` no longer reports "No references found" for a symbol that is referenced but defined in many places.** The exact-match scan stops scrolling once it has collected 10 high-quality (name/summary) matches. That optimization is only safe when ranking, but `find_references` calls the scan with `rank=False` and then discards the name-equal definitions to surface usages. On a collection larger than one scroll page (1000 points), if the first page held 10 or more same-named definitions, the scan stopped before fetching later pages, so the actual usages (which scroll into those later pages) were never read and the tool returned nothing despite real references existing. The same early stop also affected the path-/scope-filtered exact search (`code_search "sym path:src"`), which likewise post-filters the scroll-order pool. Early termination is now gated on `rank`, so a `rank=False` scan reads the full scroll-order pool up to its cap; `scan_cap` and the scroll-iteration limit still bound the work, and ranked searches are unchanged.

## [1.6.3] - 2026-06-14

### Changed

- Bumped the shared `vector-core` library to v1.2.7 (FactStore: case-insensitive `query()`/`list_summaries()` type filters + rejection of inverted `valid_from`/`valid_to` ranges). mcp-codesearch indexes code and does not use FactStore, so no behavior of this server changes; this keeps the pin current with the shared library.

## [1.6.2] - 2026-06-13

### Changed

- Bumped the shared `vector-core` library to v1.2.6. v1.2.6 fixes `FactIndexer.index_all()`/`_train_vocabulary()` to index the complete fact corpus instead of the 50 most-recently-modified facts and to register the sparse vocabulary from all facts. mcp-codesearch does not use the fact indexer (it indexes code, not facts), so no behavior of this server changes; this keeps the pin current with the shared library.

## [1.6.1] - 2026-06-13

### Fixed

- Exact-match search now returns the highest-scored matches rather than the first ones reached in scroll order. The scan stopped as soon as it had collected `limit` matches, but scroll order is point-id order — unrelated to match quality — so a high-value name match (score 3.0) could be crowded out by lower-value content matches (1.0) that happened to scroll ahead of it. In practice `fn:Name` / `cls:Name` / `class:Name` lookups for a widely-referenced symbol returned files that merely *mention* the symbol while omitting its actual definition (the one chunk whose name equals the query). The scan now collects a candidate pool of `max(limit, 500)` matches, ranks by score, and returns the top `limit`, so the definition is no longer lost to truncation. The high-quality early-termination and per-collection scroll cap are unchanged, so cost stays bounded.

## [1.6.0] - 2026-06-12

### Added

- The `path` payload field now gets a full-text index (same parameters as the existing `content`/`name`/`summary` indexes), created on new collections and added lazily to existing ones. It powers retrieval-layer pushdown of filename constraints and is never used as a should-condition, so exact-match candidate selection on content fields is unchanged.

### Changed

- `file:` filename patterns are now pushed into the retrieval layer as a Qdrant `MatchText` filter on the indexed `path` field, instead of only post-filtering a bounded candidate pool. The pushdown extracts only tokens guaranteed (by fnmatch wildcard analysis under word-tokenizer semantics) to appear as whole path tokens in every matching file, so it can admit extra candidates but never exclude a true match; the precise fnmatch post-filter is unchanged. The constraint joins both the fast-path filter and the exhaustive scan of exact-match search, which makes the scan's early termination safe under filename constraints — previously a query like `fn:init file:db.py` could return nothing because `init` hits in other files exhausted the scan budget before `db.py` was ever reached. Because the tokens are only a superset (`db_pool.py` contains the tokens of `file:db.py`), the precise fnmatch constraint is additionally applied inside the exact-match scan itself, before any match counting, so token-level false positives within the constrained set cannot consume the scan budget either — this also holds when the token pushdown is unavailable. If a constrained search returns nothing, it reruns once without the token filter as a safety net for unforeseen tokenizer edge cases (e.g. unicode filenames). Patterns yielding no guaranteed tokens (such as `*test*`) and collections where index creation failed simply skip the pushdown.
- `search_changed` now pushes the changed-file set into retrieval as an exact `MatchAny` path filter, so ranking happens within the changed files only and a match can no longer rank below the candidate pool and silently disappear. The candidate pool shrinks accordingly (`limit*2`), the post-intersection remains as belt-and-suspenders, and the no-results message states plainly that nothing in the changed files matched. Change sets over 500 files fall back to the previous post-filter behavior (pool of `limit*20` capped at 200) to keep filter payloads small, and only then does the message mention the candidate-pool caveat.
- `path:` and `-path:` deliberately keep post-filtering over their widened candidate pool. Their semantics include substring-within-a-component matching (`path:earch` matches `src/mcp_codesearch/`, `path:src/mcp` matches `src/mcpx/`), so no token-based prefilter is a superset of their matches and a pushdown would drop valid results.

## [1.5.2] - 2026-06-12

### Changed

- Bumped the shared `vector-core` library to v1.2.5. `QdrantStorage.get_metadata` now only JSON-deserializes dict-shaped strings, symmetric with `store_metadata` which only serializes dicts. This improves the precision of mcp-codesearch's embedding-model guard: stored model names that happen to look like non-dict JSON (e.g. `"123"`) now round-trip as strings and are actually compared, instead of deserializing to a non-string and failing open (silently skipping the check).

## [1.5.1] - 2026-06-12

### Fixed

- Path boosting no longer clamps scores to 1.0, which had been collapsing exact-match relevance tiers (name=3.0, summary=2.0, content=1.0) into a tie. Previously the post-boost sort degraded to storage scroll order for exact results, so a `function:` query could truncate away the chunk literally named in the query in favor of incidental content matches, and test-path demotion had no effect on exact results. Tiers now survive boosting; score normalization to 0-1 still runs afterwards, so reported scores are unchanged in scale.
- The `file:pattern` query syntax now actually filters results. It was parsed and stripped from the search text but never applied, so `code_search("connection pooling file:db.py")` silently searched the whole codebase. The pattern is matched case-insensitively against the filename component using glob semantics: `file:db.py` keeps `src/db.py` but drops `src/db_pool.py`, and `file:*.sql` works as expected. It composes with `path:` and `-path:` filters, and is now documented in the README.
- `search_changed` is more honest and less likely to miss matches. It works by intersecting top-ranked whole-codebase results with the changed-file set; the candidate pool grew from `limit*5` to `limit*20` (capped at 200), the no-match message now states that nothing matched within the top-ranked candidates rather than claiming every changed file was searched, and the tool docstring documents the ranking-intersection limitation.

## [1.5.0] - 2026-06-12

### Added

- Exact-match search now uses Qdrant full-text payload indexes (`content`, `name`, `summary`) as a server-side pre-filter, replacing the previous scan of every point in the collection with a scan of only the points containing the query's tokens. Word-boundary matching semantics and field-based scoring are unchanged: a regex hit implies the query's own tokens are present, so the pre-filter cannot drop matches, and the token-anywhere candidates it adds are still rejected by the regex. Queries the index cannot serve safely (no alphanumeric content, or a word longer than the indexed token limit) skip the fast path, and a fast path that finds nothing falls back to the exhaustive scan. One deliberate precision improvement: fields over the regex size cutoff are matched by plain substring in the exhaustive scan, which can surface mid-token hits (`handle_request` inside `xhandle_requestx`) that contradict the word-boundary contract; the pre-filter does not produce these, so such false positives no longer appear alongside genuine word-boundary matches. They still appear, unchanged, when the fast path finds nothing and the exhaustive scan runs. True word-boundary occurrences in oversized fields tokenize at their boundaries and are therefore always visible to the pre-filter.
- Text indexes are created automatically on new collections and added lazily (idempotently) to existing collections on their first exact-match search. Index creation is additive and reversible: it never modifies points, and a failure merely leaves the search unaccelerated.

## [1.4.3] - 2026-06-12

### Changed

- Bumped the shared `vector-core` library to v1.2.4, which makes `FactStore.create()`/`update()` validate their inputs up front: blank subject/predicate/object/fact-type fields and out-of-range confidence values now raise `ValueError` before any database access. mcp-codesearch uses neither the facts store nor the glossary, so this is dependency hygiene with no behavior change for this server.

## [1.4.2] - 2026-06-12

### Changed

- Bumped the shared `vector-core` library to v1.2.3, which makes the glossary store's `update()` uniqueness check self-excluding: renaming an entry's term to a case variant of itself (e.g. "USAF" → "Usaf") or to one of its own aliases no longer fails with a spurious collision against the entry's own rows. mcp-codesearch does not expose glossary tools, so this is dependency hygiene with no behavior change for this server.

## [1.4.1] - 2026-06-12

### Changed

- Bumped the shared `vector-core` library to v1.2.2, which makes glossary store `create()`/`update()` atomic: alias validation (cross-entry collisions and case-normalized intra-list duplicates) now runs before any row is written, with a rollback-on-error backstop. mcp-codesearch does not expose glossary tools, so this is dependency hygiene with no behavior change for this server.

## [1.4.0] - 2026-06-11

### Added

- **Embedding-model mismatch detection (same-dimension case).** v1.3.0 catches an embedding-model swap whose output dimension differs; this release closes the silent half: a swap to a *same-dimension* model passes the dimension check, every Qdrant operation succeeds, and searches quietly return meaningless results because query and stored vectors come from incompatible embedding spaces. The configured `VECTOR_EMBEDDING_MODEL` is now recorded in each collection's metadata at index time and compared whenever an existing collection is reused; a definite mismatch fails fast with a `force_reindex` hint, exactly like the dimension guard. The guard is fail-open: no configured model, missing metadata, or an unreadable stored value never blocks. Collections indexed before this release are stamped with the current model on first reuse, so protection begins immediately without reindexing (a one-time `last_updated` refresh per legacy collection is the only visible effect).

## [1.3.1] - 2026-06-11

### Changed

- Bumped the shared `vector-core` library to v1.2.1, a fix release (fact batch-read ordering, glossary `entry_hash` staleness, per-batch embedding progress callbacks, blank/duplicate glossary input validation). None of the fixed code paths are exercised by mcp-codesearch at runtime, so this is dependency hygiene with no behavior change for code search.

## [1.3.0] - 2026-05-31

### Added

- **Embedding-dimension mismatch detection.** When an already-indexed codebase is searched or re-indexed and its collection's stored dense vectors were built with a different embedding dimension than the one now configured — e.g. `VECTOR_EMBEDDING_MODEL` was switched to a model with a different output size — indexing now fails fast with a clear, actionable error that points at `force_reindex`, instead of letting a cryptic Qdrant dimension error surface deep inside a search (or, for a same-dimension model swap, silently returning meaningless results). The guard runs whenever an existing collection is reused, so it covers `code_search`, `search_multiple`, and `search_changed` through their shared auto-index path. It is fail-open: when the expected dimension is unknown (auto-detection has not resolved it) or the stored dimension cannot be read, indexing proceeds untouched — only a definite mismatch is refused. `force_reindex` is unaffected, since it deletes and recreates the collection with the current model.

## [1.2.2] - 2026-05-31

### Added

- **Jupyter notebook (`.ipynb`) indexing.** Notebooks are now discovered and made searchable by their *code*: a new `indexer/notebook.py` reduces a notebook to the source of its `code` cells (markdown, raw, and output cells are dropped), joined with `# %%` cell markers, which is then chunked as Python with full tree-sitter AST support — so a notebook's functions and classes are searchable like any other source file. The conversion is applied through a single shared read path used by both full discovery and incremental change-detection, so a notebook's content hash is computed over its extracted code (output-only edits don't trigger re-indexing, and notebooks never re-index perpetually). Code-less or unparseable notebooks are skipped rather than failing a codebase index. Supports both nbformat v4 (`cells`) and legacy v3 (`worksheets[*].cells` with `input`).

### Fixed

- **Incremental change-detection now removes a previously-indexed file that has become unindexable** — e.g. a notebook whose code cells were all deleted, a file that was emptied, or one that became unreadable. The fast scan still reported such a file by path (so it wasn't treated as deleted) while the content read yielded nothing (so it wasn't treated as modified), leaving its chunks stale in the index; it is now treated as a deletion. (Latent before this release; reachable for any file type, newly easy to hit via notebooks.)
- **Output-only notebook edits no longer cause a needless re-index.** Notebooks are excluded from the size-delta "definitely modified" shortcut and always hash-verified against their *extracted code*, so adding large cell outputs (which changes the raw file size but not the code) does not re-index the notebook.
- **A notebook's cell outputs no longer affect whether it is indexed at all.** Notebooks are judged by their (typically small) extracted code rather than their raw JSON size, so large embedded outputs can't push a notebook past `max_file_size_kb` — which would otherwise exclude it from discovery and then delete it from the index on the next incremental scan. (Non-notebook files are still subject to the size limit.)

## [1.2.1] - 2026-05-30

### Changed

- Bumped the `vector-core` dependency to `v1.2.0`.

### Fixed

- Annotated `valid_results` in the incremental-reindex token fetch (`indexing_service.py`) so `mypy src` is clean again; the empty-list initializer was inferred too narrowly.

## [1.2.0] - 2026-05-30

### Added

- **Cross-codebase global ranking for `search_multiple`** — pass `global_ranking=True` to merge results from every searched codebase into a single list ranked *across* codebases, each tagged with its source, answering "across all my repos, where is the best match?". Ranking uses Reciprocal Rank Fusion (via `vector-core`), which fuses by rank position and is therefore robust to the fact that raw similarity scores from different collections are not directly comparable. A result that appears in more than one codebase (e.g. a nested repo indexed both on its own and as part of its parent) is de-duplicated by absolute file location. Supported in `text`, `markdown`, and `json` output.

### Changed

- **`search_multiple` now searches codebases concurrently** instead of sequentially. Indexing and search for each codebase run under `asyncio.gather`, so overall latency is bounded by the slowest codebase rather than the sum of them all. Output ordering, per-codebase `=== path ===` grouping, and per-codebase error isolation are unchanged.

### Fixed

- **`search_multiple` no longer reports cached results as "No results found."** The grouped output keyed off `results_count`, which is left at `0` on a cache hit; it now renders the response's formatted output directly (matching `code_search`), so repeated multi-codebase searches show their results.

## [1.1.1] - 2026-05-30

### Changed

- Bumped the `vector-core` dependency to `v1.1.0`, which adds nested ignore-file support to `FileDiscovery`.

## [1.1.0] - 2026-05-30

### Added

- **Nested `.gitignore` support** — ignore rules are now honored at every directory level, matching git's "deeper files override shallower" semantics (including `!` re-include negations), instead of only the repository-root `.gitignore`.
- **`.codesearchignore` files** — exclude paths from indexing using gitignore syntax without affecting git's own behavior. Honored at any directory level. Useful for vendored code, generated files, or large data that should stay tracked by git but out of the index.
- **`.git/info/exclude` support** — repo-local (uncommitted) excludes are now respected. The user's global `core.excludesFile` is intentionally not consulted, keeping indexing reproducible across machines.

### Changed

- File discovery now prunes ignored directories during traversal (git does not descend into them), avoiding wasted work on excluded subtrees.
- `discover_files()` and `scan_file_metadata()` now share a single traversal, so full indexing and incremental change detection always agree on which files are indexable.

## [1.0.3] - 2026-05-27

### Fixed

- Aligned the runtime package `__version__` constant, project metadata, lockfile package entry, and version regression test.
- Bumped the `vector-core` dependency to `v1.0.5`, where `vector_core.__version__` matches package metadata.

## [1.0.2] - 2026-05-25

### Changed

- Bumped `vector-core` dependency to the reachable `v1.0.4` tag, aligning with corrected Vector Core release metadata.

## [1.0.1] - 2026-05-23

### Changed

- Tagged the first reproducible consumer release after pinning `vector-core` to `v1.0.3`.

## [1.0.0] - 2026-03-20

Initial public release.

### Features

- **Semantic code search** using Qdrant and OpenAI-compatible embeddings
- **11 MCP tools**: code_search, find_references, find_similar, search_changed, search_multiple, index_status, force_reindex, preview_index, list_collections, delete_collection, cleanup_orphans
- **AST-aware chunking** for 18 languages (Python, TypeScript, Rust, Go, Java, C/C++, etc.)
- **Hybrid search** combining dense embeddings with TF-IDF sparse vectors (RRF fusion)
- **Query preprocessing** with code synonym expansion and structured query syntax (`function:`, `class:`, `path:`, `scope:`)
- **Git integration** for searching changed files (`--since`, branch diffs)
- **Multi-collection search** across multiple indexed codebases
- **Incremental indexing** with change detection (only re-indexes modified files)
- **Graceful degradation** to sparse-only search when embeddings are unavailable
