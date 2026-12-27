---
name: codesearch
description: Find code by behavior, locate similar snippets or symbol references, and search Git changes from the shell.
---

# codesearch

Search by behavior when you do not know where to look. For exact text or a small set of known files, start with `rg` or `grep`.

```sh
codesearch retry with backoff -p repo-a -p repo-b --global
codesearch error handling --since main --prefix src
codesearch 'fn:Reset path:src'              # functions and methods under matching directories
codesearch 'setup file:*.md'               # Markdown hits include their heading path
codesearch 'fn:Reset class:WorkerPool'      # a method of a class
codesearch '"exact phrase"'                 # single quotes for the shell; filters can follow the phrase
codesearch similar -F src/retry.ts -l ts    # leaves out the file itself
codesearch refs UserService
codesearch index --dry-run --show-files
codesearch collections cleanup
```

Query syntax: `fn:NAME`, `class:NAME`, `struct:NAME`, `path:PART`, `-path:PART`, `file:GLOB`, `scope:function`.

- The first search builds the index, which can take minutes. Later ones update it.
- If you plan to read the source, use `--files -n 3` for paths without previews. To see whole matching chunks instead of the first few lines, use `-f markdown` with a small `-n`.
- `--prefix src` matches a directory prefix. `path:src` matches part of a directory name anywhere.
- Without `-p`, uses the Git root, or the current directory outside Git. `-p subdir` reuses the index of an indexed parent.
- `--since` takes a revision, `2026-12-01` or `3.days.ago`, and includes uncommitted and untracked files.
- `--json` prints one object: `results`, `truncated` and `notes`, or `error`. Notes also go to stderr.
- `codesearch -- status` searches for a command name as text.
- Add `--apply` to apply cleanup, retirement, or vocabulary repairs.
- Run `codesearch <cmd> --help` for options.
