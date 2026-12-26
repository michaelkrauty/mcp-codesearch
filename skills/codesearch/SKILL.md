---
name: codesearch
description: Find code by behavior, locate similar snippets or symbol references, and search Git changes from the shell.
---

# codesearch

Use it when you know what code does. Use `rg` or `grep` for exact text or exhaustive matches.

```sh
codesearch retry with backoff -p repo-a -p repo-b --global
codesearch error handling --since main --prefix src
codesearch 'fn:Reset path:src'              # functions and methods under matching directories
codesearch 'setup file:*.md'               # Markdown hits include their heading path
codesearch '"exact phrase"'    # double quotes around the whole query, single quotes for the shell
codesearch similar -F snippet.py
codesearch refs UserService
codesearch index --dry-run --show-files
codesearch collections cleanup
```

Query syntax: `fn:NAME`, `class:NAME`, `struct:NAME`, `path:PART`, `-path:PART`, `file:GLOB`, `scope:function`.

- The first search builds the index, which can take minutes. Later ones update it.
- `--prefix src` matches a directory prefix. `path:src` matches part of a directory name anywhere.
- Without `-p`, uses the Git root, or the current directory outside Git. `-p subdir` reuses the index of an indexed parent.
- `--since` takes a revision, `2026-12-01` or `3.days.ago`, and includes uncommitted and untracked files.
- `--json` prints one object: `results`, `truncated` and `notes`, or `error`. Notes also go to stderr.
- `codesearch -- status` searches for a command name as text.
- Add `--apply` to apply cleanup, retirement, or vocabulary repairs.
- Run `codesearch <cmd> --help` for options.
