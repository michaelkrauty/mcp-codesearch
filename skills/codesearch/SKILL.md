---
name: codesearch
description: Find code by behavior, locate similar snippets or symbol references, and search Git changes from the shell.
---

# codesearch

Use it when you know what code does. Use `rg` or `grep` for exact text or exhaustive matches.

```sh
codesearch retry with backoff -p repo-a -p repo-b --global
codesearch search error handling --since main
codesearch similar -F snippet.py
codesearch refs UserService
codesearch index --dry-run --show-files
codesearch collections cleanup
```

Query syntax: `fn:NAME`, `class:NAME`, `struct:NAME`, `path:PREFIX`, `-path:PATTERN`, `file:GLOB`, `scope:function`, `"exact phrase"`.

- `--json` prints one JSON object; diagnostics go to stderr.
- `codesearch -- status` searches for a command name as text.
- Without `-p`, uses the Git root, or the current directory outside Git.
- Add `--apply` to apply cleanup, retirement, or vocabulary repairs.
- Run `codesearch <cmd> --help` for options.
