---
name: codesearch
description: Find code by what it does, by name or by exact text, find similar code, and list where a name is used, from the shell.
---

# codesearch

Use it when you do not know which words are in the code, or to get to know a codebase. It answers in a fraction of a second and shows the code, so there is often no need to open the file. For a plain text or regular expression, `rg` is as good.

```sh
codesearch how are failed requests retried        # quotes are not needed
codesearch WorkerPool.reset                       # a name: its definition, and where it is used
codesearch 'fn:parse class:Config path:src'       # definitions by a part of their name
codesearch '"exact phrase" -path:test'            # exact text; single quotes for the shell
codesearch error handling --since main            # only files changed since a revision or date
codesearch rate limit -p ../other-repo -p src     # other codebases, or a part of this one
codesearch similar -F src/retry.py                # code like that of a file, or on stdin
codesearch refs WorkerPool                        # all lines with a name, and what they are in
```

- Filters: `fn:NAME`, `class:NAME`, `path:PART`, `-path:PART`, `file:GLOB`, `scope:test`, `scope:impl` (no tests).
- The first hits come with their code, short functions as a whole, long classes by their members, and the others only with their place. `-n 3` for less, `-n 30` for more, `--files` for paths only, `-l py` for a language.
- Without `-p`, it searches the whole Git repository around the current directory.
- The index updates itself. Only the first search in a large codebase takes some seconds.
- With `--json`, a search prints one object with `results`, `truncated` and `notes`, and for a name also `uses`, or with `error`.
- `codesearch -- status` searches for a word that is also a command.
