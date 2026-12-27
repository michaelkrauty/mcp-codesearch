"""Code chunking router with fallback."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from itertools import pairwise

from mcp_codesearch.settings import settings

from .treesitter import Chunk, parse_source, try_chunk_with_treesitter

# File-local policies, independent of the collection's embedding identity.
# An absent marker remains current for languages not listed here.
CHUNK_POLICIES = {"markdown": "markdown-sections-v1", "csharp": "csharp-ast-v1"}

_FENCE_OPEN = re.compile(r"(?: {0,3}|( {0,3}(?:[-+*]|[0-9]{1,9}[.)])[ \t]{1,4}))(`{3,}|~{3,})(.*)")


_FRONT_MATTER = re.compile(r"---[ \t\r]*\n(.*?)^(?:---|\.\.\.)[ \t\r]*$", re.M | re.S)


def _front_matter_lines(content: str) -> int:
    """Count the lines of front matter, a YAML mapping between lines of dashes at the top.

    Anything else there is Markdown, as a thematic break can start a document too.
    """
    match = _FRONT_MATTER.match(content)
    root = parse_source(match[1].encode(), "yaml") if match else None
    if match is None or root is None or root.has_error:
        return 0
    values = [value for document in root.named_children for value in document.named_children]
    is_mapping = any(
        node.type in ("block_mapping", "flow_mapping")
        for value in values
        for node in value.named_children
    )
    return match[0].count("\n") + 1 if is_mapping else 0


def build_chunk_vocabulary_text(content: str, imports: list[str] | None) -> str:
    """Add imports to chunk content for embedding or vocabulary accounting."""
    if imports:
        return "Uses: " + ", ".join(imports) + "\n\n" + content
    return content


def _markdown_headings(content: str) -> Iterator[tuple[int, str | None]]:
    """Yield zero-based ATX heading lines and their paths, outside code fences."""
    path: list[tuple[int, str]] = []
    fence = ""
    list_indent = ""
    first_content = None
    content = content.removeprefix("\ufeff")
    body_start = _front_matter_lines(content)
    for index, raw in enumerate(content.split("\n")):
        line = raw.rstrip(" \t\r")
        if not line:
            continue
        if first_content is None:
            first_content = index
        if index < body_start:
            continue
        if fence:
            # Measure closing indentation relative to the enclosing list item.
            body = line.expandtabs(4) if list_indent else line
            if body.startswith(list_indent):
                close = re.fullmatch(r" {0,3}(`{3,}|~{3,})", body[len(list_indent) :])
                if close and close[1].startswith(fence):
                    fence = ""
                continue
            # Leaving the list item also ends an unclosed fence.
            fence = ""
        if marker := _FENCE_OPEN.match(line):
            prefix, run, info = marker.groups()
            if run[0] == "~" or "`" not in info:
                fence = run
                list_indent = " " * len((prefix or "").expandtabs(4))
            continue
        if not (heading := re.match(r" {0,3}(#{1,6})(?=[ \t]|$)(.*)", line)):
            continue
        level = len(heading[1])
        title = re.sub(r"(?<=[ \t])#+$", "", heading[2]).strip(" \t")
        while path and path[-1][0] >= level:
            path.pop()
        if title:
            # Cap each of the six possible levels before copying it into every
            # descendant's name. The full title remains in the source span.
            path.append((level, title[:80]))
        # Include leading blank lines rather than embedding an empty preamble.
        start = 0 if index == first_content else index
        yield start, " > ".join(name for _, name in path) or None


def _chunk_fixed_size(
    content: str,
    chunk_size: int = 500,
    overlap: int = 25,
    *,
    headings: Iterable[tuple[int, str | None]] = (),
) -> list[Chunk]:
    """Split by lines with overlap, restarting the window at each heading."""
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be less than chunk_size ({chunk_size})")

    # Keep the line terminators in the source spans, including at zero overlap.
    source = content.encode("utf-8")
    offsets = [0, *(m.end() for m in re.finditer(b"\n", source))]
    if not source or offsets[-1] != len(source):
        offsets.append(len(source))
    sections: dict[int, str | None] = {0: None}  # Preamble or headingless file
    sections.update(headings)
    sections[len(offsets) - 1] = None
    chunks = []
    for (first, name), (stop, _) in pairwise(sections.items()):
        for start in range(first, stop, chunk_size - max(0, overlap)):
            end = min(start + chunk_size, stop)
            chunks.append(
                Chunk(
                    content=source[offsets[start] : offsets[end]].decode("utf-8"),
                    chunk_type="section" if name else "block",
                    name=name,
                    start_line=start + 1,
                    end_line=end,
                    context=None,
                    start_byte=offsets[start],
                    end_byte=offsets[end],
                )
            )
            if end == stop:
                break

    return chunks


def _merge_small_chunks(
    chunks: list[Chunk], min_lines: int = 10, source: bytes | None = None
) -> list[Chunk]:
    """Merge small blocks or introductory sections without losing distinct names."""
    if len(chunks) <= 1:
        return chunks

    merged = []
    current = None

    for chunk in chunks:
        chunk_lines = chunk.end_line - chunk.start_line + 1

        if current is None:
            current = chunk
            continue

        current_lines = current.end_line - current.start_line + 1

        # A tiny parent and its first subsection share the child's full path.
        # Siblings have distinct names, as do AST definitions. Keep those separate.
        nested = (
            current.chunk_type == chunk.chunk_type == "section"
            and current.name is not None
            and chunk.name is not None
            and chunk.name.startswith(current.name + " > ")
        )
        if (
            (nested or current.chunk_type == chunk.chunk_type == "block")
            and current_lines < min_lines
            and chunk_lines < min_lines
            and chunk.end_line - current.start_line < settings.chunk_max_lines
            and chunk.start_line <= current.end_line + 2  # Adjacent or 1 line gap
        ):
            # Merge into current (preserve original chunk type)
            current = Chunk(
                content=(
                    source[current.start_byte : chunk.end_byte].decode("utf-8")
                    if source is not None
                    else current.content + "\n" + chunk.content
                ),
                chunk_type=current.chunk_type,
                name=chunk.name if nested else current.name,
                start_line=current.start_line,
                end_line=chunk.end_line,
                context=current.context,
                start_byte=current.start_byte,
                end_byte=chunk.end_byte,
            )
        else:
            merged.append(current)
            current = chunk

    if current:
        merged.append(current)

    return merged


def chunk_file(content: str, language: str) -> list[Chunk]:
    """Split source into searchable chunks, falling back to fixed-size windows."""
    return chunk_file_with_policy(content, language)[0]


def chunk_file_with_policy(content: str, language: str) -> tuple[list[Chunk], str | None]:
    """Return the policy actually applied, leaving parser failures eligible for retry."""
    definitions = try_chunk_with_treesitter(content, language)
    chunks = definitions or _chunk_fixed_size(
        content,
        chunk_size=settings.chunk_max_lines,
        overlap=settings.chunk_overlap_lines,
        headings=_markdown_headings(content) if language == "markdown" else (),
    )
    source = content.encode("utf-8")
    chunks = _merge_small_chunks(chunks, min_lines=settings.chunk_min_lines, source=source)
    if definitions:
        chunks = _cover_source_gaps(source, chunks)

    # Extract file-level imports and attach to all chunks
    imports = _extract_imports(content, language)
    if imports:
        for chunk in chunks:
            chunk.imports = imports

    return chunks, CHUNK_POLICIES.get(language) if definitions is not None else None


def _gap_metadata(container: Chunk | None, start: int) -> tuple[str, str | None, str | None]:
    """Only the gap containing a split container's header declares the symbol."""
    if container is None:
        return "block", None, None
    kind = container.source_chunk_type or "class"
    if start == container.start_byte:
        return kind, container.name, container.context
    context = container.context
    if container.name:
        part = f"{kind}:{container.name}"
        context = f"{context}.{part}" if context else part
    return "block", None, context


def _cover_source_gaps(source: bytes, chunks: list[Chunk]) -> list[Chunk]:
    """Cover the union's gaps, retaining the innermost split container's context."""
    # Walk the source once. A class can have thousands of members, so neither
    # recount the file prefix nor search all containers for every separator.
    boundaries: dict[int, list[Chunk]] = {0: [], len(source): []}
    for chunk in chunks:
        if chunk.start_byte is not None and chunk.end_byte is not None:
            boundaries.setdefault(chunk.start_byte, []).append(chunk)
            boundaries.setdefault(chunk.end_byte, [])

    containers: list[Chunk] = []
    previous: Chunk | None = None
    gaps: list[Chunk] = []
    line = 1
    for start, end in pairwise(sorted(boundaries)):
        while containers and (containers[-1].end_byte or 0) <= start:
            containers.pop()
        for chunk in boundaries[start]:
            if not chunk.source_coverage:
                containers.append(chunk)
            elif previous is None or (chunk.end_byte or 0) > (previous.end_byte or 0):
                previous = chunk

        next_line = line + source.count(b"\n", start, end)
        if previous is None or (previous.end_byte or 0) <= start:
            text = source[start:end].decode()
            if previous and text.isspace():
                # Do not embed a separate whitespace-only hit for every member.
                previous.content += text
                previous.end_byte = end
                previous.end_line = next_line - int(text.rstrip(" \t").endswith("\n"))
            else:
                kind, name, context = _gap_metadata(containers[-1] if containers else None, start)
                previous = Chunk(
                    content=text,
                    chunk_type=kind,
                    name=name,
                    start_line=line,
                    end_line=next_line - int(text.endswith("\n")),
                    context=context,
                    start_byte=start,
                    end_byte=end,
                )
                gaps.append(previous)
        line = next_line
    return sorted([*chunks, *gaps], key=lambda chunk: (chunk.start_byte or 0, chunk.end_byte or 0))


def _extract_module_docstring(  # noqa: PLR0912, PLR0915
    content: str, language: str
) -> str | None:
    """
    Extract module-level docstring from file content.

    Supports:
    - Python: '''docstring''' or \"\"\"docstring\"\"\"
    - JavaScript/TypeScript: /** JSDoc comment */
    - Rust: //! module doc or /// crate doc
    - Go: // Package comment before package declaration
    - Java: /** Javadoc */
    """
    # Skip shebang and encoding lines for all languages
    lines = content.split("\n")
    start_idx = 0
    for i, line in enumerate(lines[:5]):  # Check first 5 lines
        stripped = line.strip()
        if stripped.startswith("#!") or (stripped.startswith("#") and "coding" in stripped):
            start_idx = i + 1
            continue
        if not stripped:
            start_idx = i + 1
            continue
        break

    remaining = "\n".join(lines[start_idx:])

    if language == "python":
        # Python: triple-quoted string at start
        patterns = [
            r'^"""(.*?)"""',  # Double-quoted
            r"^'''(.*?)'''",  # Single-quoted
        ]
        for pattern in patterns:
            match = re.search(pattern, remaining, re.DOTALL)
            if match:
                docstring = match.group(1).strip()
                return docstring[:300] if docstring else None

    elif language in ("javascript", "typescript"):
        # JSDoc: /** ... */ at file start
        match = re.search(r"^\s*/\*\*(.*?)\*/", remaining, re.DOTALL)
        if match:
            # Clean up JSDoc formatting: remove leading * from each line
            docstring = match.group(1)
            docstring = re.sub(r"^\s*\*\s?", "", docstring, flags=re.MULTILINE)
            docstring = docstring.strip()
            return docstring[:300] if docstring else None

    elif language == "rust":
        # Rust: //! inner doc comments or /// outer doc at start
        doc_lines = []
        for line in remaining.split("\n")[:30]:  # Check first 30 lines
            stripped = line.strip()
            if stripped.startswith("//!") or stripped.startswith("///"):
                # Remove doc comment prefix and leading space
                doc_content = re.sub(r"^//[!/]\s?", "", stripped)
                doc_lines.append(doc_content)
            elif stripped.startswith("//"):
                continue  # Regular comment, skip
            elif stripped and not stripped.startswith("#"):  # Non-comment code reached
                break
        if doc_lines:
            return "\n".join(doc_lines)[:300]

    elif language == "go":
        # Go: // comments before package declaration
        doc_lines = []
        for line in remaining.split("\n")[:30]:
            stripped = line.strip()
            if stripped.startswith("//"):
                doc_content = stripped[2:].strip()
                doc_lines.append(doc_content)
            elif stripped.startswith("package "):
                break  # Reached package declaration
            elif stripped and not stripped.startswith("//"):
                break  # Non-comment code
        if doc_lines:
            return "\n".join(doc_lines)[:300]

    elif language == "java":
        # Javadoc: /** ... */ at file start (after package/import)
        # Look for first /** that comes before a class
        match = re.search(r"/\*\*(.*?)\*/", remaining, re.DOTALL)
        if match:
            docstring = match.group(1)
            docstring = re.sub(r"^\s*\*\s?", "", docstring, flags=re.MULTILINE)
            docstring = docstring.strip()
            return docstring[:300] if docstring else None

    return None


def _extract_imports(content: str, language: str) -> list[str]:
    """Extract import/require statements from file content."""
    imports = []

    if language == "python":
        # Python: import X, from X import Y
        for match in re.finditer(r"^(?:from\s+(\S+)|import\s+(\S+))", content, re.MULTILINE):
            module = match.group(1) or match.group(2)
            if module:
                # Get base module (before any dots or commas)
                parts = module.split(".")
                base = parts[0] if parts else module
                base_parts = base.split(",")
                base = base_parts[0] if base_parts else base
                if base not in imports:
                    imports.append(base)
    elif language in ("javascript", "typescript"):
        # JS/TS: import X from 'Y', require('Y')
        js_import_pattern = r"(?:from\s+['\"]([^'\"]+)['\"]|require\(['\"]([^'\"]+)['\"])"
        for match in re.finditer(js_import_pattern, content):
            module = match.group(1) or match.group(2)
            if module and module not in imports:
                imports.append(module)
    elif language == "go":
        # Go: import "X" or import ( "X" "Y" ), only at the top level
        root = parse_source(content.encode(), "go")
        specs = [
            spec
            for node in (root.named_children if root else ())
            if node.type == "import_declaration"
            for child in node.named_children
            for spec in (child.named_children if child.type == "import_spec_list" else [child])
            if spec.type == "import_spec"
        ]
        for spec in specs:
            path = spec.child_by_field_name("path").text.decode().strip('"`')
            module = path.rpartition("/")[2]  # Get package name
            if module and module not in imports:
                imports.append(module)

    return imports[:15]  # Limit to 15


def generate_file_summary(content: str, chunks: list[Chunk], language: str) -> str:
    """
    Generate intelligent file summary from content and AST chunks.

    Extracts:
    1. Module docstring (if present)
    2. Import statements (summarized)
    3. Top-level definitions (from chunks)

    Falls back to content[:500] if nothing useful extracted.
    """
    parts = []

    # 1. Try to extract module docstring
    docstring = _extract_module_docstring(content, language)
    if docstring:
        parts.append(docstring)

    # 2. Extract and summarize imports
    imports = _extract_imports(content, language)
    if imports:
        parts.append(f"Imports: {', '.join(imports)}")

    # 3. List top-level definitions from chunks
    TYPE_ABBREV = {
        "function": "fn",
        "class": "cls",
        "class_overview": "cls",
        "interface": "ifc",
        "struct": "struct",
        "enum": "enum",
        "impl": "impl",
        "module": "mod",
        "type": "type",
        "block": "blk",
    }
    definitions = []
    for chunk in chunks:
        # Top-level only, which every definition in Go is, even a method.
        if chunk.name and (chunk.context is None or language == "go"):
            type_abbrev = TYPE_ABBREV.get(chunk.chunk_type, chunk.chunk_type[:3])
            definition = f"{type_abbrev}:{chunk.name}"
            if definition not in definitions:
                definitions.append(definition)
                if len(definitions) == 15:
                    break

    if definitions:
        parts.append(f"Defines: {', '.join(definitions)}")

    # 4. Build summary
    if parts:
        return "\n".join(parts)

    # Fallback: use first N chars, trying to find a clean break
    fallback = content[:500]
    # Try to end at a newline
    last_newline = fallback.rfind("\n")
    if last_newline > 200:
        fallback = fallback[:last_newline]

    return fallback
