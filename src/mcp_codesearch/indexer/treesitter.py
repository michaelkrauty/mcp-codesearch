"""Tree-sitter based code chunking."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from typing import Any

import tree_sitter_language_pack
from pydantic import BaseModel

from mcp_codesearch.settings import settings

logger = logging.getLogger(__name__)

# Parser cache to avoid repeated get_parser() calls
# Protected by lock for thread safety during concurrent indexing
_parser_cache: dict[str, Any] = {}
_parser_cache_lock = threading.Lock()
_parser_locks: dict[str, threading.Lock] = {}


class Chunk(BaseModel):
    """A code chunk extracted from a file."""

    content: str
    chunk_type: str  # function, class, method, block
    name: str | None
    start_line: int
    end_line: int
    context: str | None  # Parent class/module name
    imports: list[str] | None = None  # File-level imports (attached to all chunks)
    start_byte: int | None = None
    end_byte: int | None = None
    source_coverage: bool = True  # Synthetic overviews do not represent their source range
    source_chunk_type: str | None = None  # Original container kind for synthetic overviews


# Map our language names to tree-sitter language names
LANGUAGE_MAP = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "typescript",
    "go": "go",
    "rust": "rust",
    "java": "java",
    "c": "c",
    "cpp": "cpp",
    "ruby": "ruby",
    "php": "php",
    "swift": "swift",
    "kotlin": "kotlin",
    "scala": "scala",
    "csharp": "csharp",
    "bash": "bash",
    "html": "html",
    "css": "css",
    # Config/data languages
    "sql": "sql",
    "json": "json",
    "yaml": "yaml",
    "toml": "toml",
}

# Match exact grammar names before the generic substring rules. Both constructor
# and destructor contain "struct", and records have a class-like declaration list.
_CSHARP_TYPES = {
    "class_declaration": "class",
    "record_declaration": "class",
    "interface_declaration": "interface",
    "struct_declaration": "struct",
    "enum_declaration": "enum",
    "delegate_declaration": "type",
    "method_declaration": "function",
    "local_function_statement": "function",
    "constructor_declaration": "function",
    "destructor_declaration": "function",
    "operator_declaration": "function",
    "conversion_operator_declaration": "function",
    "indexer_declaration": "indexer",
    "property_declaration": "property",
    "field_declaration": "field",
    "event_declaration": "event",
    "event_field_declaration": "event",
}

# Node types that represent top-level definitions
DEFINITION_TYPES = {
    "python": [
        "function_definition",
        "async_function_definition",
        "class_definition",
        "decorated_definition",
    ],
    "javascript": [
        "function_declaration",
        "class_declaration",
        "arrow_function",
        "method_definition",
    ],
    "typescript": [
        "function_declaration",
        "class_declaration",
        "arrow_function",
        "method_definition",
        "interface_declaration",
        "type_alias_declaration",
    ],
    "go": ["function_declaration", "method_declaration", "type_declaration"],
    "rust": ["function_item", "impl_item", "struct_item", "enum_item", "trait_item"],
    "java": ["method_declaration", "class_declaration", "interface_declaration"],
    "c": ["function_definition", "struct_specifier"],
    "cpp": ["function_definition", "class_specifier", "struct_specifier"],
    "ruby": ["method", "class", "module"],
    "php": ["function_definition", "class_declaration", "method_declaration"],
    "swift": ["function_declaration", "class_declaration", "struct_declaration"],
    "kotlin": ["function_declaration", "class_declaration"],
    "scala": ["function_definition", "class_definition", "object_definition"],
    "csharp": list(_CSHARP_TYPES),
    # SQL: CREATE statements for schemas
    "sql": [
        "create_table_statement",
        "create_view_statement",
        "create_function_statement",
        "create_procedure_statement",
        "create_index_statement",
    ],
    # JSON/YAML/TOML: data structures (will fall back to line chunking if no definitions found)
    "json": ["object", "array"],  # Top-level structures
    "yaml": ["block_mapping", "block_sequence"],  # Top-level YAML structures
    "toml": ["table", "array"],  # Top-level TOML structures
}


# Direct-child node types that carry a definition's name, across languages.
_NAME_NODE_TYPES = frozenset(
    {
        "identifier",  # most languages
        "name",  # Ruby methods
        "property_identifier",  # JS/TS methods
        "type_identifier",  # Rust
        "field_identifier",  # Go methods
        "simple_identifier",  # Swift / Kotlin
        "constant",  # Ruby class / module
    }
)


def _declarator_name_dfs(node: Any, source: bytes) -> str | None:
    """Find the declared name within a C/C++ declarator subtree, descending to
    the innermost identifier through wrappers (pointer/reference/array/
    parenthesized/template) and qualified names. Scope qualifiers are
    ``namespace_identifier`` nodes (not matched), and parameter/template-argument
    lists are skipped, so ``ns::C::f`` and ``C::f<int>`` both resolve to ``f``.

    Iterative (like the main chunk walker) so a deeply nested declarator -- many
    parenthesized wrappers around the name -- cannot blow the recursion limit.
    """
    stack: list[Any] = [node]
    while stack:
        current = stack.pop()
        if current.type in ("identifier", "field_identifier", "destructor_name", "operator_name"):
            return source[current.start_byte : current.end_byte].decode("utf-8", errors="ignore")
        # Push children in reverse so they pop in source order.
        for child in reversed(current.children):
            if child.type in ("parameter_list", "template_argument_list"):
                continue
            stack.append(child)
    return None


def _name_from_declarator(node: Any, source: bytes) -> str | None:
    """Resolve a C/C++ definition's name by descending into its declarator child
    (not the sibling return type) to the innermost name. Handles return types,
    pointer/reference/array/parenthesized wrappers, template specializations, and
    qualified names (``ns::C::f`` -> ``f``). Non-C/C++ grammars have no
    ``*_declarator`` child, so this returns None and the caller falls back to the
    generic name-node scan.
    """
    for child in node.children:
        if child.type.endswith("_declarator"):
            return _declarator_name_dfs(child, source)
    return None


def _scope_resolution_name(node: Any, source: bytes) -> str | None:
    """Ruby namespaced name (``Foo::Bar``): the unqualified name is the final
    ``constant`` of the ``scope_resolution`` node. Returns None if it has no
    constant child (unexpected, lets the caller fall through)."""
    constants = [g for g in node.children if g.type == "constant"]
    if constants:
        last = constants[-1]
        return source[last.start_byte : last.end_byte].decode("utf-8", errors="ignore")
    return None


def _get_node_name(node: Any, source: bytes) -> str | None:
    """Extract name from a definition node."""
    # C/C++ carry the name under the `declarator` field, after the return type;
    # resolve that first so the return type is not mistaken for the name
    # (e.g. `Foo bar()` -> "bar").
    declarator_name = _name_from_declarator(node, source)
    if declarator_name is not None:
        return declarator_name
    # The grammar's `name` field is authoritative when present. Preferring it over
    # the generic child scan below avoids picking a preceding name-typed sibling
    # such as a named RETURN TYPE: a Java method orders `<return type> name(...)`,
    # and a named return type is itself a `type_identifier`/`identifier` (in
    # `_NAME_NODE_TYPES`) that precedes the method name, so the scan would return
    # the return type (e.g. `String getName()` -> "String"). The `name` field
    # resolves the real name.
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        if name_node.type == "scope_resolution":
            scoped = _scope_resolution_name(name_node, source)
            if scoped is not None:
                return scoped
        else:
            return source[name_node.start_byte : name_node.end_byte].decode(
                "utf-8", errors="ignore"
            )
    # Fallback for grammars whose definition node has no `name` field.
    for child in node.children:
        if child.type in _NAME_NODE_TYPES:
            return source[child.start_byte : child.end_byte].decode("utf-8", errors="ignore")
        # Ruby namespaced class/module (Foo::Bar): the name is a scope_resolution
        # whose final constant is the unqualified name.
        if child.type == "scope_resolution":
            scoped = _scope_resolution_name(child, source)
            if scoped is not None:
                return scoped
    return None


def _csharp_name(node: Any, source: bytes) -> str | None:
    """Name special members without mistaking an identifier return type for a name."""
    if node.type == "indexer_declaration":
        return "this[]"
    if node.type in ("operator_declaration", "conversion_operator_declaration"):
        field = "operator" if node.type == "operator_declaration" else "type"
        target = node.child_by_field_name(field)
        words = [
            child.type
            for child in node.children
            if child.type in ("implicit", "explicit", "operator", "checked")
        ]
        if target is not None:
            words.append(source[target.start_byte : target.end_byte].decode())
        return " ".join(words)
    name = _get_node_name(node, source)
    return f"~{name}" if name and node.type == "destructor_declaration" else name


def _csharp_fields(node: Any, source: bytes, context: str | None) -> Iterator[Chunk]:
    """Partition a field or event declaration once, even for many initializers."""
    variables = [
        variable
        for declaration in node.named_children
        if declaration.type == "variable_declaration"
        for variable in declaration.named_children
        if variable.type == "variable_declarator"
    ]
    ends = [variable.start_byte for variable in variables[1:]]
    return _partition(node, source, context, variables, ends)


def _go_types(node: Any, source: bytes, context: str | None) -> Iterator[Chunk]:
    """Partition a type declaration, keeping the comments on a type with it."""
    types: list[Any] = []
    ends = []
    last = None  # The previous type, or the last comment that belongs to it
    for child in node.named_children:
        if child.type == "comment":
            # A comment belongs to the type that ends on the line it starts on.
            if last and child.start_point.row == last.end_point.row:
                last = child
        elif child.type in ("type_spec", "type_alias"):
            if last:
                newline = source.find(b"\n", last.end_byte, child.start_byte)
                end = newline if newline != -1 else child.start_byte
                while source[end : end + 1].isspace():
                    end += 1
                if newline != -1:
                    # The indentation of the next line belongs to what follows.
                    end = source.rfind(b"\n", newline, end) + 1
                ends.append(end)
            types.append(child)
            last = child
    return _partition(node, source, context, types, ends)


def _go_receiver(node: Any, source: bytes) -> list[str]:
    """The type that a Go method belongs to, as context. Nothing else has a receiver."""
    receiver = node.child_by_field_name("receiver")
    stack = [receiver] if receiver else []
    while stack:
        current = stack.pop()
        if current.type == "type_identifier":
            return [f"type:{current.text.decode()}"]
        # Pointers, parentheses and type arguments can surround the name, which comes first.
        stack.extend(reversed(current.named_children))
    return []


def _partition(
    node: Any, source: bytes, context: str | None, parts: list[Any], ends: list[int]
) -> Iterator[Chunk]:
    """Split a declaration of several names after each of them, without gaps."""
    start, line = node.start_byte, node.start_point.row + 1
    for part, end in zip(parts, [*ends, node.end_byte], strict=False):
        text = source[start:end].decode()
        yield Chunk(
            content=text,
            chunk_type=_node_to_chunk_type(node.type),
            name=_get_node_name(part, source),
            start_line=line,
            end_line=line + text.count("\n") - int(text.endswith("\n")),
            context=context,
            start_byte=start,
            end_byte=end,
        )
        start, line = end, line + text.count("\n")


# Declarations that can define several names. Each is a definition in one language only.
_SPLIT_DECLARATIONS = {
    "field_declaration": _csharp_fields,
    "event_field_declaration": _csharp_fields,
    "type_declaration": _go_types,
}


def _node_to_chunk_type(node_type: str) -> str:  # noqa: PLR0911
    """Map tree-sitter node type to our chunk type."""
    if node_type in _CSHARP_TYPES:
        return _CSHARP_TYPES[node_type]
    if "function" in node_type or "method" in node_type:
        return "function"
    if "class" in node_type:
        return "class"
    if "interface" in node_type or "trait" in node_type:
        return "interface"
    if "struct" in node_type:
        return "struct"
    if "enum" in node_type:
        return "enum"
    if "impl" in node_type:
        return "impl"
    if "module" in node_type:
        return "module"
    if "type" in node_type:
        return "type"
    return "block"


def _get_cached_parser(ts_language: str) -> Any | None:
    """Get parser from cache, creating if needed (thread-safe).

    Always uses the lock for portability - the performance overhead is minimal
    since parser creation is the slow path, and dict reads being "atomic" in
    CPython is an implementation detail not guaranteed across Python versions.
    """
    with _parser_cache_lock:
        if ts_language in _parser_cache:
            return _parser_cache[ts_language]

        try:
            parser = tree_sitter_language_pack.get_parser(ts_language)  # type: ignore[arg-type]
            _parser_cache[ts_language] = parser
        except (LookupError, ValueError, OSError, RuntimeError) as e:
            # LookupError: unsupported language
            # ValueError: invalid language specification
            # OSError: library loading failed
            # RuntimeError: parser initialization failed
            logger.debug(f"Cannot create tree-sitter parser for {ts_language}: {e}")
            # A later indexing pass may be able to load the grammar.
            return None

        return _parser_cache[ts_language]


def _get_parser_lock(ts_language: str) -> threading.Lock:
    """Return the per-language lock protecting a cached parser instance."""
    with _parser_cache_lock:
        return _parser_locks.setdefault(ts_language, threading.Lock())


def _build_context_path(context_parts: list[str]) -> str | None:
    """Build hierarchical context path from parts.

    Example: ['class:Outer', 'class:Inner'] -> 'class:Outer.class:Inner'
    """
    if not context_parts:
        return None
    return ".".join(context_parts)


def _extract_docstring(source: bytes, node: Any, language: str) -> str | None:
    """Extract docstring from class/function node if present."""
    # Find body/block child
    body = None
    for child in node.children:
        if child.type in ("block", "class_body", "body"):
            body = child
            break

    if not body or not body.children:
        return None

    first_stmt = body.children[0]

    # Python: docstring as first statement
    if language == "python":
        # Current grammar: string node directly in block
        if first_stmt.type == "string":
            raw = source[first_stmt.start_byte : first_stmt.end_byte]
            text = raw.decode("utf-8", errors="ignore")
            # Clean up triple quotes
            text = text.strip("'\"")
            return text[:300]  # Limit docstring length
        # Older grammar: expression_statement containing a string
        elif first_stmt.type == "expression_statement":
            for child in first_stmt.children:
                if child.type == "string":
                    raw = source[child.start_byte : child.end_byte]
                    text = raw.decode("utf-8", errors="ignore")
                    text = text.strip("'\"")
                    return text[:300]

    return None


def _generate_class_overview(node: Any, source: bytes, name: str | None, language: str) -> str:
    """Generate class overview with docstring and method signatures.

    For large classes, creates a summary instead of storing full content.
    Format:
        class ClassName:
            '''Docstring'''

            def method1(self, args): ...
            def method2(self, args): ...
    """

    def signature(definition: Any) -> str:
        # C# attributes can precede a signature on their own lines, and a
        # method's entire body can share a line with its signature.
        if language == "csharp":
            body = definition.child_by_field_name("body")
            end = body.start_byte if body else definition.end_byte
        else:
            end = source.find(b"\n", definition.start_byte, definition.end_byte)
            if end == -1:
                end = definition.end_byte
        return source[definition.start_byte : end].decode().rstrip()

    parts = [signature(node)]

    # Try to extract docstring
    docstring = _extract_docstring(source, node, language)
    if docstring:
        # Format docstring nicely
        parts.append(f'    """{docstring}"""')

    # Extract method signatures
    method_sigs = []
    for child in node.children:
        if child.type in ("block", "class_body", "body") or (
            language == "csharp" and child.type == "declaration_list"
        ):
            for stmt in child.named_children:
                member = (
                    stmt.child_by_field_name("definition")
                    if stmt.type == "decorated_definition"
                    else stmt
                )
                if member and _node_to_chunk_type(member.type) == "function":
                    method_sigs.append(f"    {signature(member).strip()} ...")

    if method_sigs:
        parts.append("")
        parts.extend(method_sigs[:20])  # Limit to 20 methods in overview
        if len(method_sigs) > 20:
            # Note: Individual methods are still extracted as separate searchable chunks
            remaining = len(method_sigs) - 20
            parts.append(f"    # ... and {remaining} more methods (each indexed separately)")

    return "\n".join(parts)


def parse_source(source: bytes, language: str) -> Any | None:
    """Return the root of the syntax tree, or None if the parser is unavailable."""
    ts_language = LANGUAGE_MAP[language]
    parser = _get_cached_parser(ts_language)
    if parser is None:
        return None
    # tree-sitter Parser instances are stateful and not safe to drive from two
    # worker threads concurrently. Different languages retain independent
    # locks so unrelated parsers can still run in parallel.
    with _get_parser_lock(ts_language):
        return parser.parse(source).root_node


def chunk_with_treesitter(content: str, language: str) -> list[Chunk]:
    """Extract definitions, returning an empty list if the parser is unavailable."""
    return try_chunk_with_treesitter(content, language) or []


def try_chunk_with_treesitter(content: str, language: str) -> list[Chunk] | None:
    """Distinguish a failed parser load (None) from a file without definitions ([])."""
    if language not in LANGUAGE_MAP:
        return []

    source = content.encode("utf-8")
    root = parse_source(source, language)
    if root is None:
        return None

    definition_types = set(DEFINITION_TYPES.get(language, []))
    chunks: list[Chunk] = []

    # Iterative DFS over the AST. A recursive walker blows Python's default
    # recursion limit (1000) on files with deeply nested expressions —
    # heavily-parenthesized math, long method chains, large template trees, etc.
    # Children are pushed in reverse so they pop in source order.
    stack: list[tuple[Any, list[str]]] = [(root, [])]
    while stack:
        node, context_parts = stack.pop()

        # Only NAMED definition nodes are real definitions. Some grammars name a
        # definition's node type identically to its keyword token (e.g. Ruby's
        # anonymous `class`/`module` tokens have node.type == "class"/"module"),
        # and emitting a chunk for that token would collide with the real
        # definition's point id (same start line) and overwrite its content.
        if not (node.is_named and node.type in definition_types):
            for child in reversed(node.children):
                stack.append((child, context_parts))
            continue

        full_context = _build_context_path(context_parts + _go_receiver(node, source))
        if split := _SPLIT_DECLARATIONS.get(node.type):
            chunks.extend(split(node, source, full_context))
            continue
        # Handle decorated definitions (Python). The wrapper node carries the
        # decorators, but the type and container decisions, the overview
        # generation, and the child traversal must run on the inner definition
        # (function_definition / class_definition). Driving them off the wrapper
        # types every decorated def as a generic "block" and a decorated class
        # never yields its overview or per-method chunks. The chunk content and
        # line range stay on the outer node so the decorators remain part of it.
        type_node = node
        if node.type == "decorated_definition":
            type_node = node.child_by_field_name("definition") or node

        name = (
            _csharp_name(node, source)
            if language == "csharp"
            else _get_node_name(type_node, source)
        )
        chunk_type = _node_to_chunk_type(type_node.type)
        if type_node.type == "record_declaration" and any(
            child.type == "struct" for child in type_node.children
        ):
            chunk_type = "struct"
        is_container = chunk_type in ("class", "struct", "impl") or (
            language == "csharp" and chunk_type == "interface"
        )
        lines = node.end_point[0] - node.start_point[0] + 1

        if is_container and lines > settings.class_split_threshold:
            overview_content = _generate_class_overview(type_node, source, name, language)
            # The overview is built from the inner class node and would drop the
            # @decorator lines that precede it; prepend them so the overview
            # chunk still contains the class decorators. The slice is empty for
            # an undecorated class (where type_node is node), making this a no-op.
            decorators = source[node.start_byte : type_node.start_byte].decode(
                "utf-8", errors="ignore"
            )
            overview_content = decorators + overview_content
            chunks.append(
                Chunk(
                    content=overview_content,
                    chunk_type="class_overview",
                    name=name,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    context=full_context,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                    source_coverage=False,
                    source_chunk_type=chunk_type,
                )
            )
        else:
            chunks.append(
                Chunk(
                    content=source[node.start_byte : node.end_byte].decode(),
                    chunk_type=chunk_type,
                    name=name,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    context=full_context,
                    start_byte=node.start_byte,
                    end_byte=node.end_byte,
                )
            )

        # C# methods and accessors can contain further local function declarations.
        if is_container or language == "csharp":
            new_context = context_parts + [f"{chunk_type}:{name}"] if name else context_parts
            for child in reversed(type_node.children):
                stack.append((child, new_context))

    return chunks


def is_supported(language: str) -> bool:
    """Check if language is supported by tree-sitter chunking."""
    return language in LANGUAGE_MAP
