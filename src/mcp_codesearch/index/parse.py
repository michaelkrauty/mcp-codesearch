"""Cut a source file into pieces for search, and find the definitions in it.

The way to cut follows semble (https://github.com/MinishLab/semble, MIT license): whole
syntax nodes are put together up to a length, and only longer ones are opened.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Container
from functools import cache, cached_property
from itertools import pairwise
from typing import NamedTuple

from tree_sitter import Language, Node, Parser, Point, Query, QueryCursor, QueryError

from mcp_codesearch.index.languages import DEFINITIONS, PATTERNS, REQUIRE

logger = logging.getLogger(__name__)

# About twenty lines: enough to tell what the code does, and little to read.
_LENGTH = 750
_TINY = 50
_DEPTH = 500

Span = tuple[int, int]


class Symbol(NamedTuple):
    """A definition, with what it is in (``Outer.Inner``) and the bytes that it spans.

    They include comments and decorators before it, after which it begins at ``own``.
    """

    name: str
    kind: str
    parent: str | None
    start: int
    end: int
    own: int


def parse(source: bytes, language: str, grammar: str) -> tuple[list[Span], list[Symbol]]:
    """Return the pieces of a file and its definitions, both in order."""
    if language == "markdown":
        sections = _sections(source)
        starts = {section.start for section in sections}
        parts = pairwise(sorted({0, *starts, len(source)}))
        return _merge([span for part in parts for span in _lines(source, *part)], starts), sections
    parser = _parser(grammar)
    if parser is None:
        return _lines(source, 0, len(source)), _outline(source)
    root = parser.parse(source).root_node
    query = _query(grammar)
    symbols = _definitions(root, query) if query else _outline(source)
    starts = {symbol.start for symbol in symbols}
    # Tests that are in the same file, as is usual in Rust, should be found apart from it.
    tests = [s for s in symbols if s.kind == "module" and s.name.lower() in ("test", "tests")]
    borders = {border for symbol in tests for border in (symbol.start, symbol.end)}
    return _complete(source, _merge(_pieces(root, borders), starts, borders)), symbols


@cache
def _language(grammar: str) -> Language | None:
    import tree_sitter_language_pack  # noqa: PLC0415

    try:
        return tree_sitter_language_pack.get_language(grammar)  # type: ignore[arg-type]
    except (LookupError, ValueError, OSError, RuntimeError) as e:
        logger.info("No grammar for %s: %s", grammar, e)
        return None


def _parser(grammar: str) -> Parser | None:
    language = _language(grammar)
    return Parser(language) if language else None


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #


def _pieces(node: Node, borders: Collection[int], depth: int = 0) -> list[Span]:
    """Group neighboring nodes up to the length, and open those that are longer.

    No group is on both sides of one of the ``borders``.
    """
    children = node.children
    if not children or node.end_byte - node.start_byte < _TINY or depth > _DEPTH:
        return [(node.start_byte, node.end_byte)]
    spans: list[Span] = []
    start = end = total = 0
    for child in children:
        length = child.end_byte - child.start_byte
        if total and (
            total + length > _LENGTH
            or any(start < border <= child.start_byte for border in borders)
        ):
            spans.append((start, end))
            total = 0
        if length > _LENGTH:
            spans += _pieces(child, borders, depth + 1)
            continue
        if not total:
            start = child.start_byte
        end, total = child.end_byte, total + length
    if total:
        spans.append((start, end))
    return spans


def _merge(spans: list[Span], starts: Container[int], borders: Collection[int] = ()) -> list[Span]:
    """Join neighbors that fit together, such as small functions.

    ``starts`` are the places where a definition begins. The end of another one before it
    is only joined if it is short, so that most definitions can be read from their start.
    Nothing is joined across ``borders``.
    """
    merged: list[Span] = []
    total = 0
    for start, end in spans:
        length = end - start
        fits = total + length <= _LENGTH and (total < _LENGTH / 3 or start not in starts)
        if merged and fits and not any(merged[-1][0] < border <= start for border in borders):
            merged[-1] = (merged[-1][0], end)
            total += length
        else:
            merged.append((start, end))
            total = length
    return merged


def _complete(source: bytes, spans: list[Span]) -> list[Span]:
    """Add text that is in no node, and split a node without parts, such as a long string."""
    complete: list[Span] = []
    last = 0
    for start, end in spans:
        begin = last if source[last:start].strip() else start
        last = end
        if end - begin > 4 * _LENGTH:
            complete += _lines(source, begin, end)
        elif source[begin:end].strip():
            complete.append((begin, end))
    if source[last:].strip():
        complete += _lines(source, last, len(source))
    return complete


def _lines(source: bytes, start: int, end: int) -> list[Span]:
    """Cut between lines."""
    spans: list[Span] = []
    while start < end:
        stop = start + _LENGTH
        if stop < end:
            # The last line that ends within the length, or else the first one at all.
            newline = source.rfind(b"\n", start, stop)
            if newline < 0:
                newline = source.find(b"\n", stop, end)
            stop = newline + 1 if newline >= 0 else end
        stop = min(stop, end)
        if source[start:stop].strip():
            spans.append((start, stop))
        start = stop
    return spans


# --------------------------------------------------------------------------- #
# Definitions
# --------------------------------------------------------------------------- #

# Nodes around a definition that belong to it, always or if it is alone in them.
_WRAPPERS = frozenset(
    "decorated_definition export_statement method_signature template_declaration".split()
)
_DECLARATIONS = frozenset(
    "const_declaration event_field_declaration expression_statement lexical_declaration "
    "type_declaration var_declaration variable_declaration".split()
)
# A type that is only mentioned, as in ``struct point *p``, has no body.
_NEED_BODY = frozenset("class_specifier enum_specifier struct_specifier union_specifier".split())
_CONTAINERS = frozenset("class enum impl interface module struct type".split())
_IDENTIFIER = re.compile(r"(?:^|_)(?:identifier|name)$|^(?:constant|word)$")


@cache
def _query(grammar: str) -> Query | None:
    """What finds the definitions, or None for a language that is only known by its lines."""
    language = _language(grammar)
    if language is None:
        return None
    patterns = [
        f"({node}) @{kind}"
        for kind, nodes in DEFINITIONS.get(grammar, {}).items()
        for node in nodes.split()
        if language.id_for_node_kind(node, True)
    ]
    for pattern in PATTERNS.get(grammar, ()):
        try:
            Query(language, pattern)
        except QueryError as e:
            logger.debug("Pattern %s: %s", pattern, e)
        else:
            patterns.append(pattern)
    return Query(language, "\n".join(patterns)) if patterns else None


def _definitions(root: Node, query: Query) -> list[Symbol]:
    """Find the definitions with a name, and nest them."""
    found: dict[Span, tuple[str, str, str | None, int]] = {}
    for kind, nodes in QueryCursor(query).captures(root).items():
        for node in nodes:
            if node.type in _NEED_BODY and node.child_by_field_name("body") is None:
                continue
            owner, name = _name(node)
            span = _extent(node)
            # A constant can hold a function, which tells more about it.
            if name and (kind != "constant" or span not in found):
                owner = _receiver(node) or owner
                found[span] = (name, _kind(node, kind), owner, node.start_byte)
    symbols: list[Symbol] = []
    open_: list[Symbol] = []
    for (start, end), (name, kind, owner, own) in sorted(
        found.items(), key=lambda i: (i[0][0], -i[0][1])
    ):
        while open_ and open_[-1].end <= start:
            open_.pop()
        names = [symbol.name for symbol in open_ if symbol.kind in _CONTAINERS]
        parent = ".".join([*names, *([owner] if owner else [])]) or None
        symbol = Symbol(name, kind, parent, start, end, own)
        symbols.append(symbol)
        open_.append(symbol)
    return symbols


def _extent(node: Node) -> Span:
    """The bytes of a definition with ``export`` and the like, and what is written before it."""
    while (parent := node.parent) is not None and (
        parent.type in _WRAPPERS or (parent.type in _DECLARATIONS and parent.named_child_count == 1)
    ):
        node = parent
    body = node.next_named_sibling  # which in Dart is not a part of the function
    end = body if body is not None and body.type == "function_body" else node
    # Comments and attributes, if they begin their line and there is no blank one after them
    first = node
    before = node.prev_sibling
    while before is not None and ("comment" in before.type or before.type == "attribute_item"):
        above = before.prev_sibling
        if before.end_point.row < first.start_point.row - 1 or (
            above is not None
            and above.end_point.row >= before.start_point.row
            and above.end_point.column
        ):
            break
        first, before = before, above
    return first.start_byte, end.end_byte


def _kind(node: Node, kind: str) -> str:
    """Tell apart what a grammar has one node for."""
    if node.type in ("type_spec", "type_alias"):  # Go
        value = node.child_by_field_name("type")
        kinds = {"struct_type": "struct", "interface_type": "interface"}
        return kinds.get(value.type, kind) if value else kind
    if kind == "class":  # ``struct`` in Swift, ``interface`` in Kotlin, ``record struct`` in C#
        words = {child.type for child in node.children if not child.is_named}
        if "extension" in words:
            return "impl"
        return next((word for word in ("struct", "enum", "interface") if word in words), kind)
    return kind


def _text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", errors="replace")


def _receiver(node: Node) -> str | None:
    """The type that a Go method belongs to, which is not around it."""
    receiver = node.child_by_field_name("receiver") if node.type == "method_declaration" else None
    return _first(receiver, "type_identifier") if receiver else None


def _first(node: Node, kind: str) -> str | None:
    """The first node of a type in a small subtree."""
    pending = [node]
    while pending:
        node = pending.pop()
        if node.type == kind:
            return _text(node)
        pending += reversed(node.named_children)
    return None


# What a name can belong to, if it is written before it, and the name.
_Name = tuple[str | None, str | None]


def _name(node: Node) -> _Name:  # noqa: PLR0911
    """The name that a definition introduces."""
    if node.type == "impl_item":  # Rust, where a trait can stand before the type
        target = node.child_by_field_name("type")
        return None, (_first(target, "type_identifier") or _text(target)) if target else None
    if special := _csharp_member(node):
        return None, special
    if node.type == "init_declaration":
        return None, "init"
    if node.type == "Decl":  # Zig
        return None, _first(node, "IDENTIFIER")
    if clause := node.child_by_field_name("clause"):  # Erlang
        return _name(clause)
    for field in ("declarator", "name", "pattern", "left", "lhs"):
        if (named := node.child_by_field_name(field)) is not None:
            if field == "declarator" and named.type.endswith("declarator"):
                return _declared(named)
            return _parts(_text(named))
    for child in node.named_children:
        if _IDENTIFIER.search(child.type) or child.type in ("object_reference", "variable_list"):
            return _parts(_text(child))
        if child.type in ("signature", "type_head", "call_expression"):  # Julia
            while child.named_children and child.type != "field_expression":
                child = child.named_children[0]  # noqa: PLW2901
            return _parts(_text(child))
    return None, None


def _parts(text: str) -> _Name:
    """Take a name such as ``Foo::Bar``, ``M.foo`` or ``Foo.prototype.bar`` apart."""
    *owners, name = (part.strip('`"[] ') for part in re.split(r"::|[.:]", text))
    if not name or len(name) > 200 or re.search(r"\s", name):
        return None, None
    nobody = ("", "exports", "module", "prototype", "self", "this")
    owner = next((part for part in reversed(owners) if part not in nobody), None)
    return owner if owner and re.fullmatch(r"\w+", owner) else None, name


def _declared(node: Node) -> _Name:
    """The name in a C or C++ declarator, past pointers, parentheses and qualifiers."""
    names = ("identifier", "field_identifier", "type_identifier", "destructor_name")
    owner = None
    pending = [node]
    while pending:
        node = pending.pop()
        if node.type in names:
            return owner, _text(node)
        if node.type == "operator_name":
            return owner, " ".join(_text(node).split())
        if node.type == "qualified_identifier" and (scope := node.child_by_field_name("scope")):
            owner = _text(scope.child_by_field_name("name") or scope)
            pending += [name for name in [node.child_by_field_name("name")] if name]
            continue
        skipped = ("parameter_list", "template_argument_list")
        pending += [child for child in reversed(node.children) if child.type not in skipped]
    return None, None


def _csharp_member(node: Node) -> str | None:
    """Names of C# members that have none of their own."""
    if node.type == "indexer_declaration":
        return "this[]"
    if node.type in ("operator_declaration", "conversion_operator_declaration"):
        kept = ("implicit", "explicit", "operator", "checked")
        words = [child.type for child in node.children if child.type in kept]
        field = "operator" if node.type == "operator_declaration" else "type"
        target = node.child_by_field_name(field)
        return " ".join([*words, _text(target)]) if target else None
    if node.type == "destructor_declaration":
        name = node.child_by_field_name("name")
        return f"~{_text(name)}" if name else None
    return None


# --------------------------------------------------------------------------- #
# What is code and what is not
# --------------------------------------------------------------------------- #

_TEXT = re.compile(
    r"comment|string|heredoc|haddock|jsx_text|marginalia|regex|quoted_(?:content|element)"
    r"|str_(?:lit|text)|^(?:content|literal|pod)$",
    re.IGNORECASE,
)
# Statements that make names known, but do nothing with them
_IMPORT = re.compile(
    r"import|^package|preproc_include|open_module|use_(?:declaration|statement)|using_d"
    r"|extern_crate|export_(?:attribute|clause)|namespace_export|^(?:exports|header)$"
    r"|^shorthand_property_identifier_pattern$"
)
_VARIABLES = ("lexical_declaration", "variable_declaration")


class Code:
    """The lines of a source file, which are parsed when it is first of use."""

    def __init__(self, lines: list[str], grammar: str) -> None:
        self._lines = lines
        self._grammar = grammar

    @cached_property
    def _root(self) -> Node | None:
        parser = _parser(self._grammar)
        return parser.parse("\n".join(self._lines).encode()).root_node if parser else None

    def is_at(self, number: int, column: int) -> bool:
        """Whether there is code at a place in a line, and not a comment, text or an import."""
        if self._root is None:
            return True
        place = Point(number - 1, len(self._lines[number - 1][:column].encode()))
        cursor = self._root.walk()
        kind = ""
        while cursor.goto_first_child_for_point(place) is not None:
            node = cursor.node
            if node is None or node.start_point > place:  # The place is between two nodes.
                break
            if (
                _IMPORT.search(node.type)
                or (kind == "export_statement" and node.type == "identifier")
                or (node.type in _VARIABLES and REQUIRE.match(_text(node)))
            ):
                return False
            kind = node.type
        return not _TEXT.search(kind)


# --------------------------------------------------------------------------- #
# Without a grammar that tells what is defined
# --------------------------------------------------------------------------- #

_OUTLINE_KINDS = {
    **dict.fromkeys("def defmacro defn defp fn fun func function proc sub".split(), "function"),
    **dict.fromkeys("class object".split(), "class"),
    **dict.fromkeys("defmodule module namespace".split(), "module"),
    **dict.fromkeys("defprotocol interface protocol trait".split(), "interface"),
    **dict.fromkeys("record struct union".split(), "struct"),
    "const": "constant",
    "enum": "enum",
    "type": "type",
}
_OUTLINE = re.compile(
    r"([ \t]*)\(?(?:(?:pub|export|default|async|static|private|public|inline|local)\s+)*"
    rf"({'|'.join(_OUTLINE_KINDS)})[ \t]+([^\W\d][\w.:!?]*)"
)
_CLOSER = re.compile(r"\s*(?:[})\]]|end\b)")


def _outline(source: bytes) -> list[Symbol]:
    """Take a line that starts like a definition for one, up to the next line as far out."""
    symbols: list[Symbol] = []
    open_: list[tuple[int, int, str, str, str | None]] = []

    def close(indent: int, end: int) -> None:
        while open_ and open_[-1][0] >= indent:
            _, start, name, kind, owner = open_.pop()
            names = [around[2] for around in open_ if around[3] in _CONTAINERS]
            parent = ".".join([*names, *([owner] if owner else [])]) or None
            symbols.append(Symbol(name, kind, parent, start, end, start))

    offset = 0
    for raw in source.splitlines(keepends=True):
        line = raw.decode("utf-8", errors="replace")
        if line.strip():
            indent = len(line) - len(line.lstrip())
            closer = _CLOSER.match(line) is not None
            close(indent, offset + len(raw) if closer else offset)
            if match := _OUTLINE.match(line):
                owner, name = _parts(match[3])
                if name:
                    open_.append((indent, offset, name, _OUTLINE_KINDS[match[2]], owner))
        offset += len(raw)
    close(0, offset)
    return sorted(symbols, key=lambda symbol: (symbol.start, -symbol.end))


_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def _sections(source: bytes) -> list[Symbol]:
    """The sections of a Markdown file, each named by its headings: ``Setup > Credentials``."""
    sections: list[Symbol] = []
    open_: list[tuple[int, int, str]] = []

    def close(level: int, end: int) -> None:
        while open_ and open_[-1][0] >= level:
            _, start, name = open_.pop()
            sections.append(Symbol(name, "section", None, start, end, start))

    fence = ""
    offset = 0
    for raw in source.splitlines(keepends=True):
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if match := _FENCE.match(line):
            mark, rest = match[1], match[2]
            if not fence:
                fence = mark
            elif mark.startswith(fence) and not rest.strip():
                fence = ""
        elif not fence and (match := _HEADING.match(line)):
            level = len(match[1])
            title = " ".join((match[2] or "").split())[:80] or "untitled"
            close(level, offset)
            open_.append((level, offset, f"{open_[-1][2]} > {title}" if open_ else title))
        offset += len(raw)
    close(0, offset)
    return sorted(sections, key=lambda section: (section.start, -section.end))
