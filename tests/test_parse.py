"""How files are cut into pieces, and which definitions are found in them."""

from __future__ import annotations

import re
import time

import pytest

from mcp_codesearch.index.languages import DEFINITIONS, EXTENSIONS, PATTERNS, grammar_of
from mcp_codesearch.index.parse import Code, _language, _query, parse


def symbols(language: str, source: str, path: str = "x") -> list[str]:
    """The definitions in a source, as ``kind parent.name``."""
    _, found = parse(source.encode(), language, grammar_of(path, language))
    return [f"{s.kind} {f'{s.parent}.' if s.parent else ''}{s.name}" for s in found]


CSHARP = """namespace Example;
interface IWidget { Result Read(); }
readonly record struct Pair(int Left, int Right);
delegate Result Handler<T>(T value);
class Widget : IWidget {
    public event Handler<Widget> Opened, Closed;
    public Widget() { Init(); }
    ~Widget() { Dispose(); }
    public Widget Value { get; set; }
    public Widget this[int i] => values[i];
    public static Widget operator checked ++(Widget w) => w;
    public static explicit operator List<Result>?(Widget w) => w.Values;
    Result IWidget.Read() => new();
}
"""
CPP = """int *foo() { return 0; }
std::string ns::Foo::bar() { return {}; }
template<class T> void baz() {}
namespace n { class K { ~K() {} bool operator==(const K& o) const { return true; } }; }
enum class Color { Red };
typedef struct { int a; } Point;
struct point *p;
#define SQUARE(x) x*x
"""
GO = """package main
type Pool struct{ Max int }
type (
	Job    interface{ Run() }
	Name   = string
	List[T any] []T
)
const Limit = 3
func (p *Pool) Reset() {}
func (List[T]) Len() int { return 0 }
func New() *Pool { return nil }
"""
TYPESCRIPT = """export interface User { id: string }
export const add = (a: number) => a + 1;
export default class Foo { bar(): void {} baz = () => 1; }
abstract class B { abstract h(): void }
type T = string;
namespace N { export function f() {} }
const X = 5;
"""
RUST = """pub struct Point { x: i32 }
impl<T> Display for Wrapper<T> { fn fmt(&self) {} }
trait Shape { fn area(&self) -> f32; }
macro_rules! square { () => {} }
const LIMIT: i32 = 1;
"""
JAVASCRIPT = """const b = () => {};
class C { get d() { return 1 } #e() {} }
Foo.prototype.f = function() {};
module.exports = { g() {} };
"""
CASES = {
    "csharp": (
        CSHARP,
        "interface IWidget, function IWidget.Read, struct Pair, type Handler, "
        "class Widget, event Widget.Opened, event Widget.Closed, function Widget.Widget, "
        "function Widget.~Widget, property Widget.Value, property Widget.this[], "
        "function Widget.operator checked ++, function Widget.explicit operator List<Result>?, "
        "function Widget.Read",
    ),
    "cpp": (
        CPP,
        "function foo, function Foo.bar, function baz, module n, class n.K, function n.K.~K, "
        "function n.K.operator==, enum Color, type Point, macro SQUARE",
    ),
    "go": (
        GO,
        "struct Pool, interface Job, type Name, type List, constant Limit, function Pool.Reset, "
        "function List.Len, function New",
    ),
    "typescript": (
        TYPESCRIPT,
        "interface User, function add, class Foo, function Foo.bar, function Foo.baz, class B, "
        "function B.h, type T, module N, function N.f, constant X",
    ),
    "rust": (
        RUST,
        "struct Point, impl Wrapper, function Wrapper.fmt, interface Shape, function Shape.area, "
        "macro square, constant LIMIT",
    ),
    "javascript": (
        JAVASCRIPT,
        "function b, class C, function C.d, function C.#e, function Foo.f, function g",
    ),
    "python": (
        "LIMIT = 3\nclass A:\n    @property\n    def b(self): pass\n    async def c(self): pass\n",
        "constant LIMIT, class A, function A.b, function A.c",
    ),
    "java": (
        "class Foo { MyType build() { return null; } enum E { A } record R(int a) {} }",
        "class Foo, function Foo.build, enum Foo.E, class Foo.R",
    ),
    "ruby": (
        "class Foo::Bar\n  def m\n  end\n  def self.s; end\nend\nmodule M; end\n",
        "class Foo.Bar, function Bar.m, function Bar.s, module M",
    ),
    "swift": (
        "struct P { init(a: Int) {} }\nprotocol Q { func r() }\nextension P { func t() {} }\n",
        "struct P, function P.init, interface Q, function Q.r, impl P, function P.t",
    ),
    "kotlin": (
        "fun greet(x: Int) {}\ninterface I\nenum class C { X }\nobject O\n",
        "function greet, interface I, enum C, class O",
    ),
    "haskell": (
        "data T = A | B\nclass C a where\n  f :: a -> a\ng :: Int -> Int\ng x = x\n",
        "type T, interface C, function g",
    ),
    "lua": ("function M.a() end\nM.b = function() end\n", "function M.a, function M.b"),
    "julia": (
        "function Base.show(io) end\nmutable struct B{T} <: C end\ng(x) = x\n",
        "function Base.show, struct B, function g",
    ),
    "erlang": ("foo(X) -> X.\n-record(r, {a}).\n", "function foo, struct r"),
    "r": ("f <- function(x) x\n", "function f"),
    "zig": (
        "pub fn add(a: i32) i32 { return a; }\nconst Foo = struct { fn b() void {} };\n",
        "function add, struct Foo, function Foo.b",
    ),
    "sql": ("create table a.users (id int);\n", "class a.users"),
    # Languages that are only known by the look of their lines
    "elixir": (
        "defmodule Foo.Bar do\n  def baz(x), do: x\n  defp q(y) do\n    y\n  end\nend\n",
        "module Foo.Bar, function Bar.baz, function Bar.q",
    ),
    "clojure": ("(defn foo [x] x)\n", "function foo"),
}


@pytest.mark.parametrize("language", CASES)
def test_definitions(language):
    source, expected = CASES[language]
    assert ", ".join(symbols(language, source)) == expected


@pytest.mark.parametrize("grammar", sorted({*DEFINITIONS, *PATTERNS}))
def test_every_kind_of_node_is_in_the_grammar(grammar):
    """An update of the grammars could rename one, and its definitions would be missing."""
    language = _language(grammar)
    nodes = {node for kinds in DEFINITIONS.get(grammar, {}).values() for node in kinds.split()}
    assert [node for node in nodes if not language.id_for_node_kind(node, True)] == []
    assert _query(grammar)


def test_languages_with_a_grammar():
    grammars = {grammar_of(f"x{ext}", language) for ext, language in EXTENSIONS.items()}
    assert sorted(grammar for grammar in grammars if _language(grammar) is None) == []


def test_definitions_span_what_belongs_to_them():
    def spans(language, source):
        data = source.encode()
        return {s.name: data[s.start : s.end].decode() for s in parse(data, language, language)[1]}

    source = "@cached\ndef f():\n    pass\n\ndef g(): pass\n"
    assert spans("python", source) == {"f": "@cached\ndef f():\n    pass", "g": "def g(): pass"}
    source = "export const a = () => 1;\nconst b = 1, c = 2;\n"
    assert spans("typescript", source) == {
        "a": "export const a = () => 1;",
        "b": "b = 1",
        "c": "c = 2",
    }
    assert spans("dart", "int d() { return 1; }\n") == {"d": "int d() { return 1; }"}
    source = "use a; // tail\n\n// Loose\n\n/// Doc\n#[inline]\nfn b() {} // tail\nfn c() {}\n"
    assert spans("rust", source) == {"b": "/// Doc\n#[inline]\nfn b() {}", "c": "fn c() {}"}


def test_markdown_sections():
    text = """intro
# Setup
## Credentials ##
```sh
# not a heading
```
## *Other*
Text
# Use
"""
    spans, found = parse(text.encode(), "markdown", "markdown")
    assert [s.name for s in found] == [
        "Setup",
        "Setup > Credentials",
        "Setup > *Other*",
        "Use",
    ]
    assert text[found[0].start : found[0].end].endswith("Text\n")
    assert b"".join(text.encode()[start:end] for start, end in spans).decode() == text


FUNCTION = "def function_{0}(value):\n" + "    value = compute(value)  # step\n" * 12 + "\n"
SOURCES = {
    "python": '"""Docs."""\nimport os\n\n' + "".join(map(FUNCTION.format, range(20))),
    "json": '{"a": [' + ",\n".join(f'{{"id": {i}}}' for i in range(500)) + "]}",
    "text without a grammar": "word " * 50 + "\n" + "line\n" * 900,
    "one long line": "x = [" + "1, " * 5000 + "]\n",
    "one long string": 'x = """' + "words in a string\n" * 400 + '"""\n',
    "broken": "def f(:\n  )(((\nclass {{{\n" * 60,
    "unicode": "# " + "é日本" * 400 + "\nname = 'ß'\n" * 80,
    "deeply nested": "x = " + "(" * 3000 + "1" + ")" * 3000 + "\n",
    "windows": "def f():\r\n    pass\r\n" * 80,
}


@pytest.mark.parametrize("name", SOURCES)
def test_pieces_hold_all_of_the_text_once(name):
    source = SOURCES[name].encode()
    spans, _ = parse(source, "python", "json" if name == "json" else "python")
    end = 0
    for start, stop in spans:
        assert end <= start < stop
        assert not source[end:start].strip()
        end = stop
    assert not source[end:].strip()
    lines = 1 + max(len(line) for line in source.split(b"\n"))
    assert max(stop - start for start, stop in spans) <= max(3000, lines)


def test_pieces_begin_with_definitions():
    spans, _ = parse(SOURCES["python"].encode(), "python", "python")
    pieces = [SOURCES["python"][start:end] for start, end in spans]
    assert pieces[0].startswith('"""Docs."""\nimport os\n\ndef function_0(')
    assert all(piece.startswith("def function_") for piece in pieces[1:])
    assert len(pieces) == 20


def test_many_sections_take_no_longer_each():
    start = time.process_time()
    assert len(parse(b"# Hi\n" * 50_000, "markdown", "markdown")[1]) == 50_000
    assert time.process_time() - start < 3


def test_small_functions_share_a_piece():
    source = "".join(f"def f{i}(): pass\n\n" for i in range(12))
    assert len(parse(source.encode(), "python", "python")[0]) == 1


# Sources in which each line has the name Foo, and the numbers of those where code uses it
MENTIONS = {
    "python": (
        'import Foo\nfrom x import (  # Foo\n    Foo)\n"""Foo\nFoo"""\n__all__ = ["Foo"]\n'
        'a = f"{Foo.b} c"\ndef f(a: Foo): pass\n@Foo.b\ndef g(): return "Foo", Foo\n',
        [7, 8, 9, 10],
    ),
    "typescript": (
        'import { Foo } from "x";\nexport { Foo };\nexport * as Foo from "x";\n'
        "export default Foo;\n// Foo\n/* é\n */ // Foo\nconst a = `Foo`, b = /Foo/;\n"
        "const a = `${Foo.a}`;\nexport class Bar extends Foo {}\nlet é = 'é', b = Foo;\n",
        [9, 10, 11],
    ),
    "javascript": (
        'const { Foo } = require("Foo");\nconst { Foo: a } =\n  await import("Foo");\n'
        'const { a: b = Foo } = c;\nfunction d() { const a = require("a"); Foo(a); }\n',
        [4, 5],
    ),
    "tsx": ("a = <b>Foo</b>;\na = <b c='Foo' />;\na = <Foo />;\n", [3]),
    "rust": (
        "use a::{\n    Foo, b::Foo};\npub use a::Foo;\n/// Foo\n/* Foo */\n"
        'println!("Foo");\n#[derive(Foo)]\nfn b() -> Vec<Foo> {}\nfn c() { vec![Foo] }\n',
        [7, 8, 9],
    ),
    "go": ('package Foo\nimport (\n\tFoo "x"\n)\nvar a = `Foo`\nvar a = Foo{}\n', [6]),
    "c": (
        '#include "Foo.h"\n/*\n * Foo\n */\nchar *a = "Foo";\n#define A(x) Foo(x)\nFoo a;\n',
        [6, 7],
    ),
    "java": ("package a.Foo;\nimport a.Foo;\n/** Foo */\nclass A extends Foo {}\n", [4]),
    "csharp": ("using Foo;\nclass A { void B() { using var a = new Foo(); } }\n", [2]),
    "ruby": ("# Foo\na = 'Foo'\nb = \"#{Foo}\"\nFoo.new :c\nd :Foo\n", [3, 4, 5]),
    "a language without a grammar": ("# Foo\nFoo()\n", [1, 2]),
}


@pytest.mark.parametrize("language", MENTIONS)
def test_where_a_name_is_used(language):
    source, expected = MENTIONS[language]
    lines = source.split("\n")
    code = Code(lines, language)
    used = [
        number
        for number, line in enumerate(lines, 1)
        if any(code.is_at(number, match.start()) for match in re.finditer("Foo", line))
    ]
    assert used == expected
