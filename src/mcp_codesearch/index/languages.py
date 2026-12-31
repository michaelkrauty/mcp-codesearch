"""Languages: their file names and grammars, and what counts as a definition in each."""

from __future__ import annotations

import re

_EXTENSIONS = {
    "ada": "ada adb ads",
    "astro": "astro",
    "bash": "sh bash zsh bats",
    "c": "c h",
    "clojure": "clj cljs cljc edn",
    "cmake": "cmake",
    "commonlisp": "lisp lsp cl",
    "cpp": "cpp cc cxx c++ hpp hh hxx h++ ipp inl tpp ino",
    "csharp": "cs csx",
    "css": "css",
    "cuda": "cu",
    "dart": "dart",
    "elisp": "el",
    "elixir": "ex exs",
    "erlang": "erl hrl",
    "fish": "fish",
    "fortran": "f f90 f95 f03 f08",
    "fsharp": "fs fsi fsx",
    "gdscript": "gd",
    "glsl": "glsl vert frag geom comp tesc tese rgen rchit rmiss rahit",
    "go": "go",
    "graphql": "graphql gql",
    "groovy": "groovy gradle",
    "haskell": "hs lhs",
    "hcl": "hcl tf tfvars",
    "hlsl": "hlsl hlsli fx",
    "html": "html htm",
    "ini": "ini cfg",
    "java": "java",
    "javascript": "js jsx mjs cjs",
    "json": "json jsonc",
    "julia": "jl",
    "kotlin": "kt kts",
    "latex": "tex",
    "lua": "lua",
    "make": "mk mak",
    "markdown": "md markdown mdx",
    "nim": "nim",
    "nix": "nix",
    "objc": "m mm",
    "ocaml": "ml mli",
    "pascal": "pas pp",
    "perl": "pl pm",
    "php": "php phtml",
    "powershell": "ps1 psm1",
    "prisma": "prisma",
    "proto": "proto",
    "python": "py pyi pyw ipynb",
    "qml": "qml",
    "r": "r",
    "racket": "rkt",
    "rst": "rst",
    "ruby": "rb rake gemspec",
    "rust": "rs",
    "scala": "scala sc sbt",
    "scheme": "scm ss",
    "scss": "scss",
    "solidity": "sol",
    "sql": "sql",
    "starlark": "bzl bazel star",
    "svelte": "svelte",
    "swift": "swift",
    "tcl": "tcl",
    "thrift": "thrift",
    "toml": "toml",
    "typescript": "ts tsx mts cts",
    "verilog": "v sv svh vh",
    "vhdl": "vhd vhdl",
    "vim": "vim",
    "vue": "vue",
    "wgsl": "wgsl",
    "xml": "xml xsd xsl",
    "yaml": "yaml yml",
    "zig": "zig zon",
}
EXTENSIONS = {f".{ext}": name for name, exts in _EXTENSIONS.items() for ext in exts.split()}

_FILENAMES = {
    "build": "starlark",
    "cmakelists.txt": "cmake",
    "dockerfile": "dockerfile",
    "gemfile": "ruby",
    "gnumakefile": "make",
    "jenkinsfile": "groovy",
    "makefile": "make",
    "rakefile": "ruby",
    "workspace": "starlark",
}

# Other names for a language, besides its file extensions.
ALIASES = {
    **{ext[1:]: language for ext, language in EXTENSIONS.items()},
    "c#": "csharp",
    "golang": "go",
    "objective-c": "objc",
    "shell": "bash",
    "terraform": "hcl",
}
NAMES = frozenset(_EXTENSIONS) | frozenset(_FILENAMES.values())

# Text about code, and data beside it. Both rank behind the code itself.
PROSE = frozenset("html latex markdown rst".split())
DATA = frozenset("css hcl ini json prisma scss toml xml yaml".split())

# A declaration in JavaScript that is an import
REQUIRE = re.compile(r"[^=]*=\s*(?:await\s+)?(?:require|import)\s*\(")
# Where a call needs no parentheses
BARE_CALLS = frozenset(
    "bash clojure commonlisp elisp elixir fish fsharp groovy haskell nix ocaml perl powershell "
    "racket ruby scala scheme tcl".split()
)


def language_of(path: str) -> str | None:
    """The language of a file, by its name alone."""
    name = path[path.rfind("/") + 1 :].lower()
    if name in _FILENAMES:
        return _FILENAMES[name]
    before, dot, extension = name.rpartition(".")
    return EXTENSIONS.get(dot + extension) if before.strip(".") else None


def grammar_of(path: str, language: str) -> str:
    """The grammar for a file. JSX syntax is an error in the one for plain TypeScript."""
    if path.lower().endswith(".tsx"):
        return "tsx"
    return {"qml": "qmljs"}.get(language, language)


_C = {
    "function": "function_definition",
    "struct": "struct_specifier union_specifier",
    "enum": "enum_specifier",
    "type": "type_definition",
    "macro": "preproc_function_def",
    "constant": "preproc_def",
}
_CPP = {
    **_C,
    "class": "class_specifier",
    "module": "namespace_definition",
    "type": "type_definition alias_declaration concept_definition",
}
_JAVASCRIPT = {
    "function": "function_declaration generator_function_declaration method_definition",
    "class": "class_declaration",
}
_TYPESCRIPT = {
    "function": f"{_JAVASCRIPT['function']} function_signature method_signature "
    "abstract_method_signature",
    "class": "class_declaration abstract_class_declaration",
    "interface": "interface_declaration",
    "type": "type_alias_declaration",
    "enum": "enum_declaration",
    "module": "internal_module module",
}

# The syntax nodes that define something, by kind of definition.
DEFINITIONS: dict[str, dict[str, str]] = {
    "bash": {"function": "function_definition"},
    "c": _C,
    "cpp": _CPP,
    "csharp": {
        "class": "class_declaration record_declaration",
        "interface": "interface_declaration",
        "struct": "struct_declaration",
        "enum": "enum_declaration",
        "type": "delegate_declaration",
        "function": "method_declaration local_function_statement constructor_declaration "
        "destructor_declaration operator_declaration conversion_operator_declaration",
        "property": "indexer_declaration property_declaration",
        "event": "event_declaration",
        "module": "namespace_declaration",
    },
    "cuda": _CPP,
    "dart": {
        "class": "class_definition mixin_declaration extension_declaration",
        "enum": "enum_declaration",
        "function": "function_signature getter_signature setter_signature constructor_signature",
        "type": "type_alias",
    },
    "erlang": {"function": "fun_decl", "struct": "record_decl"},
    "gdscript": {
        "class": "class_definition",
        "function": "function_definition constructor_definition",
        "enum": "enum_definition",
    },
    "glsl": _C,
    "go": {
        "function": "function_declaration method_declaration",
        "type": "type_spec type_alias",
    },
    "graphql": {
        "type": "object_type_definition input_object_type_definition union_type_definition "
        "scalar_type_definition",
        "interface": "interface_type_definition",
        "enum": "enum_type_definition",
    },
    "haskell": {"type": "data_type newtype type_synomym", "interface": "class"},
    "hlsl": _CPP,
    "java": {
        "class": "class_declaration record_declaration",
        "interface": "interface_declaration annotation_type_declaration",
        "enum": "enum_declaration",
        "function": "method_declaration constructor_declaration compact_constructor_declaration",
    },
    "javascript": _JAVASCRIPT,
    "julia": {
        "function": "function_definition macro_definition",
        "struct": "struct_definition abstract_definition",
        "module": "module_definition",
    },
    "kotlin": {
        "class": "class_declaration object_declaration",
        "function": "function_declaration",
        "type": "type_alias",
    },
    "lua": {"function": "function_declaration"},
    "objc": {
        **_C,
        "class": "class_interface class_implementation",
        "interface": "protocol_declaration",
        "function": "function_definition method_definition",
    },
    "ocaml": {
        "function": "let_binding",
        "type": "type_binding",
        "module": "module_binding",
        "class": "class_binding",
    },
    "perl": {
        "function": "subroutine_declaration_statement method_declaration_statement",
        "class": "class_statement package_statement",
    },
    "php": {
        "function": "function_definition method_declaration",
        "class": "class_declaration",
        "interface": "interface_declaration trait_declaration",
        "enum": "enum_declaration",
    },
    "powershell": {
        "function": "function_statement class_method_definition",
        "class": "class_statement",
    },
    "proto": {"class": "message", "enum": "enum", "interface": "service", "function": "rpc"},
    "python": {
        "function": "function_definition",
        "class": "class_definition",
        "type": "type_alias_statement",
    },
    "r": {},
    "ruby": {"function": "method singleton_method", "class": "class", "module": "module"},
    "rust": {
        "function": "function_item function_signature_item",
        "struct": "struct_item union_item",
        "enum": "enum_item",
        "interface": "trait_item",
        "impl": "impl_item",
        "module": "mod_item",
        "type": "type_item",
        "macro": "macro_definition",
        "constant": "const_item static_item",
    },
    "scala": {
        "function": "function_definition function_declaration",
        "class": "class_definition object_definition",
        "interface": "trait_definition",
        "enum": "enum_definition",
        "type": "type_definition",
    },
    "solidity": {
        "class": "contract_declaration library_declaration",
        "interface": "interface_declaration",
        "struct": "struct_declaration",
        "enum": "enum_declaration",
        "function": "function_definition modifier_definition",
        "event": "event_definition error_declaration",
    },
    "sql": {
        "class": "create_table create_view create_materialized_view",
        "type": "create_type",
        "function": "create_function create_trigger",
    },
    "swift": {
        "function": "function_declaration init_declaration protocol_function_declaration",
        "class": "class_declaration",
        "interface": "protocol_declaration",
        "type": "typealias_declaration",
    },
    "tsx": _TYPESCRIPT,
    "typescript": _TYPESCRIPT,
    "wgsl": {
        "function": "function_declaration",
        "struct": "struct_declaration",
        "constant": "global_constant_declaration global_variable_declaration",
        "type": "type_alias_declaration",
    },
    "zig": {},
}

# Definitions that only their place in the tree tells from other nodes of their type. A
# pattern that does not fit the installed version of a grammar is left out.
_FUNCTION_VALUE = "[(arrow_function) (function_expression)]"
_JAVASCRIPT_PATTERNS = (
    f"(variable_declarator value: {_FUNCTION_VALUE}) @function",
    f"(assignment_expression left: (member_expression) right: {_FUNCTION_VALUE}) @function",
    "(program (lexical_declaration (variable_declarator) @constant))",
    "(program (export_statement (lexical_declaration (variable_declarator) @constant)))",
)
_TYPESCRIPT_PATTERNS = (
    *_JAVASCRIPT_PATTERNS,
    "(public_field_definition value: (arrow_function)) @function",
)
PATTERNS: dict[str, tuple[str, ...]] = {
    "csharp": ("(event_field_declaration (variable_declaration (variable_declarator) @event))",),
    "go": (
        "(source_file (const_declaration (const_spec) @constant))",
        "(source_file (var_declaration (var_spec) @constant))",
        "(source_file (var_declaration (var_spec_list (var_spec) @constant)))",
    ),
    "haskell": tuple(
        f"({parent} [(function) (bind)] @function)"
        for parent in ("declarations", "class_declarations", "instance_declarations")
    ),
    "javascript": (
        *_JAVASCRIPT_PATTERNS,
        "(field_definition value: (arrow_function)) @function",
    ),
    "julia": ("(assignment . (call_expression)) @function",),
    "lua": (
        "(assignment_statement (variable_list) "
        "(expression_list value: (function_definition))) @function",
    ),
    "python": (
        "(module (assignment left: (identifier)) @constant)",
        "(module (expression_statement (assignment left: (identifier)) @constant))",
    ),
    "r": ("(binary_operator lhs: (identifier) rhs: (function_definition)) @function",),
    "tsx": _TYPESCRIPT_PATTERNS,
    "typescript": _TYPESCRIPT_PATTERNS,
    "zig": (
        "(Decl (FnProto)) @function",
        "(Decl (VarDecl (ErrorUnionExpr (SuffixExpr (ContainerDecl))))) @struct",
    ),
}
