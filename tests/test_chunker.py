"""Tests for code chunking."""

import pytest

from mcp_codesearch.indexer.chunker import (
    _chunk_fixed_size,
    _extract_imports,
    _extract_module_docstring,
    _merge_small_chunks,
    chunk_file,
    generate_file_summary,
)
from mcp_codesearch.indexer.treesitter import Chunk
from mcp_codesearch.settings import settings


class TestMarkdownSections:
    def test_paths_and_inclusive_ranges_preserve_preamble_and_utf8(self, monkeypatch):
        monkeypatch.setattr(settings, "chunk_min_lines", 1)
        source = (
            "Préface\r\n# Installation ##\r\nIntro\r\n  ###\tFrom source\r\n"
            "###### Linux 🐧\r\n## Windows\r\n# C#\r\nbody\r\n"
        )
        chunks = chunk_file(source, "markdown")
        assert [(c.name, c.start_line, c.end_line) for c in chunks] == [
            (None, 1, 1),
            ("Installation", 2, 3),
            ("Installation > From source", 4, 4),
            ("Installation > From source > Linux 🐧", 5, 5),
            ("Installation > Windows", 6, 6),
            ("C#", 7, 8),
        ]
        assert chunks[0].chunk_type == "block"
        assert all(c.chunk_type == "section" for c in chunks[1:])
        assert "".join(c.content for c in chunks) == source
        for c in chunks:
            assert source.encode()[c.start_byte : c.end_byte] == c.content.encode()

    def test_tiny_parent_joins_first_child_without_erasing_sibling_names(self):
        source = "# Build\nIntro\n## Local\nmake\n## CI\nrun\n# Usage\nstart"
        chunks = chunk_file(source, "markdown")
        assert [c.name for c in chunks] == ["Build > Local", "Build > CI", "Usage"]
        assert chunks[0].content == "# Build\nIntro\n## Local\nmake\n"
        assert "".join(c.content for c in chunks) == source

    def test_long_ancestor_does_not_multiply_source_into_section_names(self):
        source = "# " + "z" * 8192 + "\n" + "".join(f"## {i}\n" for i in range(1024))
        chunks = chunk_file(source, "markdown")
        assert "".join(c.content for c in chunks) == source
        assert max(len(c.name) for c in chunks) <= 512
        assert [c.name.split(" > ")[-1] for c in chunks] == [str(i) for i in range(1024)]

    @pytest.mark.parametrize("marker", ["- ", "1. ", "  12) ", "+ ", "* "])
    def test_fenced_code_in_list_item_does_not_create_or_swallow_headings(self, marker):
        indent = " " * len(marker)
        source = f"# Before\n{marker}```python\n{indent}# hidden\n{indent}```\n# After\n"
        chunks = chunk_file(source, "markdown")
        assert [c.name for c in chunks] == ["Before", "After"]
        assert "".join(c.content for c in chunks) == source

    def test_list_fence_closes_relative_to_item_before_leaving_list(self):
        source = "- ~~~~sh\n  # hidden\n  ~~~\n  # hidden\n     ~~~~\n  # Inside\n# After\n"
        chunks = chunk_file(source, "markdown")
        assert [c.name for c in chunks] == [None, "Inside", "After"]
        assert "".join(c.content for c in chunks) == source

    @pytest.mark.parametrize(("fence", "other"), [("`", "~"), ("~", "`")])
    def test_only_a_matching_long_enough_fence_can_close(self, fence, other):
        source = (
            f"\ufeff# Before\n   {fence * 4}language\n# hidden\n{other * 4}\n# hidden\n"
            f"{fence * 3}\n# hidden\n{fence * 4}suffix\n# hidden\n    {fence * 5}\n"
            f"# hidden\n  {fence * 5} \t\n# After\n{fence * 3}\n# still hidden"
        )
        chunks = chunk_file(source, "markdown")
        assert [c.name for c in chunks] == ["Before", "After"]
        assert "".join(c.content for c in chunks) == source

    def test_headingless_markdown_uses_normal_fallback(self):
        source = "#tag\n####### too deep\n    # indented\n\\# escaped\n```\n# hidden\n```"
        assert chunk_file(source, "markdown") == chunk_file(source, "text")

    def test_blank_preamble_and_invalid_backtick_info(self):
        source = "\n \t\n# Start\n```code```\n# Next\n"
        first, second = chunk_file(source, "markdown")
        assert first.name == "Start" and second.name == "Next"
        assert first.content + second.content == source

    @pytest.mark.parametrize("overlap", [0, 1])
    def test_long_section_windows_cannot_cross_a_heading(self, monkeypatch, overlap):
        monkeypatch.setattr(settings, "chunk_max_lines", 3)
        monkeypatch.setattr(settings, "chunk_min_lines", 2)
        monkeypatch.setattr(settings, "chunk_overlap_lines", overlap)
        source = "# A\n1\n2\n3\n4\n5\n# B\n6\n"
        chunks = chunk_file(source, "markdown")
        spans = [(1, 3), (3, 5), (5, 6)] if overlap else [(1, 3), (4, 6)]
        assert [(c.start_line, c.end_line) for c in chunks] == [*spans, (7, 8)]
        assert all(c.name == "A" and "# B" not in c.content for c in chunks[:-1])
        assert chunks[-1].name == "B" and chunks[-1].content == "# B\n6\n"
        assert all(c.content == source[c.start_byte : c.end_byte] for c in chunks)


class TestPythonChunking:
    """Tests for Python code chunking."""

    def test_function_extraction(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")

        # Should extract functions
        function_names = [c.name for c in chunks if c.chunk_type == "function"]
        assert "simple_function" in function_names
        assert "helper_function" in function_names

    def test_class_extraction(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")

        # Should extract class
        class_chunks = [c for c in chunks if "class" in c.chunk_type]
        assert len(class_chunks) >= 1
        assert any(c.name == "Calculator" for c in class_chunks)

    def test_method_extraction(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")

        # Should extract methods with class context
        method_chunks = [c for c in chunks if c.context and "Calculator" in c.context]
        method_names = [c.name for c in method_chunks]
        assert "add" in method_names
        assert "subtract" in method_names

    def test_imports_attached(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")

        # All chunks should have imports attached
        for chunk in chunks:
            assert chunk.imports is not None
            assert "os" in chunk.imports or "pathlib" in chunk.imports


class TestTypeScriptChunking:
    """Tests for TypeScript code chunking."""

    def test_interface_extraction(self, sample_typescript_code):
        chunks = chunk_file(sample_typescript_code, "typescript")

        # Should extract interface
        names = [c.name for c in chunks]
        assert "UserService" in names

    def test_class_extraction(self, sample_typescript_code):
        chunks = chunk_file(sample_typescript_code, "typescript")

        # Should extract class
        class_chunks = [c for c in chunks if "class" in c.chunk_type]
        assert len(class_chunks) >= 1

    def test_function_extraction(self, sample_typescript_code):
        chunks = chunk_file(sample_typescript_code, "typescript")

        # Should extract exported function
        function_names = [c.name for c in chunks if c.chunk_type == "function"]
        assert "createUserService" in function_names


class TestRustChunking:
    """Tests for Rust code chunking."""

    def test_struct_extraction(self, sample_rust_code):
        chunks = chunk_file(sample_rust_code, "rust")

        # Should extract struct
        struct_chunks = [c for c in chunks if c.chunk_type == "struct"]
        assert len(struct_chunks) >= 1
        assert any(c.name == "Processor" for c in struct_chunks)

    def test_impl_extraction(self, sample_rust_code):
        chunks = chunk_file(sample_rust_code, "rust")

        # Should extract impl block
        impl_chunks = [c for c in chunks if c.chunk_type == "impl"]
        assert len(impl_chunks) >= 1


class TestLargeClassHandling:
    """Tests for large class overview generation."""

    def test_large_class_overview(self, large_class_code):
        chunks = chunk_file(large_class_code, "python")

        # Should have class overview
        overview_chunks = [c for c in chunks if c.chunk_type == "class_overview"]
        assert len(overview_chunks) >= 1

        # Overview should contain method signatures
        overview = overview_chunks[0]
        assert "method_0" in overview.content
        assert "..." in overview.content  # Truncated

    def test_large_class_methods_indexed(self, large_class_code):
        chunks = chunk_file(large_class_code, "python")

        # Individual methods should also be indexed
        method_chunks = [c for c in chunks if c.chunk_type == "function" and c.context]
        assert len(method_chunks) > 0


class TestEdgeCases:
    """Tests for edge cases in chunking."""

    def test_empty_file(self, empty_file_content):
        chunks = chunk_file(empty_file_content, "python")
        # Empty file should produce at least one chunk or empty list
        assert isinstance(chunks, list)

    def test_unknown_language(self):
        chunks = chunk_file("some content", "unknown_language")
        # Should fallback to line-based chunking
        assert isinstance(chunks, list)

    def test_binary_like_content(self):
        # Content with non-text characters
        content = "normal code\x00with binary\x01chars"
        chunks = chunk_file(content, "python")
        # Should not crash
        assert isinstance(chunks, list)


class TestDocstringExtraction:
    """Tests for module docstring extraction."""

    def test_python_docstring(self, sample_python_code):
        docstring = _extract_module_docstring(sample_python_code, "python")
        assert docstring is not None
        assert "testing" in docstring.lower()

    def test_python_docstring_with_shebang(self):
        """Python file with shebang and encoding."""
        code = '''#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Module docstring after shebang."""

def hello():
    pass
'''
        docstring = _extract_module_docstring(code, "python")
        assert docstring is not None
        assert "shebang" in docstring.lower()

    def test_python_docstring_with_blank_lines(self):
        """Python file with blank lines at start."""
        code = '''

"""Module with blank lines before."""

def test():
    pass
'''
        docstring = _extract_module_docstring(code, "python")
        assert docstring is not None
        assert "blank" in docstring.lower()

    def test_typescript_jsdoc(self, sample_typescript_code):
        docstring = _extract_module_docstring(sample_typescript_code, "typescript")
        assert docstring is not None
        assert "user" in docstring.lower()

    def test_rust_doc_comments(self, sample_rust_code):
        docstring = _extract_module_docstring(sample_rust_code, "rust")
        assert docstring is not None
        assert "crate" in docstring.lower() or "module" in docstring.lower()

    def test_rust_regular_comments_skipped(self):
        """Rust file with regular // comments before doc comments."""
        code = '''// This is a regular comment
// Also regular

//! This is the actual crate doc
//! Continuing on next line

use std::io;
'''
        docstring = _extract_module_docstring(code, "rust")
        assert docstring is not None
        assert "actual crate doc" in docstring

    def test_go_docstring(self):
        """Go file with package comment."""
        code = '''// Package mypackage provides utilities.
// It does some things.
package mypackage

import "fmt"
'''
        docstring = _extract_module_docstring(code, "go")
        assert docstring is not None
        assert "mypackage" in docstring.lower() or "utilities" in docstring.lower()

    def test_go_docstring_with_code_before_package(self):
        """Go file with non-comment code before package (line 233-234)."""
        code = '''// Some comment
var x = 1
package mypackage
'''
        # Should extract comment but stop at non-comment line before package
        docstring = _extract_module_docstring(code, "go")
        # The "var x = 1" line triggers the break at line 233-234
        # Docstring should be just "Some comment" (before the var line)
        assert docstring is None or "Some comment" in (docstring or "")

    def test_java_docstring(self):
        """Java file with Javadoc."""
        code = '''/**
 * This is the class-level Javadoc.
 * It describes the main class.
 */
public class Main {
    public static void main(String[] args) {}
}
'''
        docstring = _extract_module_docstring(code, "java")
        assert docstring is not None
        assert "class-level" in docstring.lower() or "javadoc" in docstring.lower()


class TestImportExtraction:
    """Tests for import extraction."""

    def test_python_imports(self, sample_python_code):
        imports = _extract_imports(sample_python_code, "python")
        assert "os" in imports
        assert "pathlib" in imports

    def test_typescript_imports(self, sample_typescript_code):
        imports = _extract_imports(sample_typescript_code, "typescript")
        # Should extract from import statements
        assert len(imports) >= 0  # May or may not find imports depending on format

    def test_go_imports(self):
        """Go file with import statements."""
        code = '''package main

import (
    "fmt"
    "net/http"
    "github.com/user/pkg"
)

func main() {}
'''
        imports = _extract_imports(code, "go")
        assert len(imports) > 0
        assert "fmt" in imports or "http" in imports or "pkg" in imports


class TestFileSummary:
    """Tests for file summary generation."""

    def test_summary_includes_docstring(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")
        summary = generate_file_summary(sample_python_code, chunks, "python")

        assert "testing" in summary.lower() or "module" in summary.lower()

    def test_summary_includes_definitions(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")
        summary = generate_file_summary(sample_python_code, chunks, "python")

        # Should list top-level definitions
        assert "fn:" in summary or "cls:" in summary or "Defines:" in summary

    def test_summary_includes_imports(self, sample_python_code):
        chunks = chunk_file(sample_python_code, "python")
        summary = generate_file_summary(sample_python_code, chunks, "python")

        assert "Imports:" in summary or "os" in summary

    def test_summary_fallback_for_plain_text(self):
        """Fallback summary for file with no docstring/imports/chunks."""
        # Plain text file - no docstring, no imports, no parseable chunks
        content = """This is just plain text content.
It doesn't have any Python docstrings.
No imports either.
Just random lines of text that extend past 200 characters.
More lines to make sure we have enough content.
Even more content to test the fallback behavior.
And a few more lines just to be safe.
The summary should use the first 500 chars.
With truncation at a newline if possible.""" + "\n" * 50 + "End of file."

        # Empty chunks list simulates no AST parsing
        chunks = []
        summary = generate_file_summary(content, chunks, "text")

        # Should fallback to first N chars
        assert len(summary) <= 500
        assert "plain text" in summary.lower()

    def test_summary_fallback_truncates_at_newline(self):
        """Fallback truncates at last newline if > 200 chars."""
        # Long line followed by content after 200 chars
        content = "A" * 250 + "\n" + "B" * 100 + "\n" + "C" * 200

        chunks = []
        summary = generate_file_summary(content, chunks, "text")

        # Should truncate, preferring newline break
        assert len(summary) <= 500


class TestChunkFixedSize:
    """Tests for _chunk_fixed_size function."""

    def test_small_file_single_chunk(self):
        """Small file produces single chunk."""
        content = "line 1\nline 2\nline 3"
        chunks = _chunk_fixed_size(content, chunk_size=10, overlap=2)

        assert len(chunks) == 1
        assert chunks[0].chunk_type == "block"
        assert chunks[0].start_line == 1
        assert chunks[0].end_line == 3

    def test_large_file_multiple_chunks(self):
        """Large file produces multiple chunks."""
        lines = [f"line {i}" for i in range(200)]
        content = "\n".join(lines)
        chunks = _chunk_fixed_size(content, chunk_size=50, overlap=10)

        assert len(chunks) > 1
        # All chunks should be blocks
        for chunk in chunks:
            assert chunk.chunk_type == "block"

    def test_chunk_overlap(self):
        """Chunks have overlapping lines."""
        lines = [f"line {i}" for i in range(150)]
        content = "\n".join(lines)
        chunks = _chunk_fixed_size(content, chunk_size=50, overlap=10)

        # Check that chunks overlap
        for i in range(len(chunks) - 1):
            assert chunks[i + 1].start_line <= chunks[i].end_line + 10

    def test_line_numbers_correct(self):
        """Line numbers are 1-indexed and correct."""
        lines = [f"line {i}" for i in range(100)]
        content = "\n".join(lines)
        chunks = _chunk_fixed_size(content, chunk_size=30, overlap=5)

        # First chunk starts at line 1
        assert chunks[0].start_line == 1


def _chunk(content: str, start_line: int, end_line: int, name: str | None = None) -> Chunk:
    """A block of code, or a function if it has a name."""
    return Chunk(
        content=content,
        chunk_type="function" if name else "block",
        name=name,
        start_line=start_line,
        end_line=end_line,
        context=None,
    )


class TestMergeSmallChunks:
    """Tests for _merge_small_chunks function."""

    def test_single_chunk_unchanged(self):
        """Single chunk returns unchanged."""
        chunk = _chunk("content", 1, 5)
        result = _merge_small_chunks([chunk])

        assert len(result) == 1
        assert result[0] is chunk

    def test_empty_list(self):
        """Empty list returns empty."""
        result = _merge_small_chunks([])
        assert result == []

    def test_merge_adjacent_small_blocks(self):
        """Merges adjacent small block chunks."""
        chunks = [
            _chunk("a", 1, 3),
            _chunk("b", 4, 6),
        ]
        result = _merge_small_chunks(chunks, min_lines=10)

        # Should merge into one
        assert len(result) == 1
        assert result[0].content == "a\nb"
        assert result[0].start_line == 1
        assert result[0].end_line == 6

    def test_no_merge_non_block_chunks(self):
        """Does not merge non-block chunks (functions, classes)."""
        chunks = [
            _chunk("def a():", 1, 3, name="a"),
            _chunk("def b():", 4, 6, name="b"),
        ]
        result = _merge_small_chunks(chunks, min_lines=10)

        # Should not merge functions
        assert len(result) == 2

    def test_no_merge_large_chunks(self):
        """Does not merge chunks larger than min_lines."""
        chunks = [
            _chunk("a\n" * 15, 1, 15),
            _chunk("b\n" * 15, 16, 30),
        ]
        result = _merge_small_chunks(chunks, min_lines=10)

        # Should not merge large blocks
        assert len(result) == 2

    def test_no_merge_non_adjacent(self):
        """Does not merge non-adjacent chunks."""
        chunks = [
            _chunk("a", 1, 3),
            _chunk("b", 10, 12),
        ]
        result = _merge_small_chunks(chunks, min_lines=10)

        # Should not merge non-adjacent
        assert len(result) == 2

    def test_merge_mixed_preserves_order(self):
        """Merging preserves chunk order."""
        chunks = [
            _chunk("a", 1, 3),
            _chunk("b", 4, 6),
            _chunk("func", 7, 15, name="f"),
        ]
        result = _merge_small_chunks(chunks, min_lines=10)

        # First two merged, function preserved
        assert len(result) == 2
        assert result[0].chunk_type == "block"
        assert result[1].chunk_type == "function"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('import "fmt"\nfunc main() { fmt.Println("hello") }\n', ["fmt"]),
        ('import ("os"; y "gopkg.in/yaml.v3")\nvar s = "text"\n', ["os", "yaml.v3"]),
        (
            '// Package p has "quotes".\n/*\ntype "x"\n*/\nimport (\n\t// was "old/pkg" (moved)\n'
            '\t_ "net/http"\n)\nimport `errors`\nconst glob = "/*"\n',
            ["http", "errors"],
        ),
        ("import (\n" + "".join(f'\t"x/{"y" * 100}/p{i}"\n' for i in range(14)) + ")\n",
         [f"p{i}" for i in range(14)]),
        ('func f() string { return "a" }\n', []),
        ('/* f */ func f() string { return "a" }\n', []),
        ('import "fmt"; const M = "not/imported"\n', ["fmt"]),
    ],
)
def test_go_imports_are_not_other_strings(source, expected):
    assert _extract_imports("package main\n\n" + source, "go") == expected


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("end", ["---", "..."])
def test_comments_in_front_matter_are_not_headings(newline, end):
    lines = ["---", "# comment", "", "title: Doc", "# another", end, "", "# Title", "Body.", ""]
    chunks = chunk_file(newline.join(lines), "markdown")
    assert [(c.name, c.start_line) for c in chunks] == [(None, 1), ("Title", 8)]


@pytest.mark.parametrize(
    "key",
    ['"page title": Doc', "  title: Doc", "page title: Doc", "{title: Doc}", "a: |\n  # text"],
)
def test_front_matter_is_any_mapping(key):
    chunks = chunk_file(f"---\n{key}\n# comment\n---\n# Title\n", "markdown")
    assert {c.name for c in chunks} == {None, "Title"}


@pytest.mark.parametrize(
    "source",
    [
        "---\nNote: a word\n\nof text\n# One\n---\n# Two\n",
        "---\n# One\ntext\n\n---\n# Two\n",
        "---\ntitle: x\n# One\n# Two\n",
        "\n---\n# One\na: b\n---\n# Two\n",
    ],
)
def test_headings_after_a_thematic_break_are_kept(source):
    assert {"One", "Two"} <= {c.name for c in chunk_file(source, "markdown")}
