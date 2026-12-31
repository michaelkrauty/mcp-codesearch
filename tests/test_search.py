"""What searches find, and in which order."""

from __future__ import annotations

import json
import time

import pytest

from mcp_codesearch import ops
from mcp_codesearch.errors import CodesearchError
from mcp_codesearch.search.rank import importance, is_test, names_in
from mcp_codesearch.search.syntax import Query, parse, path_filter

POOL = """class WorkerPool:
    \"\"\"Runs jobs in threads.\"\"\"

    def reset(self):
        self.jobs.clear()

    def shutdown(self, timeout):
        for thread in self.threads:
            thread.join(timeout)


class Connection:
    def reset(self):
        self.socket.close()


def reset_all(pools):
    for pool in pools:
        pool.reset()
"""
CLIENT = '''def fetch(url):
    """Retry a failed request with exponential backoff."""
    for attempt in range(5):
        try:
            return http.get(url)
        except ConnectionError as error:
            print("connection refused", error)
            time.sleep(2 ** attempt)
'''


@pytest.fixture
def project(code):
    code.write("src/pool.py", POOL)
    code.write("src/client.py", CLIENT)
    code.write("tests/test_client.py", "def test_retry():\n    assert fetch('retry backoff')\n")
    code.write("docs/setup.md", "# Setup\n\n## Retry\n\nRequests retry with backoff.\n")
    code.write("web/view.ts", "export function resetView(): void { view.reset() }\n")
    return code


# --------------------------------------------------------------------------- #
# Syntax
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("retry with backoff", Query("retry with backoff")),
        ("fn:reset class:Pool", Query(function="reset", type="Pool")),
        ("DEF:x struct:Y", Query(function="x", type="Y")),
        ('"exact phrase" path:src', Query(phrases=("exact phrase",), path="src")),
        ('"one" "two words"', Query(phrases=("one", "two words"))),
        ('"say \\"hi\\""', Query(phrases=('say "hi"',))),
        ('where is "a b" sent', Query("where is sent", phrases=("a b",))),
        ('a -path:x -path:"y z" file:*.py', Query("a", file="*.py", excluded=("x", "y z"))),
        ('fn:"operator =="', Query(function="operator ==")),
        ("scope:test a", Query("a", scope="test")),
        ("scope:Struct a", Query("a", scope="class")),
        # Code that only looks like syntax
        ("std::path::Path class::x", Query("std::path::Path class::x")),
        ("http://x.y scope:all fn: x", Query("http://x.y scope:all fn: x")),
        ('"unclosed', Query('"unclosed')),
        ('"" a " "', Query("a")),
        ("", Query()),
    ],
)
def test_syntax(text, expected):
    assert parse(text) == expected


@pytest.mark.parametrize(
    ("query", "part", "admitted"),
    [
        ("path:src", "", ["src/a.py", "src/app/b.py", "lib/mysrc/c.py", "srcs/a.go"]),
        ("path:src/", "", ["src/a.py", "src/app/b.py"]),
        ("path:/src/ap", "", ["src/app/b.py"]),
        ("path:c.py", "", ["lib/mysrc/c.py"]),
        ("-path:app -path:lib", "", ["src/a.py", "srcs/a.go"]),
        ("-path:src/", "", ["lib/mysrc/c.py", "srcs/a.go"]),
        ("file:A.*", "", ["src/a.py", "srcs/a.go"]),
        ("", "src", ["src/a.py", "src/app/b.py"]),
        ("file:b.py", "src/app/b.py", ["src/app/b.py"]),
    ],
)
def test_filters_for_paths(query, part, admitted):
    admits = path_filter(parse(query), [part])
    paths = ["src/a.py", "src/app/b.py", "lib/mysrc/c.py", "srcs/a.go"]
    assert [path for path in paths if admits(path)] == admitted


# --------------------------------------------------------------------------- #
# Descriptions and names
# --------------------------------------------------------------------------- #


def test_code_comes_before_tests_and_documentation(project):
    assert project.find("retry with backoff")[0] == "src/client.py:1"
    assert project.find("test retry with backoff")[0] == "tests/test_client.py:1"
    assert project.find("retry backoff file:*.md") == ["docs/setup.md:1"]


def test_a_definition_comes_before_its_uses(project):
    project.write("src/a.py", "WorkerPool, WorkerPool, WorkerPool\n" * 5)
    assert project.find("WorkerPool")[0] == "src/pool.py:1"
    assert project.find("how does WorkerPool start")[0] == "src/pool.py:1"


@pytest.mark.parametrize(
    ("query", "names", "strength"),
    [
        ("WorkerPool", ["WorkerPool"], 1),
        ("worker_pool", ["worker_pool"], 1),
        ("Foo::Bar", ["Bar"], 1),
        ("foo.bar", ["bar"], 1),
        ("pool", [], 0.5),
        ("where is parseConfig used by HttpClient", ["parseConfig", "HttpClient"], 0.5),
        ("the HTTP Server", [], 0.5),
    ],
)
def test_names_in_queries(query, names, strength):
    assert names_in(query) == (names, strength)


def test_words_that_the_code_does_not_have(project):
    project.write(
        "src/files.py", "def remove(path):\n    os.unlink(path)\n    shutil.rmtree(path)\n"
    )
    assert "src/files.py:1" in project.find("delete a directory")
    result = ops.search("chocolate cake")
    assert result.hits == [] and result.notes == ["nothing found"]


def test_one_file_does_not_take_all_places(code):
    for i in range(4):
        code.write(
            f"part{i}.py", "def parse_header(line):\n    return line\n" * (40 if i == 0 else 1)
        )
    assert {place.partition(":")[0] for place in code.find("parse header", limit=4)} == {
        "part0.py",
        "part1.py",
        "part2.py",
        "part3.py",
    }


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/latest.py", 1),
        ("src/test_latest.py", 0.3),
        ("src/latestTest.java", 0.3),
        ("pkg/client.spec.ts", 0.3),
        ("spec/client.rb", 0.3),
        ("contest/winner.go", 1),
        ("vendor/lib.go", 0.3),
        ("pkg/__init__.py", 0.5),
        ("README.md", 0.5),
        ("api/service_pb2.py", 0.3),
        ("types/index.d.ts", 0.7),
    ],
)
def test_importance(path, expected):
    assert importance(path, is_test(path)) == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# Exact searches
# --------------------------------------------------------------------------- #


def test_definitions_by_name(project):
    found = ops.search("fn:reset")
    assert [(hit.name, hit.kind, hit.first, hit.last) for hit in found.hits] == [
        ("WorkerPool.reset", "function", 4, 5),
        ("Connection.reset", "function", 13, 14),
        ("reset_all", "function", 17, 19),
        ("resetView", "function", 1, 1),
    ]
    assert found.hits[0].text == "    def reset(self):\n        self.jobs.clear()"
    names = {
        "fn:RESET class:pool": ["WorkerPool.reset"],
        "fn:Connection.reset": ["Connection.reset"],
        "class:pool": ["WorkerPool"],
        "class:pool path:web": [],
        "fn:reset file:*.ts": ["resetView"],
    }
    for query, expected in names.items():
        assert [hit.name for hit in ops.search(query).hits] == expected


def test_a_name_and_a_description(project):
    found = ops.search("fn:reset close the socket")
    assert [hit.name for hit in found.hits][0] == "Connection.reset"
    assert len(found.hits) == 4
    found = ops.search('class:pool "threads"')
    assert [hit.name for hit in found.hits] == ["WorkerPool"]
    assert ops.search('class:pool "sockets"').hits == []


def test_phrases(project):
    assert project.find('"connection refused"') == ["src/client.py:1"]
    assert project.find('"Connection refused"') == []  # capital letters matter if there are any
    assert project.find('"onnectionErr"') == ["src/client.py:1"]
    assert project.find('"retry" "backoff"') == [
        "src/client.py:1",
        "docs/setup.md:1",
        "tests/test_client.py:1",
    ]
    assert project.find('"retry" -path:tests -path:docs') == ["src/client.py:1"]
    assert project.find('"**"') == project.find("**") == ["src/client.py:1"]
    assert project.find('"backoff.\\"\\"\\"\n    for"') == ["src/client.py:1"]


def test_phrases_with_other_letters(code):
    code.write("a.py", "print('Café')  # GRÜN\n")
    code.write("b.py", b"print('gr\xfcn')\nprint('gr\xc3\xbcn')\n")
    code.write("d.py", "x = '300 \u212a, H\u0130'\n")
    cell = {"cell_type": "code", "source": ["print('grün',\n", '      "blau")']}
    code.write("c.ipynb", json.dumps({"cells": [cell], "nbformat": 4}))
    for query, found in {
        '"café"': ["a.py"],
        '"Café"': ["a.py"],
        '"GRÜN"': ["a.py"],
        '"grün"': ["a.py", "b.py", "c.ipynb"],
        '"300 k, hi"': ["d.py"],
        '"print(\'grün\',\n      \\"blau\\")"': ["c.ipynb"],
    }.items():
        assert sorted(hit.path for hit in ops.search(query).hits) == found


def test_a_phrase_in_other_text_comes_first(project):
    project.write(
        "src/other.py", "def handle(refused, connection):\n    where(connection, refused)\n"
    )
    found = project.find('where is "connection refused" handled')
    assert found[0] == "src/client.py:1" and "src/other.py:1" in found
    found = ops.search('fn:e "connection refused" where')
    assert found.hits[0].name == "fetch" and len(found.hits) > 1
    assert project.find('"connection refused" =>') == []  # both have to be there


def test_exact_searches_find_everything(code):
    for i in range(120):
        code.write(f"f{i}.py", f"def zanzibar_{i}():\n    print('Zanzibar')\n")
    for query in ('"Zanzibar"', "fn:zanzibar"):
        found = ops.search(query, limit=200)
        assert len(found.hits) == 120 and not found.more
    assert len(ops.references("Zanzibar", limit=200).hits) == 120
    assert ops.search('"Zanzibar"', limit=119).more
    assert len(ops.search("zanzibar", limit=100).hits) == 100


def test_one_file_does_not_hide_others(code):
    code.write("a.py", "".join(f"def f{i}(): zebra(zebra, zebra, zebra)\n" for i in range(9000)))
    code.write("b.py", "x = 1\n" * 50 + "zebra()\n")
    code.write("c.py", "y = 1\n" * 50 + "zebra()\n")
    found = ops.search("zebra", per_file=True, limit=3)
    assert {hit.path for hit in found.hits} == {"a.py", "b.py", "c.py"}
    assert ops.search("zebra", limit=5).more


def test_definitions_on_one_line(code):
    code.write("a.c", "void foo1() {} void foo2() {} void foo3() {}\nvoid foo4() {}\n")
    assert [hit.name for hit in ops.search("fn:foo", limit=3).hits] == ["foo1", "foo2", "foo3"]


def test_names_within_names(code):
    source = "class {0}:\n    class Inner:\n        def reset(self): pass\n"
    code.write("outer.py", source.format("Outer") + source.format("Other"))
    code.write("alpha.py", "class InnerRunner:\n    def run(self): pass\n")
    code.write("omega.py", "class Runner:\n    def run(self): pass\n")
    names = {
        "fn:Outer.Inner.reset": ["Outer.Inner.reset"],
        "fn:reset class:Outer.Inner": ["Outer.Inner.reset"],
        "fn:reset class:Inner": ["Outer.Inner.reset", "Other.Inner.reset"],
        "fn:Runner.run": ["Runner.run", "InnerRunner.run"],
        "fn:omega.run": ["Runner.run"],  # a module
    }
    for query, expected in names.items():
        assert [hit.name for hit in ops.search(query).hits] == expected


RUST = """/// Finds a free port.
pub fn allocate(range: Range) -> u16 {
    range.find(is_free)
}

#[cfg(test)]
mod tests {
    #[test]
    fn allocate_finds_a_free_port() {
        assert_eq!(allocate(1..2), 1); // a free port of the range
    }
}
"""


def test_tests_beside_the_code(code):
    code.write("src/port.rs", RUST + "// More about ports\n" * 100)
    for query, names in {
        "fn:allocate": ["allocate", "tests.allocate_finds_a_free_port"],
        "fn:allocate scope:impl": ["allocate"],
        "fn:allocate scope:test": ["tests.allocate_finds_a_free_port"],
    }.items():
        assert [hit.name for hit in ops.search(query).hits] == names
    assert ops.search("allocate a free port").hits[0].name == "allocate"
    code.write("src/port.rs", RUST)
    for scope, first in {"impl": 1, "test": 6}.items():
        assert code.find(f"free port scope:{scope}") == [f"src/port.rs:{first}"]


def test_scope_and_language(project):
    assert project.find("retry backoff scope:test") == ["tests/test_client.py:1"]
    assert "tests/test_client.py:1" not in project.find("retry backoff scope:impl")
    assert project.find("reset scope:class")[0] == "src/pool.py:1"
    assert project.find("reset", language="TS") == ["web/view.ts:1"]
    assert project.find("reset", language=".go") == []
    with pytest.raises(CodesearchError, match="unknown language 'klingon'. Use a file extension"):
        project.find("reset", language="klingon")


@pytest.mark.parametrize("query", ["", " ", '""', "path:src", "scope:test -path:x"])
def test_queries_that_ask_for_nothing(project, query):
    with pytest.raises(CodesearchError, match="the query is empty") as error:
        project.find(query)
    assert error.value.code == "invalid_input"


@pytest.mark.parametrize(
    "query",
    ["NEAR(a b)", "a AND NOT b", "col:x*", "a'b\"c", "(", "^a + b", "%", "\\", "é🎉", "\0x"],
)
def test_no_query_is_an_error(project, query):
    project.find(query)


def test_limits(project):
    assert len(project.find("reset", limit=1)) == 1
    exact = ops.search("fn:reset", limit=2)
    assert exact.more and exact.notes == ["these are only the first 2"]
    assert not ops.search("fn:reset", limit=4).more
    ranked = ops.search("reset", limit=1)
    assert ranked.more and ranked.notes == []
    files = ops.search("reset", per_file=True)
    assert len({hit.path for hit in files.hits}) == len(files.hits) > 1


# --------------------------------------------------------------------------- #
# Places
# --------------------------------------------------------------------------- #


def test_a_part_of_a_codebase(repo, tmp_path, monkeypatch):
    repo.commit("src/a.py", "src/sub/b.py", "lib/c.py")
    assert repo.find("x", paths=["src"]) == ["src/a.py:1", "src/sub/b.py:1"]
    assert repo.find("x", paths=["src/sub/b.py"]) == ["src/sub/b.py:1"]
    assert len(repo.find("x", paths=[str(repo.root)])) == 3
    monkeypatch.chdir(repo.root / "src")
    assert len(repo.find("x")) == 3  # the whole repository
    assert repo.find("x", paths=["sub"]) == ["src/sub/b.py:1"]
    assert len(repo.find("x", paths=["."])) == 2
    assert len(repo.find("x", paths=["..", "sub", "sub/b.py"])) == 3
    assert repo.find("x", paths=["sub", "../lib/c.py"]) == ["lib/c.py:1", "src/sub/b.py:1"]


def test_parts_of_a_codebase_are_ranked_together(project):
    project.git("init", "-q")
    parts = ["tests", "docs", "src/client.py"]
    everywhere = project.find("retry backoff -path:pool -path:web")
    assert project.find("retry backoff", paths=parts) == everywhere


def test_a_part_that_the_repository_leaves_out(repo):
    repo.write(".gitignore", "out/\n")
    repo.commit("a.py")
    repo.write("out/gen/b.py")
    repo.write("node_modules/dep/c.js")
    assert repo.find("x") == ["a.py:1"]
    assert repo.find("x", paths=["out"]) == ["gen/b.py:1"]
    assert repo.find("x", paths=["out/gen", "a.py"]) == ["a.py:1", "b.py:1"]
    assert repo.find("x", paths=["node_modules/dep"]) == ["c.js:1"]


def test_a_file_that_is_left_out(repo):
    repo.write(".gitignore", "secret.py\n")
    repo.commit("a.py")
    for name in ("secret.py", "image.png", "large.py"):
        repo.write(name, "x = 1\n" * (200_000 if name == "large.py" else 1))
        with pytest.raises(CodesearchError, match=f"{name} is not indexed: it is ignored, too"):
            repo.find("x", paths=[name])


def test_several_codebases(project, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "pool.go").write_text("package pool\n\ntype WorkerPool struct{}\n\nfunc shut() {}\n")
    for paths in ([".", str(other)], [str(other), "."]):  # the closest name wins
        assert ops.search("fn:shut", paths, limit=1).hits[0].name == "shut"
    found = ops.search("WorkerPool", [".", str(other), "."])
    assert [hit.file for hit in found.hits[:2]] == [
        f"{project.root}/src/pool.py",
        f"{other}/pool.go",
    ]


def test_places_that_are_no_codebase(code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path / "home")
    with pytest.raises(CodesearchError, match="home is not a codebase"):
        code.find("x")
    assert code.find("x", paths=[str(tmp_path / "home")]) == []  # it has been asked for
    for path, problem in {
        "": "is empty",
        "gone": "does not exist: gone",
        "a\0b": "invalid",
    }.items():
        with pytest.raises(CodesearchError, match=problem):
            code.find("x", paths=[path])


def test_a_repository_in_the_home_directory_does_not_count_below_it(code, tmp_path, monkeypatch):
    (tmp_path / "home/.git").mkdir()
    (tmp_path / "home/project").mkdir()
    (tmp_path / "home/project/a.py").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path / "home/project")
    assert code.find("x") == ["a.py:1"]


def test_changes_since(repo):
    repo.commit("old.py", date="2020-06-15T12:00:00")
    repo.commit("new.py")
    repo.write("fresh.py")
    assert repo.find("x", since="HEAD~1") == ["fresh.py:1", "new.py:1"]
    assert repo.find("x path:none", since="2021-01-01") == []
    assert repo.find("x file:new*", since="2021-01-01") == ["new.py:1"]


def test_changes_in_repositories_inside(repo, tmp_path):
    repo.commit("a.py")
    repo.git("clone", "-q", str(repo.root), str(tmp_path / "other"))
    repo.git("submodule", "--quiet", "add", str(tmp_path / "other"), "libs/other")
    repo.git("commit", "-qm", "add it")
    assert repo.find("x", since="HEAD") == []
    repo.write("libs/other/a.py", "x = 2\n")
    repo.git("init", "-q", "inner")
    repo.write("inner/b.py")
    assert sorted(repo.find("x", since="HEAD")) == ["inner/b.py:1", "libs/other/a.py:1"]
    repo.git("submodule", "foreach", "--quiet", "git checkout -q . && echo x = 1 > new.py")
    assert "libs/other/new.py:1" in repo.find("x", since="HEAD")


# --------------------------------------------------------------------------- #
# Definitions and their uses
# --------------------------------------------------------------------------- #


def places(query: str, **options: object) -> tuple[list[str], list[str]]:
    """Where a name is defined and where it is used, as ``path:first`` and with names."""
    found = ops.search(query, **options)  # type: ignore[arg-type]
    uses = found.uses.hits if found.uses else []
    return [f"{hit.path}:{hit.first}" for hit in found.hits], [
        f"{hit.path}:{hit.first} {hit.name}" for hit in uses
    ]


APP = """from pool import (
    WorkerPool,
)

POOL = WorkerPool()


def start():
    # WorkerPool
    pool = WorkerPool()
    return pool, WorkerPool
"""


def test_a_name_shows_its_definition_and_uses(project):
    project.write("src/app.py", APP)
    project.write("tests/test_pool.py", "def test_pool():\n    WorkerPool()\n")
    project.write("docs/pool.md", "Use WorkerPool for this.\n")
    app, test = ["src/app.py:5 POOL", "src/app.py:10 start"], ["tests/test_pool.py:2 test_pool"]
    for query, uses in {
        "WorkerPool": app + test,
        "class:WorkerPool": app + test,
        "WorkerPool scope:impl": app,
        "WorkerPool path:src": app,
        "class:Worker": [],
        "class:WorkerPool threads": [],
    }.items():
        assert places(query) == (["src/pool.py:1"], uses)
    found = project.find("WorkerPool", per_file=True)
    assert found[0] == "src/pool.py:1" and "src/app.py:1" in found


def test_a_plain_word_can_be_a_name_too(code):
    code.write("shop.py", "def order(items):\n    return sum(items)\n")
    code.write("cart.py", "def buy(order):\n    save(order)\n\n\ndef pay(cart):\n    order(cart)\n")
    code.write("run.rb", "def ship(items)\n  order items\nend\n")
    found, uses = places("order")
    assert found[0] == "shop.py:1" and "cart.py:1" in found
    assert uses == ["cart.py:6 pay", "run.rb:2 ship"]  # The other one is a variable.
    for i in range(4):
        code.write(f"more{i}.py", "def order(): pass\n")
    assert places("order")[1] == []  # as this is what many things are called
    assert ops.search("fn:order").uses


@pytest.mark.parametrize(
    ("file", "line"),
    [
        ("b.py", "trace(a)"),
        ("b.py", "x = lib.trace(a)"),
        ("b.py", "@trace\ndef g(): pass"),
        ("b.py", "@lib.trace\ndef g(): pass"),
        ("b.ts", "trace?.(a)"),
        ("b.ts", "trace<Promise<string>>(a)"),
        ("b.rs", "fn b() { trace::<u8>(a) }"),
        ("b.rs", "fn b() { trace!(a) }"),
    ],
)
def test_calls(code, file, line):
    code.write("a.py", "def trace(): pass\n")
    code.write(file, f"// trace, trace\n{line}\n")
    (use,) = places("fn:trace")[1]
    assert use.startswith(f"{file}:2 ")


def test_operators(code):
    code.write("meter.rb", "class Meter\n  def +(other)\n    self + other\n  end\nend\n")
    assert places("fn:+") == (["meter.rb:2"], [])


def test_the_definition_of_a_name_in_other_codebases(code, tmp_path):
    library, app = str(tmp_path / "library"), str(tmp_path / "app")
    code.write(f"{library}/widget.py", "class Widget: pass\n")
    code.write(f"{library}/tests/test_widget.py", "def test_it(): Widget()\n")
    code.write(f"{app}/main.py", "def run(): return Widget()\n")
    for paths in ([library, app], [app, library]):
        for query in ("Widget", "class:Widget"):
            assert places(query, paths=paths) == (
                ["widget.py:1"],
                ["main.py:1 run", "tests/test_widget.py:1 test_it"],
            )


def test_what_other_codebases_have_like_a_name(code, tmp_path):
    one, two = str(tmp_path / "one"), str(tmp_path / "two")
    code.write(f"{one}/a.py", "def load(): pass\n")
    code.write(f"{two}/b.py", "def loader(): return load()\n")
    for paths in ([one, two], [two, one]):
        assert places("fn:load", paths=paths) == (["a.py:1", "b.py:1"], ["b.py:1 loader"])
        assert places("load", paths=paths) == (["a.py:1", "b.py:1"], ["b.py:1 loader"])
    code.write(f"{one}/tests/widget.py", "class Widget: pass\n")
    code.write(f"{two}/widget.py", "class Widget: pass\n")
    for paths in ([one, two], [two, one]):
        assert places("Widget", paths=paths)[0] == ["widget.py:1", "tests/widget.py:1"]


def test_only_the_first_uses_are_shown(code):
    code.write("a.py", "def used(): pass\n\n\ndef by_one(): used(); used()\n")
    assert not ops.search("fn:used").uses.more
    code.write("b.py", "".join(f"def by_{i}(): used()\n" for i in range(10)))
    uses = ops.search("fn:used").uses
    assert uses.more and len(uses.hits) == 10
    assert ops.search("fn:used", ["a.py"]).uses.hits[0].name == "by_one"
    assert ops.search("fn:used", ["b.py"]).uses is None  # as it is not defined there


@pytest.mark.parametrize(
    ("line", "is_use"),
    [
        ("pool.reset()", True),
        ("self.worker_pool.reset()", True),
        ("WorkerPool.reset(this)", True),
        ("get_pool(1)?.reset()", True),
        ("pools[0].reset()", True),
        ("WorkerPool<Job>::reset()", True),
        ("pool&.reset", True),
        ("pool:reset()", True),
        ("WorkerPool.prototype.reset.call(this)", True),
        ("(await pool\n        .reset())", True),
        ("pools(\n            1,\n        ).reset()", True),
        ("connect(\n            1,\n        ).reset()", False),
        ("connection.reset()", False),
        ("self.reset()", False),
        ("reset()", False),
        ("print('pool.reset()')", False),
    ],
)
def test_uses_of_a_method(project, line, is_use):
    project.write("src/app.py", f"class App:\n    def run(self):\n        {line}\n")
    number = 3 + line[: line.index("reset")].count("\n")
    for query in ("WorkerPool.reset", "fn:reset class:WorkerPool", "fn:WorkerPool.reset"):
        definitions, uses = places(query)
        assert definitions == ["src/pool.py:4"]
        assert [use for use in uses if use.startswith("src/app.py")] == (
            [f"src/app.py:{number} App.run"] if is_use else []
        )


def test_uses_inside_of_a_class(code):
    code.write(
        "a.py",
        "class Engine:\n"
        "    def stop(self): self.stop()\n"
        "    def a(self): self.stop()\n"
        "    def b(self): super().stop()\n"
        "    def c(self): stop()\n"
        "    def d(self): x.stop()\n"
        "    def e(self): stop = x\n",
    )
    code.write("b.py", "class SteamEngine(Engine):\n    def f(self): self.stop()\n")
    code.write("c.py", "class Car:\n    def stop_engine(self): self.stop()\n")
    _, uses = places("Engine.stop")
    assert uses == [
        "a.py:3 Engine.a",
        "a.py:4 Engine.b",
        "a.py:5 Engine.c",
        "b.py:2 SteamEngine.f",
    ]


def test_uses_of_a_class_in_itself(code):
    code.write("a.py", "class Node:\n    def copy(self): return Node()\n")
    code.write("b.py", "def make(): return Node()\n")
    code.write("vendor/c.py", "def make(): return Node()\n")
    code.write("tests/d.py", "def make(): return Node()\n")
    assert places("Node")[1] == [
        "b.py:1 make",
        "vendor/c.py:1 make",
        "a.py:2 Node.copy",
        "tests/d.py:1 make",
    ]


def test_the_class_of_a_method(code):
    code.write("a.py", "class EnvLoader:\n    def load(self): pass\n")
    code.write("api.py", "class Env:\n    def load(self): pass\n")
    code.write("main.py", "def run(): Env.load()\n")
    assert places("fn:load class:Env") == (["api.py:2", "a.py:2"], ["main.py:1 run"])
    assert places("api.load") == places("Env.load") == (["api.py:2"], ["main.py:1 run"])


def test_annotations_before_a_definition(code):
    code.write(
        "Api.java",
        "class Api {\n  @Deprecated public void send() { send(); }\n"
        '  @Named("open")\n  public void open() {}\n  void run() { send(); open(); }\n}\n',
    )
    assert places("Api.send") == (["Api.java:2"], ["Api.java:5 Api.run"])
    assert places("Api.open") == (["Api.java:3"], ["Api.java:5 Api.run"])
    assert [hit.first for hit in ops.references("open").hits] == [4, 3, 5]


def test_an_imported_module_is_no_definition(code):
    code.write("src/thing.js", "class Thing {}\nmodule.exports = Thing\n")
    code.write("src/a.js", "const Thing =\n  require('./thing')\nfunction a() { new Thing() }\n")
    assert places("Thing")[0] == ["src/thing.js:1"]
    assert "src/a.js:3 a" in places("Thing")[1]


def test_a_function_of_a_module(code):
    code.write("src/pool.py", "def shrink(): pass\n")
    code.write("src/view.py", "def shrink(): pass\n")
    code.write("src/a.py", "def a(): shrink()\ndef b(): pool.shrink()\ndef c(): view.shrink()\n")
    for query in ("pool.shrink", "fn:pool.shrink"):
        assert places(query) == (["src/pool.py:1"], ["src/a.py:1 a", "src/a.py:2 b"])
    # It is not known what this is, so the name is only one of the words.
    assert "src/a.py:1" in places("numpy.shrink")[0]


def test_tests_beside_the_code_are_the_last_to_use_it(code):
    code.write("src/a.rs", RUST)
    code.write("src/b.rs", "fn serve() { allocate(1..9); }\n")
    code.write("tests/c.rs", "fn all_ports() { allocate(1..9); }\n")
    code.write("examples/d.rs", "fn main() { allocate(1..9); }\n")
    assert places("fn:allocate")[1] == [
        "src/b.rs:1 serve",
        "examples/d.rs:1 main",
        "src/a.rs:10 tests.allocate_finds_a_free_port",
        "tests/c.rs:1 all_ports",
    ]


def test_the_order_of_definitions(code):
    long = "class Config:\n" + "    x = 1\n" * 30
    code.write("a.py", long)
    code.write("b/config.py", "class Config: pass\n")
    code.write("b/other.py", "class Config:\n    x = 1\n\n" + long)
    code.write("tests/config.py", long)
    code.write(
        "c.rs",
        "impl Config { fn a() {} }\nimpl Read for Config {\n    fn b() {}\n}\nstruct Config;\n",
    )
    found, _ = places("Config")
    assert found == ["b/config.py:1", "a.py:1", "b/other.py:4", "b/other.py:1", *found[4:]]
    assert found[4:] == ["c.rs:5", "c.rs:2", "c.rs:1", "tests/config.py:1"]
    assert places("class:Config")[0] == found
    assert ops.search("Config", limit=3).notes == ["these are only the first 3"]


def test_a_heading_is_no_definition(code):
    code.write("README.md", "# Authentication\n\nSend a token.\n")
    code.write("login.py", "def login(token):\n    # Authentication\n    check(token)\n")
    assert set(code.find("Authentication")) == {"login.py:1", "README.md:1"}


def test_definitions_with_one_name_on_one_line(code):
    code.write("a.js", "class A { run() {} } function run() {}\n")
    assert {hit.name for hit in ops.search("fn:run").hits} == {"A.run", "run"}


# --------------------------------------------------------------------------- #
# Similar code, references, and what is shown
# --------------------------------------------------------------------------- #


def test_similar_code(project):
    snippet = "for attempt in range(3):\n    try:\n        return http.get(address)\n"
    assert ops.similar(snippet).hits[0].path == "src/client.py"
    own = ops.similar(CLIENT, file="src/client.py")
    assert own.hits and "src/client.py" not in {hit.path for hit in own.hits}
    assert "src/client.py" not in {hit.path for hit in ops.similar(CLIENT).hits}
    assert ops.similar(snippet, language="ts").hits[0].path == "web/view.ts"
    with pytest.raises(CodesearchError, match="no code to compare"):
        ops.similar(" (;) ")


def test_references(project):
    found = ops.references("reset")
    assert [(hit.path, hit.first, hit.name, hit.text.strip()) for hit in found.hits] == [
        ("src/pool.py", 4, "WorkerPool.reset", "def reset(self):"),
        ("src/pool.py", 13, "Connection.reset", "def reset(self):"),
        ("src/pool.py", 19, "reset_all", "pool.reset()"),
        ("web/view.ts", 1, "resetView", "export function resetView(): void { view.reset() }"),
    ]
    assert [hit.name for hit in ops.references("Connection.reset").hits] == [
        "Connection.reset",
        "reset_all",
        "resetView",
    ]
    project.write("src/pool.py", "use = lambda: reset()\n" + POOL)
    assert [hit.first for hit in ops.references("reset", limit=3).hits] == [5, 14, 1]
    project.write("src/pool.py", '# reset\n@name("reset")\ndef reset(): pass\n')
    assert [hit.first for hit in ops.references("reset").hits[:3]] == [3, 1, 2]
    assert ops.references("Reset").notes == ["nothing found"]
    with pytest.raises(CodesearchError, match="give the name"):
        ops.references("Foo::+")
    assert ops.references("reset", limit=1).notes == ["these are only the first 1"]


def test_a_long_class_is_shown_by_its_members(code):
    methods = "".join(
        f"    @cached\n    def step_{i}(self):\n" + "        work()\n" * 9 for i in range(12)
    )
    head = '@final\nclass Engine:\n    """Does it."""\n\n    speed = 1\n\n'
    code.write("a.py", head + methods)
    (hit,) = ops.search("class:Engine").hits
    assert (hit.first, hit.last, len(hit.lines)) == (1, 138, 18)
    assert hit.text.startswith(
        head + "...\n    def step_0(self):\n...\n    def step_1(self):\n...\n"
    )
    assert hit.lines[-1] == (129, "    def step_11(self):") and hit.text.endswith("\n...")
    code.write("a.py", "def run():\n" + methods)
    (hit,) = ops.search("fn:run").hits
    assert [number for number, _ in hit.lines] == [*range(1, 101)]
    code.write("a.py", "# About it\n" * 120 + "class Engine:\n    def stop(self): pass\n")
    (hit,) = ops.search("class:Engine").hits
    assert [number for number, _ in hit.lines] == [*range(101, 123)]
    members = "".join(f"  @Override\n  void step{i}() {{\n    work();\n  }}\n" for i in range(30))
    code.write("Engine.java", f"class Engine {{\n{members}}}\n")
    (hit, _) = ops.search("class:Engine").hits
    assert hit.lines[1] == (3, "  void step0() {") and len(hit.lines) == 31


def test_long_texts_are_cut(code):
    code.write("a.py", "def long():\n" + "    step()\n" * 500 + f"wide = '{'x' * 5000}'\n")
    (hit,) = ops.search("fn:long").hits
    assert (hit.first, hit.last, len(hit.lines)) == (1, 501, 100)
    assert hit.text.endswith("\n    step()\n...")
    (hit,) = ops.references("wide").hits
    assert len(hit.text) == 403
    code.write("b.py", "\n" * 9 + f"wide = '{'x ' * 500}' + needle + '{'y ' * 500}'\n")
    (hit,) = ops.references("needle").hits
    assert " + needle + " in hit.text and len(hit.text) == 406


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("close the socket", "Connection.reset"),
        ("join threads", "WorkerPool.shutdown"),
        ("runs jobs in threads", "WorkerPool"),
        ("handles workers", "WorkerPool"),
    ],
)
def test_what_a_piece_is_named_after(project, query, name):
    (hit, *_) = ops.search(f"{query} path:src/pool").hits
    assert (hit.first, hit.name) == (1, name)


def test_sections_name_pieces_of_a_text(code):
    code.write("a.md", "# Top\nIntro\n## Middle\nSome words\n## Bottom\nSingular remark\n")
    (hit,) = ops.search('"singular"').hits
    assert hit.name == "Top > Bottom"


def test_a_short_function_is_shown_as_a_whole(code):
    steps = "".join(f"    step_{i}(value, argument_{i}, option=True)\n" for i in range(40))
    code.write("a.py", f"import x\n\n\n# Explains it.\ndef prepare(value):\n{steps}\n\nx.run()\n")
    found = ops.search("argument_30 argument_5")
    assert [(hit.first, hit.last, hit.name) for hit in found.hits] == [(4, 45, "prepare")]


NOISE = "".join(
    f"def area_{i}(a, b):\n" + "    a = measure(a, b, unit='meter', digits=3)\n" * 8 + "\n\n"
    for i in range(5)
)


def test_the_best_hit_brings_all_that_fits_in_its_file(code):
    steps = "".join(f"    total += upload(part, {i})  # retry the upload\n" for i in range(60))
    code.write(
        "src/upload.py",
        "def failed(upload):\n    return upload.retry\n\n\n"
        + NOISE
        + f"def retry_upload(part):\n{steps}\n\n"
        + NOISE
        + "def give_up(upload):\n    raise UploadError\n",
    )
    code.write("tests/test_upload.py", "def test_retry_upload(): retry_upload(1)\n")
    code.write("src/other.py", "def upload(): pass\n\n\n" + NOISE + "def retry(): upload()\n")
    first, second, *_ = ops.search("retry upload of a part").hits
    assert (first.path, first.name) == ("src/upload.py", "retry_upload")
    assert first.last - first.first > 25  # neighboring pieces of a long function in one
    assert [part.name for part in first.more] == ["failed", "give_up"]
    assert sum(len(part.lines) for part in (first, *first.more)) <= 100
    assert second.path == "src/other.py" and not second.more
    assert not ops.search("retry upload", per_file=True).hits[0].more
    assert not ops.search('"upload"').hits[0].more  # Every place counts there.


def retrying(name: str, count: int) -> str:
    return f"def {name}(part):\n" + "    total += upload(part, 13)  # retry the upload\n" * count


def shown(query: str, **options: object) -> list[tuple[int, int, str | None]]:
    """The first and the last line of all places in the output, and their names."""
    hits = ops.search(query, **options).hits  # type: ignore[arg-type]
    return [(part.first, part.last, part.name) for hit in hits for part in (hit, *hit.more)]


def test_every_line_is_shown_only_once(code):
    code.write("a.py", "".join(retrying(f"retry_upload_{i}", 27) for i in range(4)))
    numbers = [n for start, end, _ in shown("retry upload") for n in range(start, end + 1)]
    assert sorted(numbers) == [*range(1, 113)]
    code.write("a.py", "def begin(): retry\ndef retry(): pass\ndef end(): retry\n")
    assert shown("retry") == [(2, 2, "retry"), (1, 1, "begin"), (3, 3, "end")]
    code.write("a.py", "def begin(): pass\ndef retry(): pass\ndef end(): pass\n")
    assert shown("retry") == [(2, 2, "retry")]


def test_blank_lines_count_too(code):
    line = "    total += upload(part, 13)  # retry the upload\n"
    code.write("a.py", "def retry_upload(part):\n" + (line * 17 + "\n") * 5 + line * 14)
    (hit, *_) = ops.search("retry upload").hits
    assert (hit.first, hit.last, len(hit.lines), hit.more) == (1, 90, 90, ())
    assert hit.text.count("\n\n") == 4


def test_hits_in_several_codebases_bring_no_more(repo, tmp_path):
    source = "".join(retrying(f"retry_upload_{i}", 8) for i in range(10))
    for path in ("a.py", "src/a.py", "lib/a.py", "../other/a.py"):
        repo.write(path, source)
    repo.write(".gitignore", "lib/\n")
    for paths in ([], ["lib"], ["../other"], ["a.py", "src"]):
        assert ops.search("retry upload", paths).hits[0].more
    for paths in ([".", "../other"], ["../other", "."], ["src", "lib"], ["lib", "../other"]):
        assert not any(hit.more for hit in ops.search("retry upload", paths).hits)


def test_the_best_hit_stays_the_first(code):
    code.write("a.py", retrying("retry_upload", 21) + retrying("retry_second", 21))
    (hit,) = ops.search('retry "retry_second"', limit=1).hits
    assert hit.name == "retry_second" and hit.score > 1
    assert [part.name for part in hit.more] == ["retry_upload"]


def test_the_rest_of_a_piece_is_not_lost(code):
    after = '\n\ndef after():\n    print("{}")\n'
    for text in ("retry the other request", "retrying"):
        code.write("a.py", retrying("retry", 21) + after.format(text))
        for query in ("retry", "how it retries", '"retry"', '"retry" upload'):
            assert shown(query) == [(1, 22, "retry"), (25, 26, "after")]
    code.write("a.py", retrying("retry", 21) + after.format("something else"))
    assert shown("retry") == [(1, 22, "retry")]


def test_the_rest_of_a_piece_comes_later_without_the_phrase(code, tmp_path):
    code.write("a.py", retrying("retry", 21) + "\n\ndef after(upload): pass\n")
    code.write(f"{tmp_path}/other/b.py", 'print("retry")\n')
    *places, last = shown('"retry" upload', paths=[".", f"{tmp_path}/other"])
    assert sorted(places) == [(1, 1, None), (1, 22, "retry")] and last == (25, 25, "after")


def test_many_matches_in_one_file_take_no_longer(code):
    code.write("a.py", "".join(retrying(f"retry_upload_{i}", 8) for i in range(1000)))
    code.find("retry")
    start = time.process_time()
    assert len(ops.search('"retry" upload', limit=1).hits[0].more) == 9
    assert time.process_time() - start < 1


def test_tests_are_not_shown_with_the_code_beside_them(code):
    code.write("src/port.rs", RUST + "// More about ports\n" * 100)
    (hit, *_) = ops.search("allocate a free port in the range").hits
    assert hit.name == "allocate" and "tests" not in "".join(part.text for part in hit.more)
    lines = "        measure(a, b, unit, digits);\n" * 25
    tests = "    #[cfg(test)]\n    mod tests { fn check() { upload(); } }\n"
    code.write("src/port.rs", f"mod upload {{\n    fn run() {{\n{lines}    }}\n{tests}}}\n")
    for query in ("measure upload", "measure upload scope:impl"):
        assert shown(query)[0] == (1, 28, "upload")
    code.write("src/port.rs", "mod tests {}\nfn run() {}\n")  # too short for two pieces
    assert shown('"run"') == [(1, 2, "run")]


def test_phrases_are_seen_in_a_long_hit(code):
    steps = "    a=1\n" * 150
    code.write("a.py", f"def run():\n{steps}    needle()\n{steps}")
    ends = "    def stop(self):\n        return needle\n"
    code.write("b.py", f"class Run:\n    def start(self):\n{steps}    needle()\n{ends}{steps}")
    for query in (
        '"needle"',
        'fn:run "a=1" "needle"',
        'fn:run "a=1\n    needle"',
        'class:run "needle"',
    ):
        for hit in ops.search(query).hits:
            assert "\n    needle()" in hit.text and len(hit.lines) <= 100
    assert "def stop" in hit.text
    (hit,) = ops.search('class:run "stop(self):\n        return needle"').hits
    assert "def stop(self):\n        return needle\n" in hit.text
    many = " ".join(f'"step_{i}()"' for i in range(150))
    code.write("c.py", "def walk():\n" + "".join(f"    step_{i}()\n" for i in range(150)))
    assert len(ops.search(f"fn:walk {many}").hits[0].lines) == 100


def test_what_a_piece_is_part_of(code):
    code.write("a.py", "class Engine:\n    def run(self):\n" + "        self.turn(wheel)\n" * 200)
    code.write("a.py", (code.root / "a.py").read_text() + "        self.stop(brake)\n")
    (hit, *_) = ops.search("stop brake").hits
    assert (hit.kind, hit.name) == ("function", "Engine.run")
