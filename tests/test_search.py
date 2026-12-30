"""What searches find, and in which order."""

from __future__ import annotations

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


def test_long_texts_are_cut(code):
    code.write("a.py", "def long():\n" + "    step()\n" * 500 + f"wide = '{'x' * 5000}'\n")
    (hit,) = ops.search("fn:long").hits
    lines = hit.text.split("\n")
    assert (hit.first, hit.last, len(lines), lines[-1]) == (1, 501, 101, "... 401 more lines")
    (hit,) = ops.references("wide").hits
    assert len(hit.text) == 403
    code.write("b.py", "\n" * 9 + f"wide = '{'x ' * 500}' + needle + '{'y ' * 500}'\n")
    (hit,) = ops.references("needle").hits
    assert " + needle + " in hit.text and len(hit.text) == 406


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("Connection.reset", "Connection.reset"),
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


def test_what_a_piece_is_part_of(code):
    code.write("a.py", "class Engine:\n    def run(self):\n" + "        self.turn(wheel)\n" * 200)
    code.write("a.py", (code.root / "a.py").read_text() + "        self.stop(brake)\n")
    (hit, *_) = ops.search("stop brake").hits
    assert (hit.kind, hit.name) == ("function", "Engine.run")
