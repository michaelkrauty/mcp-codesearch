"""Searches over a real index in an in-memory Qdrant, with a stub for the embeddings.

Everything between the tools and Qdrant is real, the vocabulary included.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct
from vector_core import EmbeddingClient, GlobalVocabulary
from vector_core.embeddings.tokenization import former_tokens
from vector_core.errors import EmbeddingUnavailableError

from mcp_codesearch import singletons
from mcp_codesearch.indexer.journal import IndexIntentStore
from mcp_codesearch.search.query import search_codebase
from mcp_codesearch.services import indexing_service
from mcp_codesearch.services.indexing_service import IndexingService
from mcp_codesearch.services.search_service import SearchService
from mcp_codesearch.storage.qdrant import QdrantStorage, VocabularyMismatchError
from mcp_codesearch.tools.collections import manage_collections
from mcp_codesearch.tools.search import code_search
from mcp_codesearch.tools.similar import find_references, find_similar

DIM = 64
pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning")


class StubEmbedder(EmbeddingClient):
    """Embeds the words of a text by hashing, or fails like a service that is down."""

    def __init__(self) -> None:
        super().__init__(model="stub", dim=DIM, profile="raw")
        self.offline = False

    async def embed_all(self, texts, *, role="document", retry_timeout=None):
        if self.offline:
            raise EmbeddingUnavailableError("http://stub.invalid", 1.0)
        return [self._vector(text) for text in texts]

    async def embed_single_cached(self, text, *, role="query", **_options):
        return (await self.embed_all([text], role=role))[0]

    async def resolve_identity(self):
        return self.configured_identity()

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [1e-3] * DIM
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        return vector


class Backend:
    def __init__(self, client: AsyncQdrantClient, cache_dir: Path) -> None:
        self.client = client
        self.embedder = StubEmbedder()
        self.storage = QdrantStorage(
            url="http://offline.invalid", identity=self.embedder.configured_identity()
        )
        self.storage._core._get_client = AsyncMock(return_value=client)  # type: ignore[method-assign]
        self.storage._core.get_client = AsyncMock(return_value=client)  # type: ignore[method-assign]
        self.cache_dir = cache_dir
        self.open_vocabulary("vocabulary.db")

    def open_vocabulary(self, name: str) -> None:
        self.vocab = GlobalVocabulary(self.cache_dir / name, bm25_b=0.4)
        self.indexing = IndexingService(
            self.storage,
            self.embedder,
            self.vocab,
            journal=IndexIntentStore(self.cache_dir / f"{name}.journal"),
        )
        self.search = SearchService(
            self.storage, self.embedder, self.vocab, indexing_service=self.indexing
        )

    async def frequencies(self, root: Path) -> tuple[int, Counter[str]]:
        """Documents and token frequencies as the points in Qdrant add up to."""
        count, tokens = 0, Counter()
        name = self.storage.collection_name(str(root))
        async for batch in self.storage.iter_stored_sparse_indices(name):
            count += len(batch)
            for indices in batch:
                tokens.update(self.vocab.get_tokens_by_indices(indices).values())
        return count, tokens

    def registered(self) -> tuple[int, Counter[str]]:
        self.vocab.invalidate_cache()
        return self.vocab.total_docs, +Counter(self.vocab._get_doc_freq())


@pytest.fixture
async def backend(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    client = AsyncQdrantClient(":memory:")
    backend = Backend(client, cache_dir)
    for name in ("storage", "embedder", "indexing", "search", "vocab"):
        getter = {"indexing": "indexing_service", "search": "search_service"}.get(name, name)
        getter = {"vocab": "global_vocab"}.get(name, getter)

        async def get(name=name):
            return getattr(backend, name)

        monkeypatch.setattr(singletons, f"get_{getter}", get)
    yield backend
    backend.vocab.close()
    await backend.embedder.close()
    await client.close()


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    files = {
        "src/net/retry.py": 'def retry_request(call):\n    """Retry a failed request."""\n'
        "    return backoff(call)\n",
        "src/net/limits.py": "MAX_RETRIES = 5\nBACKOFF_SECONDS = 2\n",
        "src/ui/button.py": "class Button:\n    def paint(self):\n        return backoff\n",
        "srcs/other.py": 'def retry_other(call):\n    """Retry a failed request."""\n'
        "    return backoff(call)\n",
        "tests/test_retry.py": "def test_retry_request():\n    assert retry_request(MAX_RETRIES)\n",
    }
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    env = {**os.environ, "GIT_COMMITTER_DATE": "2020-06-15T12:00:00"}
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    for command in (["init", "-qb", "main"], ["add", "."], ["commit", "-qm", "first"]):
        subprocess.run([*git, *command], cwd=root, env=env, check=True, capture_output=True)
    return root


async def _json(tool, *args, **kwargs) -> dict:
    return json.loads(await tool(*args, **kwargs, output_format="json"))


async def test_wrong_kind_cannot_end_an_exact_scan_before_the_class(backend, tmp_path):
    collection = backend.storage.collection_name(str(tmp_path))
    await backend.storage.create_collection(collection)

    def point(i, path, kind):
        return PointStruct(
            id=i,
            vector={},
            payload={"type": "chunk", "path": path, "name": "Target", "chunk_type": kind},
        )

    # Page one has ten in-scope name matches, all of the wrong kind.
    points = [point(i, f"pkg/{i}.cs", "function") for i in range(10)]
    points.extend(point(i, f"test/{i}.cs", "function") for i in range(10, 1000))
    points.append(point(1000, "pkg/class.cs", "class"))
    await backend.client.upsert(collection, points)
    hits = await search_codebase(
        "class:Target path:pkg",
        tmp_path,
        backend.storage,
        backend.embedder,
        backend.vocab,
        limit=11,
    )
    assert [r.path for r in hits] == ["pkg/class.cs"]


@pytest.mark.parametrize("include_definition", [False, True])
async def test_markdown_references_require_source_mentions(backend, tmp_path, include_definition):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "guide.md").write_text(
        "# Widget\nUse `Widget` here.\n# Printer\n## A\nfirst.\n## B\nsecond.\n## C\nPrinterProxy\n"
    )
    for symbol, section in (("Widget", "Widget"), ("Printer", "Printer > A")):
        found = await _json(
            find_references, symbol, str(root), include_definition=include_definition
        )
        assert [(r["name"], r["chunk_type"]) for r in found["results"]] == [(section, "section")]


async def test_overview_signatures_are_not_references(backend, tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "Service.cs").write_text("class Service {\n" + "\n" * 60 + "void Run() {}\n}\n")
    uses = await _json(find_references, "Run", str(root))
    assert uses["results"] == []
    hits = await _json(find_references, "Run", str(root), include_definition=True)
    assert [r["chunk_type"] for r in hits["results"]] == ["[DEFINITION] function"]


async def test_csharp_function_search_keeps_the_complete_member_name(backend, tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "Service.cs").write_text("""class Service {
    public Service() {}
    ~Service() {}
    void @class() {}
    public static Service operator +(Service a, Service b) => a;
    public static Service operator -(Service a, Service b) => a;
    public static Service operator ++(Service s) => s;
    public static Service operator checked ++(Service s) => s;
    public static explicit operator List<Result>?(Service s) => null;
    public static explicit operator string(Service s) => "";
    public static implicit operator int(Service s) => 0;
}
""")
    await backend.indexing.index(str(root))
    for name in (
        "Service",
        "~Service",
        "@class",
        "operator +",
        "operator checked ++",
        "explicit operator List<Result>?",
        "implicit operator int",
    ):
        hits = await search_codebase(
            f"fn:{name}", root, backend.storage, backend.embedder, backend.vocab
        )
        assert [(r.name, r.chunk_type) for r in hits] == [(name, "function")]


async def test_definition_comes_before_mentions(backend, repo):
    found = await _json(code_search, "retry_request", str(repo))
    assert found["results"][0]["path"] == "src/net/retry.py"
    assert found["results"][0]["name"] == "retry_request"
    assert "tests/test_retry.py" in {r["path"] for r in found["results"]}


async def test_constant_is_found_by_its_name(backend, repo):
    found = await _json(code_search, "MAX_RETRIES", str(repo), mode="chunk", limit=2)
    assert {r["path"] for r in found["results"]} == {"src/net/limits.py", "tests/test_retry.py"}
    assert found["truncated"] is True


async def test_literal_text_without_words_is_still_found(backend, repo):
    (repo / "src" / "ops.py").write_text("def pipe(a, b):\n    return a |> b\n")
    found = await _json(code_search, "|>", str(repo), mode="chunk")
    assert found["results"][0]["path"] == "src/ops.py"


async def test_metadata_among_the_hits_is_dropped_quietly(backend, repo, caplog):
    """In a small codebase, a search finds every point, the one with the metadata too."""
    await code_search("retry a failed request", str(repo), limit=50)
    assert [record.message for record in caplog.records if record.levelname == "WARNING"] == []


async def test_subdirectory_is_searched_through_the_index_of_its_repository(backend, repo):
    await code_search("retry", str(repo))
    names = await backend.storage.list_collections()
    for tool, argument in (
        (code_search, "retry a failed request"),
        (find_similar, "def retry(call): return backoff(call)"),
        (find_references, "backoff"),
    ):
        found = await _json(tool, argument, str(repo / "src"))
        assert found["path"] == str(repo)
        paths = {r["path"] for r in found["results"]}
        assert "src/net/retry.py" in paths
        assert all(path.startswith("src/") for path in paths)
        assert any("searched src/ in" in note for note in found["notes"])
    parts = {part: str(repo / part) for part in ("src", "tests")}
    found = await _json(code_search, "retry", paths=list(parts.values()))
    assert {hit["source"] for hit in found["results"]} == set(parts.values())
    assert all(Path(hit["root"], hit["path"]).is_file() for hit in found["results"])
    ranked = await code_search("retry", paths=list(parts.values()), global_ranking=True)
    for part, path in parts.items():
        assert f"[{path}: searched {part}/ in {repo}, which paths are relative to]" in ranked
        assert f"({path}) {part}/" in ranked
    assert await backend.storage.list_collections() == names


@pytest.mark.parametrize("since", [None, "HEAD"])
async def test_prefix_stays_in_the_subdirectory(since, backend, repo, tool_error):
    """``-p repo/src --prefix ..`` used to search all of the repository."""
    await code_search("retry", str(repo))
    for path in repo.rglob("*.py"):
        path.write_text(path.read_text() + "# retry\n")
    options = {"path": str(repo / "src"), "since": since}
    for prefix in ("..", "../tests", "/..", str(repo), str(repo / "tests")):
        failed = await code_search("retry", **options, path_prefix=prefix)
        assert tool_error(failed)[0] == "invalid_input"
    for prefix in (None, "/", ".", str(repo / "src")):
        found = await _json(code_search, "retry", **options, path_prefix=prefix)
        paths = {hit["path"] for hit in found["results"]}
        assert "src/net/retry.py" in paths and all(path.startswith("src/") for path in paths)


async def test_since_combines_with_prefix_and_scope(backend, repo):
    (repo / "src" / "net" / "retry.py").write_text("def retry_request(call):\n    return 1\n")
    (repo / "src" / "ui" / "naïve.py").write_text("def retry_paint():\n    return 2\n")
    (repo / "srcs" / "new.py").write_text("def retry_new():\n    return 3\n")
    changed = {"src/net/retry.py", "src/ui/naïve.py", "srcs/new.py"}
    found = await _json(code_search, "retry", str(repo), since="main", mode="chunk")
    assert {r["path"] for r in found["results"]} == changed and found["changed_files"] == 3
    found = await _json(code_search, "retry", str(repo), since="1.day.ago", path_prefix="src/ui")
    assert {r["path"] for r in found["results"]} == {"src/ui/naïve.py"}
    found = await _json(code_search, "retry", str(repo / "src"), since="HEAD", path_prefix="net")
    assert {r["path"] for r in found["results"]} == {"src/net/retry.py"}


async def test_outage_is_reported_and_not_cached(backend, repo):
    """Keyword matches stand in while the service is down, and only then."""
    query = {"query": "retry a failed request", "path": str(repo)}
    (repo / "fresh.py").write_text("def retry_fresh(request):\n    return request\n")
    await code_search(**query, limit=3)
    backend.embedder.offline = True
    for tool, arguments in (
        (code_search, {**query, "limit": 4}),
        (code_search, {**query, "since": "HEAD", "limit": 4}),
        (find_similar, {"code": "def retry_it(call): pass", "path": str(repo)}),
    ):
        text = await tool(**arguments)
        assert text.startswith("[results use keyword matching only") and "stub.invalid" in text
        found = await _json(tool, **arguments)
        assert found["results"] and all(r["degraded"] for r in found["results"])
        assert "keyword matching only" in found["notes"][0]

    backend.embedder.offline = False
    found = await _json(code_search, **query, limit=4)
    assert found["notes"] == [] and not any(r["degraded"] for r in found["results"])


async def test_repeated_search_is_answered_from_the_cache(backend, repo, monkeypatch):
    query = {"query": "retry a failed request", "path": str(repo)}
    await code_search(**query)
    first = await _json(code_search, **query)
    monkeypatch.setattr(backend.storage, "hybrid_search", AsyncMock(side_effect=AssertionError))
    assert await _json(code_search, **query) == first
    assert "retry.py" in await code_search(**query, output_format="markdown")


async def test_delete_previews_and_then_deletes(backend, repo, tool_error):
    await code_search("retry", str(repo))
    names = await backend.storage.list_collections()
    out = await manage_collections(action="delete", path=str(repo))
    assert out.startswith("Dry run") and await backend.storage.list_collections() == names
    out = await manage_collections(action="delete", path=str(repo), dry_run=False)
    assert out.startswith("Deleted") and await backend.storage.list_collections() == []
    assert tool_error(await manage_collections(action="delete", path=str(repo)))[0] == "not_found"


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #


async def test_documents_of_an_earlier_release_are_retired_completely(backend, repo, monkeypatch):
    """vector-core 1.x split names differently, so what it counted for a file is not
    what tokenizing the file again gives. The stored vectors tell."""
    with monkeypatch.context() as earlier:
        earlier.setattr(GlobalVocabulary, "tokenize", lambda _self, text: list(former_tokens(text)))
        await backend.indexing.index(str(repo))
    former = backend.registered()
    assert former == await backend.frequencies(repo)
    assert "retry_request" not in former[1] and "ma" in former[1]  # of MAX_RETRIES

    (repo / "src" / "net" / "retry.py").write_text("def retry_request():\n    return max(2, 3)\n")
    (repo / "src" / "net" / "limits.py").unlink()
    await backend.indexing.index(str(repo))
    current = backend.registered()
    assert current == await backend.frequencies(repo)
    assert "retry_request" in current[1] and "seconds" not in current[1]

    for path in repo.rglob("*.py"):
        path.unlink()
    await backend.indexing.index(str(repo))
    assert backend.registered() == (0, Counter())


@pytest.mark.parametrize("reused", [False, True])
async def test_index_of_a_lost_vocabulary_must_be_rebuilt(backend, repo, reused, tool_error):
    """The word numbers in Qdrant mean nothing without it, or something else once a new
    vocabulary has given them out again."""
    await backend.indexing.index(str(repo))
    backend.vocab.close()
    backend.open_vocabulary("after_the_cache_was_deleted.db")
    if reused:
        backend.vocab.register_codebase("other", [{f"word{i}" for i in range(500)}])

    with pytest.raises(VocabularyMismatchError):
        await backend.indexing.index(str(repo))
    code, message = tool_error(await code_search("retry", str(repo)))
    assert code == "index_error" and "force=True" in message and len(message) < 500

    await backend.indexing.index(str(repo), force=True)
    found = await _json(code_search, "retry_request", str(repo))
    assert found["results"][0]["path"] == "src/net/retry.py"


async def test_forced_rebuild_replaces_an_interrupted_one_of_a_lost_vocabulary(
    backend, repo, monkeypatch, tool_error
):
    """A forced rebuild resumes an interrupted one if it can. It used to insist on that,
    and to fail with the advice to force a rebuild."""
    monkeypatch.setattr(indexing_service, "INDEXING_BATCH_SIZE", 2)
    embed = AsyncMock(side_effect=[EmbeddingUnavailableError("http://stub.invalid", 1.0)])
    batches = [backend.embedder.embed_all]

    async def interrupted(texts, **options):
        return await (batches.pop() if batches else embed)(texts, **options)

    with monkeypatch.context() as outage:
        outage.setattr(backend.embedder, "embed_all", interrupted)
        with pytest.raises(EmbeddingUnavailableError):
            await backend.indexing.index(str(repo))
    name = backend.storage.collection_name(str(repo))
    assert (await backend.storage.get_metadata(name))["indexing_in_progress"] is True
    assert await backend.storage.count_index_documents(name) > 0

    backend.vocab.close()
    backend.open_vocabulary("after_the_cache_was_deleted.db")
    message = tool_error(await code_search("retry", str(repo)))[1]
    assert "force=True" in message
    await backend.indexing.index(str(repo), force=True)
    assert backend.registered() == await backend.frequencies(repo)
    found = await _json(code_search, "retry_request", str(repo))
    assert found["results"][0]["path"] == "src/net/retry.py"


async def test_forced_rebuild_resumes_an_interrupted_one(backend, repo):
    """What was embedded already is worth keeping if the vocabulary knows it."""
    await backend.indexing.index(str(repo))
    name = backend.storage.collection_name(str(repo))
    await backend.storage.store_metadata(name, str(repo), indexing_in_progress=True)
    backend.embedder.embed_all = AsyncMock(side_effect=AssertionError)
    assert await backend.indexing.index(str(repo), force=True) == (0, 0, None)
    assert (await backend.storage.get_metadata(name))["indexing_in_progress"] is False


async def test_lost_vocabulary_of_one_codebase_does_not_block_the_others(backend, repo, tmp_path):
    """Every search waits for interrupted writes to be recovered, and this one cannot be."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "b.py").write_text("def retry_elsewhere(): pass\n")
    await backend.indexing.index(str(repo))
    journal = backend.indexing._journal
    journal.mark(backend.storage.collection_name(str(repo)), str(repo), "index")
    backend.vocab.close()
    backend.open_vocabulary("deleted_without_the_journal.db")
    backend.indexing._journal = journal

    assert "retry_elsewhere" in await code_search("retry", str(other))
    with pytest.raises(VocabularyMismatchError):
        await backend.indexing.index(str(repo))
    await backend.indexing.index(str(repo), force=True)
    assert "retry_request" in await code_search("retry", str(repo))


# --------------------------------------------------------------------------- #
# Failures of the file system
# --------------------------------------------------------------------------- #


async def test_files_of_an_unreadable_directory_stay_in_the_index(backend, repo, monkeypatch):
    """One failure of a disk or a network share used to delete everything below."""
    await backend.indexing.index(str(repo))
    name = backend.storage.collection_name(str(repo))
    before = await backend.storage.get_indexed_files_metadata(name)
    (repo / "srcs" / "other.py").unlink()
    scandir = os.scandir

    def failing(path):
        if str(path) == str(repo / "src" / "net"):
            raise OSError(errno.EIO, "Input/output error", path)
        return scandir(path)

    with monkeypatch.context() as outage:
        outage.setattr(os, "scandir", failing)
        found = await _json(code_search, "retry_request", str(repo))
    assert found["results"][0]["path"] == "src/net/retry.py"
    assert "-1 deleted" in found["notes"][0]
    after = await backend.storage.get_indexed_files_metadata(name)
    assert after == {path: meta for path, meta in before.items() if path != "srcs/other.py"}
    assert backend.registered() == await backend.frequencies(repo)


@pytest.mark.parametrize("name", ["pool.go", "pool.py"])
async def test_method_is_found_by_its_class(name, backend, tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    if name == "pool.go":
        source = "package p\n"
        for kind in ("WorkerPool", "Cache"):
            source += f"type {kind} struct{{}}\nfunc (x *{kind}) Reset() {{}}\n"
    else:
        source = "".join(
            f"class {kind}:\n    def Reset(self): ...\n" for kind in ("WorkerPool", "Cache")
        )
    (root / name).write_text(source)
    for query in ("fn:Reset class:WorkerPool", "class:pool fn:reset empty the queue"):
        found = await _json(code_search, query, str(root))
        assert [r["name"] for r in found["results"]] == ["Reset"]
        assert found["results"][0]["start_line"] == (3 if name == "pool.go" else 2)
    found = await _json(code_search, "struct:WorkerPool", str(root))
    assert [r["name"] for r in found["results"]] == ["WorkerPool"]


async def test_phrase_is_matched_exactly_within_the_filters(backend, repo):
    query = '"return backoff(call)" path:src'
    found = await _json(code_search, query, str(repo), mode="chunk")
    assert {r["path"] for r in found["results"]} == {"src/net/retry.py", "srcs/other.py"}
    found = await _json(code_search, f"{query} -path:srcs", str(repo), mode="chunk", language="PY")
    assert [r["path"] for r in found["results"]] == ["src/net/retry.py"]
    assert (await _json(code_search, '"call backoff" path:src', str(repo)))["results"] == []


async def test_only_direct_members_belong_to_a_class(backend, tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "pool.py").write_text(
        "class Pool:\n    def Reset(self): ...\n    class Inner:\n        def Reset(self): ...\n"
    )
    (root / "Job.cs").write_text("class Job {\n  void Execute() {\n    void Local() { }\n  }\n}\n")
    for query, lines in {
        "fn:Reset class:Pool": [2],
        "fn:Reset class:Inner": [4],
        "fn:Execute class:Job": [2],
        "fn:Local class:Job": [],
    }.items():
        found = await _json(code_search, query, str(root))
        assert [r["start_line"] for r in found["results"]] == lines


async def test_phrase_can_contain_a_quoted_space(backend, tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.py").write_text('def one():\n    return " "\n')
    (root / "b.py").write_text('def two():\n    return "text"\n')
    for query in ('"return " ""', '"return " "" file:*.py'):
        found = await _json(code_search, query, str(root), mode="chunk")
        assert [r["path"] for r in found["results"]] == ["a.py"]
