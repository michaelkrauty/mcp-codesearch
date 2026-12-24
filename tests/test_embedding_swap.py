"""Offline tests for switching embedding profiles and retiring old generations."""

from unittest.mock import AsyncMock

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from vector_core import AsyncSingleton, EmbeddingClient, GlobalVocabulary, async_file_lock
from vector_core.embeddings.client import EmbeddingServiceError
from vector_core.settings import clear_service_settings_cache

from mcp_codesearch import singletons
from mcp_codesearch.services.indexing_service import IndexingService
from mcp_codesearch.settings import settings
from mcp_codesearch.storage.qdrant import QdrantStorage, configured_identity
from mcp_codesearch.tools import collections as collections_tools
from mcp_codesearch.tools import indexing as indexing_tools

PROFILES = """
active = "other"

[servers]
mcp-codesearch = "code"

[profiles.other]
url = "http://other.invalid"
model = "other-model"
dim = 128

[profiles.code]
url = "http://code.invalid"
model = "code-model"
dim = 256
cache_namespace = "code-v1"
query_suffix = " [query]"
document_suffix = " [document]"
"""


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    path = tmp_path / "cache"
    path.mkdir()
    monkeypatch.setenv("VECTOR_CACHE_DIR", str(path))
    clear_service_settings_cache()
    return path


@pytest.fixture
def profile(cache_dir, tmp_path, monkeypatch):
    for name in ("URL", "MODEL", "DIM"):
        monkeypatch.delenv(f"VECTOR_EMBEDDING_{name}", raising=False)
    path = tmp_path / "embedding.toml"
    path.write_text(PROFILES)
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", str(path))
    clear_service_settings_cache()


@pytest.fixture
async def make_service(cache_dir, monkeypatch):
    """Build services that share an in-memory Qdrant, with production file layout."""
    client = AsyncQdrantClient(":memory:")
    vocabularies = []

    def make(model="model-a", embedder=None):
        embedder = embedder or EmbeddingClient(model=model, dim=8, profile="raw")
        storage = QdrantStorage(
            url="http://offline.invalid", identity=embedder.configured_identity()
        )
        storage._core._get_client = AsyncMock(return_value=client)
        storage._core.get_client = AsyncMock(return_value=client)
        vocab = GlobalVocabulary(
            cache_dir / f"codesearch_vocabulary_{storage.identity.fingerprint}.db"
        )
        vocabularies.append(vocab)
        return IndexingService(storage, embedder, vocab)

    yield make
    for vocab in vocabularies:
        vocab.close()
    await client.close()


@pytest.fixture
async def retired(make_service):
    """An active service and an old generation with two collections and an intent."""
    old, active = make_service("model-a"), make_service("model-b")
    names = sorted(old._storage.collection_name(path) for path in ("/one", "/two"))
    for name in names:
        await old._storage.create_collection(name)
    await active._storage.create_collection(active._storage.collection_name("/one"))
    old._journal.mark(names[0], "/one", "index")
    return old, active, names


def test_server_profile_applies_to_settings_client_and_identity(profile):
    assert settings.active_embedding_profile == "code"
    client = EmbeddingClient.from_settings(settings)
    assert (client.model, client.dim, client.base_url) == ("code-model", 256, "http://code.invalid")
    identity = configured_identity()
    assert identity.model == "code-model"
    assert identity.dimension == 256
    assert identity.namespace == "code-v1"
    assert identity.query_suffix == " [query]"
    assert identity.document_suffix == " [document]"


async def test_singleton_embedder_uses_server_profile(profile, monkeypatch):
    monkeypatch.setattr(singletons, "_embedder", AsyncSingleton("test-embedder"))
    embedder = await singletons.get_embedder()
    assert embedder.model == "code-model"
    assert embedder.configured_identity() == configured_identity()


def mismatched_embedder():
    """A client configured for 8 dimensions whose backend returns 4."""

    def respond(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 4}]})

    embedder = EmbeddingClient(
        base_url="http://backend.invalid", model="model-a", dim=8, profile="raw"
    )
    embedder._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return embedder


async def test_dimension_mismatch_leaves_no_collection(make_service, tmp_path):
    service = make_service(embedder=mismatched_embedder())
    root = tmp_path / "repo"
    root.mkdir()
    (root / "one.py").write_text("def alpha():\n    return 1\n")
    with pytest.raises(EmbeddingServiceError, match="(?i)dimension"):
        await service.index(str(root))
    assert await service._storage.list_collections() == []
    assert service._global_vocab.get_codebase_ids() == []
    assert service._journal.list() == []
    await service._embedder._client.aclose()


async def test_failed_validation_keeps_index_on_force(make_service, tmp_path):
    service = make_service()
    name = service._storage.collection_name(str(tmp_path))
    await service._storage.create_collection(name)
    service._embedder.resolve_identity = AsyncMock(side_effect=EmbeddingServiceError("down"))
    with pytest.raises(EmbeddingServiceError, match="down"):
        await service.index(str(tmp_path), force=True)
    assert await service._storage.list_collections() == [name]


@pytest.mark.parametrize("indexed", [False, True])
async def test_index_status_shows_identity_and_profile(
    profile, make_service, tmp_path, monkeypatch, indexed
):
    service = make_service(embedder=EmbeddingClient.from_settings(settings))
    root = tmp_path / "repo"
    root.mkdir()
    if indexed:
        service._embedder.resolve_identity = AsyncMock()
        await service.index(str(root))
    monkeypatch.setattr(singletons, "get_indexing_service", AsyncMock(return_value=service))
    monkeypatch.setattr(singletons, "get_storage", AsyncMock(return_value=service._storage))
    output = await indexing_tools.index_status(str(root))
    assert output.startswith("Codebase:" if indexed else "Not indexed:")
    # An MCP client can call the tool, but not run the command.
    assert ("Run index_codebase" in output) is not indexed and "codesearch index" not in output
    identity = service._storage.identity
    for line in (
        "Model: code-model",
        "Dimension: 256",
        "Namespace: code-v1",
        "Profile: code",
        f"Fingerprint: {identity.fingerprint}",
        f"Document fingerprint: {identity.document_fingerprint}",
    ):
        assert f"  {line}" in output.splitlines()


@pytest.mark.parametrize("fingerprint", ["", "a" * 63, "A" * 64, "g" * 64, "a" * 64 + "\n"])
async def test_retire_rejects_invalid_fingerprint(make_service, fingerprint):
    with pytest.raises(ValueError, match="64 lowercase"):
        await make_service().retire_embedding_generation(fingerprint, dry_run=False)


async def test_retire_refuses_active_generation(retired, monkeypatch, tool_error):
    _old, active, _names = retired
    fingerprint = active._storage.identity.fingerprint
    with pytest.raises(ValueError, match="active"):
        await active.retire_embedding_generation(fingerprint, dry_run=False)
    monkeypatch.setattr(singletons, "get_indexing_service", AsyncMock(return_value=active))
    output = await collections_tools.manage_collections(
        action="retire", fingerprint=fingerprint, dry_run=False
    )
    code, message = tool_error(output)
    assert code == "invalid_input" and message.startswith("Cannot retire the active")
    assert len(await active._storage.list_collections()) == 1


async def test_retire_dry_run_changes_nothing(retired, monkeypatch):
    old, active, names = retired
    fingerprint = old._storage.identity.fingerprint
    result = await active.retire_embedding_generation(fingerprint)
    assert result["dry_run"] and result["collections"] == names
    assert str(old._global_vocab.db_path) in result["vocabulary_files"]
    assert result["journal"] == {"index_intents": 1, "journal_metadata": 1}
    monkeypatch.setattr(singletons, "get_indexing_service", AsyncMock(return_value=active))
    output = await collections_tools.manage_collections(action="retire", fingerprint=fingerprint)
    assert output.startswith("Dry run") and all(name in output for name in names)
    assert sorted(await old._storage.list_collections()) == names
    assert old._global_vocab.db_path.exists()
    assert len(old._journal.list()) == 1


async def test_retire_removes_only_that_generation(retired, cache_dir, monkeypatch):
    old, active, names = retired
    vocab = old._global_vocab.db_path
    old._global_vocab.close()
    sidecars = [cache_dir / f"{vocab.name}{suffix}" for suffix in ("-wal", "-shm", ".lock")]
    for path in sidecars:
        path.touch()
    monkeypatch.setattr(singletons, "get_indexing_service", AsyncMock(return_value=active))
    output = await collections_tools.manage_collections(
        action="retire", fingerprint=old._storage.identity.fingerprint, dry_run=False
    )
    assert output.startswith("Retired") and all(name in output for name in names)
    assert await old._storage.list_collections() == []
    assert not vocab.exists()
    assert [path.exists() for path in sidecars] == [False, False, True]
    counts = active._journal.count_namespace(old._consistency_scope)
    assert counts == {"index_intents": 0, "journal_metadata": 0}
    assert len(await active._storage.list_collections()) == 1
    assert active._global_vocab.db_path.exists()
    assert active._journal.generation() == 0


async def test_retire_leaves_generation_unchanged_when_locked_then_finishes(retired):
    old, active, names = retired
    fingerprint = old._storage.identity.fingerprint
    async with async_file_lock(names[0], shared=True):
        result = await active.retire_embedding_generation(fingerprint, dry_run=False)
    assert result["skipped_collections"] == [names[0]]
    assert result["deleted_collections"] == []
    assert not result["complete"]
    assert sorted(await old._storage.list_collections()) == names
    assert old._global_vocab.db_path.exists()
    assert len(old._journal.list()) == 1
    result = await active.retire_embedding_generation(fingerprint, dry_run=False)
    assert result["complete"]
    assert result["deleted_collections"] == names
    assert await old._storage.list_collections() == []


async def test_retire_keeps_vocabulary_while_generation_is_busy(retired, monkeypatch, tool_error):
    old, active, names = retired
    fingerprint = old._storage.identity.fingerprint
    monkeypatch.setattr(singletons, "get_indexing_service", AsyncMock(return_value=active))
    async with old._consistency_lock(shared=True):
        result = await active.retire_embedding_generation(fingerprint, dry_run=False)
        output = await collections_tools.manage_collections(
            action="retire", fingerprint=fingerprint, dry_run=False
        )
    code, message = tool_error(output)
    assert code == "conflict" and "in use" in message and "nothing deleted" in message
    assert not result["complete"]
    assert result["deleted_collections"] == []
    assert sorted(await old._storage.list_collections()) == names
    assert old._global_vocab.db_path.exists()


async def test_retire_partial_delete_failure_reconciles_vocab_and_records_intent(
    retired, monkeypatch
):
    old, active, names = retired
    fingerprint = old._storage.identity.fingerprint
    # Register both collections in the old generation's vocabulary before closing it.
    old._global_vocab.register_codebase(names[0], [{"alpha", "common"}])
    old._global_vocab.register_codebase(names[1], [{"beta", "common"}])
    old._global_vocab.close()
    gen_before = old._journal.generation()

    real_delete = active._storage.delete_collection

    async def flaky_delete(name: str) -> None:
        if name == names[1]:
            raise RuntimeError("qdrant transient error")
        await real_delete(name)

    monkeypatch.setattr(active._storage, "delete_collection", flaky_delete)
    with pytest.raises(RuntimeError, match="qdrant transient error"):
        await active.retire_embedding_generation(fingerprint, dry_run=False)

    # First collection was unregistered and cleared; generation bumped; second has delete intent.
    assert old._journal.generation() == gen_before + 1
    intents = {intent.collection: intent for intent in old._journal.list()}
    assert names[0] not in intents
    assert names[1] in intents and intents[names[1]].operation == "delete"
    reopened = GlobalVocabulary(db_path=old._global_vocab.db_path, synchronous="FULL")
    try:
        assert names[0] not in reopened.get_codebase_ids()
        assert names[1] not in reopened.get_codebase_ids()
    finally:
        reopened.close()

    # Retrying once Qdrant recovers finishes the retirement cleanly.
    monkeypatch.setattr(active._storage, "delete_collection", real_delete)
    result = await active.retire_embedding_generation(fingerprint, dry_run=False)
    assert result["complete"]
    assert await old._storage.list_collections() == []
    assert not old._global_vocab.db_path.exists()


def test_journal_refuses_to_delete_own_namespace(make_service):
    journal = make_service()._journal
    with pytest.raises(ValueError, match="active"):
        journal.delete_namespace(journal.namespace)
