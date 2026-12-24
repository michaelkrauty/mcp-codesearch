"""Fixtures for integration tests."""

from dataclasses import asdict, dataclass
from uuid import uuid4

import httpx
import pytest
from qdrant_client.models import PointStruct
from vector_core import sparse_to_qdrant
from vector_core.embeddings.sparse import SparseVector

from mcp_codesearch.settings import settings
from mcp_codesearch.singletons import cleanup_resources, get_storage
from mcp_codesearch.storage.qdrant import QdrantStorage


@dataclass
class FilePoint:
    """Payload of a file-level point."""

    path: str
    abs_path: str
    language: str
    file_hash: str
    summary: str
    line_count: int
    size_bytes: int
    mtime: float = 0.0


@dataclass
class ChunkPoint:
    """Payload of a chunk-level point."""

    path: str
    abs_path: str
    language: str
    file_hash: str
    chunk_type: str
    name: str | None
    start_line: int
    end_line: int
    content: str
    context: str | None


class PointStorage(QdrantStorage):
    """Storage that also writes single points and lists what is indexed."""

    async def _upsert(self, collection, point_id, kind, point, dense, sparse) -> None:
        vector = {"dense": dense, "sparse": sparse_to_qdrant(sparse)}
        payload = {"type": kind, **asdict(point)}
        await self.upsert_batch(
            collection, [PointStruct(id=point_id, vector=vector, payload=payload)]
        )

    async def upsert_file(self, collection, file: FilePoint, dense, sparse) -> None:
        await self._upsert(
            collection, self._point_id("file", file.path), "file", file, dense, sparse
        )

    async def upsert_chunk(
        self, collection, chunk: ChunkPoint, dense, sparse, ordinal: int
    ) -> None:
        point_id = self._point_id("chunk", chunk.path, chunk.start_line, ordinal)
        await self._upsert(collection, point_id, "chunk", chunk, dense, sparse)

    async def get_indexed_files(self, collection) -> dict[str, str]:
        metadata = await self.get_indexed_files_metadata(collection)
        return {path: meta["file_hash"] for path, meta in metadata.items()}


def is_error_result(result) -> bool:
    """Whether a tool reported a failure."""
    return not isinstance(result, str) and result.is_error


def error_contains(result, text: str) -> bool:
    """Whether the message of a failure, or an ordinary result, contains text."""
    message = result if isinstance(result, str) else result.structured_content["error"]["message"]
    return text.lower() in message.lower()


def qdrant_available() -> bool:
    """Check if Qdrant is running."""
    try:
        response = httpx.get(f"{settings.qdrant_url.rstrip('/')}/collections", timeout=2.0)
        return response.status_code == 200
    except Exception:
        return False


requires_qdrant = pytest.mark.skipif(
    not qdrant_available(), reason="Qdrant not available at the configured endpoint"
)


def qdrant_and_embeddings_available() -> bool:
    """Whether the full stack can actually serve these tests.

    The embedding half is checked by embedding something, not by pinging
    /v1/models: a service can list models while rejecting the configured one,
    and only a real response reveals the vector width. That width has to match
    what settings expect, because a mismatch fails every upsert for reasons
    that say nothing about the code under test.
    """
    try:
        if httpx.get(f"{settings.qdrant_url}/collections", timeout=2.0).status_code != 200:
            return False

        response = httpx.post(
            f"{settings.embedding_url.rstrip('/')}/v1/embeddings",
            json={"model": settings.embedding_model, "input": "probe"},
            timeout=10.0,
        )
        if response.status_code != 200:
            return False
        return len(response.json()["data"][0]["embedding"]) == settings.embedding_dim
    except Exception:
        return False


# Tests that index or search for real need both services. Without them the
# work fails at the first embedding call, which says nothing about the code
# under test, so they are skipped rather than failed.
requires_full_stack = pytest.mark.skipif(
    not qdrant_and_embeddings_available(), reason="Qdrant and/or embedding service not available"
)


@pytest.fixture(autouse=True)
async def release_backends():
    """Close connections with the event loop of the test that opened them."""
    yield
    await cleanup_resources()


@pytest.fixture
async def cleanup_scope(monkeypatch):
    """Limit what cleanup_orphans can see to the collections a test names.

    cleanup_orphans deletes every orphaned collection in the configured Qdrant.
    Against a real server that includes collections these tests did not create,
    such as indexes of since-deleted checkouts, so each cleanup test adds the
    collections it may touch and nothing else is listed or deleted.
    """
    storage = await get_storage()
    real_list = storage.list_collections
    visible: set[str] = set()

    async def scoped_list() -> list[str]:
        if not visible:
            return []
        return [name for name in await real_list() if name in visible]

    monkeypatch.setattr(storage, "list_collections", scoped_list)
    return visible


@pytest.fixture
def test_collection_name():
    """Generate unique test collection name."""
    return f"codesearch_test_{uuid4().hex[:12]}"


@pytest.fixture
async def qdrant_storage():
    """Create a storage instance for testing."""
    storage = PointStorage()
    yield storage
    await storage.close()


@pytest.fixture
async def test_collection(qdrant_storage, test_collection_name):
    """Create a test collection and clean up after."""
    await qdrant_storage.create_collection(test_collection_name)
    yield test_collection_name
    try:
        await qdrant_storage.delete_collection(test_collection_name)
    except Exception:
        pass


@pytest.fixture
def sample_dense_vector():
    """Sample dense vector for testing (dimension from settings)."""
    return [0.1] * settings.embedding_dim


@pytest.fixture
def sample_sparse_vector():
    """Sample sparse vector for testing."""
    return SparseVector(
        indices=[0, 5, 10, 15, 100],
        values=[0.5, 0.3, 0.2, 0.15, 0.1],
    )


@pytest.fixture
def sample_file_point():
    """Sample file point for testing."""
    return FilePoint(
        path="src/main.py",
        abs_path="/project/src/main.py",
        language="python",
        file_hash="abc123def456",
        summary="Main module for testing",
        line_count=50,
        size_bytes=1024,
        mtime=1704067200.0,
    )


@pytest.fixture
def sample_chunk_point():
    """Sample chunk point for testing."""
    return ChunkPoint(
        path="src/main.py",
        abs_path="/project/src/main.py",
        language="python",
        file_hash="abc123def456",
        chunk_type="function",
        name="main",
        start_line=10,
        end_line=25,
        content="def main():\n    print('Hello')",
        context=None,
    )
