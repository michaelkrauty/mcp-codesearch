"""Test bootstrap isolates persistence and defaults to unavailable service endpoints."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("explicit_endpoints", [False, True])
def test_bootstrap_isolates_cache_and_service_defaults(tmp_path, explicit_endpoints):
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    sentinel = ambient / "sentinel"
    sentinel.write_text("untouched")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("MCP_CODESEARCH_TEST_")}
    environment.update(
        HOME=str(ambient),
        GIT_DIR=str(ambient),
        https_proxy="http://proxy.invalid",
        VECTOR_CACHE_DIR=str(ambient),
        Vector_Shared_Data_Dir=str(ambient),
        Notes_Dir=str(ambient),
        CodeSearch_Consistency_Namespace="ambient",
        VECTOR_COLLECTION_NAME="shared",
        VECTOR_EMBEDDING_CONFIG=str(sentinel),
        VECTOR_QDRANT_URL="http://ambient.invalid",
        VECTOR_EMBEDDING_URL="http://ambient.invalid",
        Vector_Embedding_Url="http://mixed.invalid",
        VECTOR_QDRANT_API_KEY="ambient",
        Vector_Embedding_Api_Key="ambient",
        Vector_Embedding_Tokenizer_Path=str(sentinel),
        VECTOR_EMBEDDING_DIM="512",
        VECTOR_EMBEDDING_MODEL="ambient",
    )
    if explicit_endpoints:
        environment.update(
            MCP_CODESEARCH_TEST_QDRANT_URL="http://qdrant.invalid/",
            MCP_CODESEARCH_TEST_EMBEDDING_URL="http://embedding.invalid/v1/",
            MCP_CODESEARCH_TEST_EMBEDDING_MODEL="selected",
        )
    script = """
import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import httpx
enabled = "MCP_CODESEARCH_TEST_QDRANT_URL" in os.environ
httpx.get = Mock(return_value=httpx.Response(200))
httpx.post = Mock(return_value=httpx.Response(200, json={"data": [{"embedding": [0.0] * 64}]}))
from tests.conftest import TEST_DATA_DIR
from tests.integration.conftest import requires_full_stack, requires_qdrant
from mcp_codesearch.settings import settings
from vector_core import EmbeddingClient
from vector_core.settings import settings as vector_settings

assert Path.home() == TEST_DATA_DIR
assert "GIT_DIR" not in os.environ and "https_proxy" not in os.environ
assert settings.consistency_namespace is None
for config in (settings, vector_settings):
    assert config.collection_name is None
    assert config.qdrant_api_key is config.embedding_api_key is None
    assert config.embedding_tokenizer_path is None
    assert config.embedding_dim == (64 if enabled else 128)
    assert config.embedding_model == ("selected" if enabled else "")
    assert config.embedding_url == ("http://embedding.invalid" if enabled else "offline://disabled")
    assert config.qdrant_url == ("http://qdrant.invalid" if enabled else "offline://disabled")
assert requires_qdrant.mark.args == requires_full_stack.mark.args == (not enabled,)
if enabled:
    assert httpx.get.called
    assert all(c.args[0] == "http://qdrant.invalid/collections" for c in httpx.get.call_args_list)
    httpx.post.assert_called_once_with("http://embedding.invalid/v1/embeddings",
        json={"model": "selected", "input": "probe"}, timeout=10.0)
else:
    httpx.get.assert_not_called()
    httpx.post.assert_not_called()

async def write_cache():
    async with EmbeddingClient(
        model="isolated-cache-proof", dim=2, profile="raw", cache_namespace="proof"
    ) as client:
        client.resolve_identity = AsyncMock(return_value=client.configured_identity())
        client._embed_prepared_batch = AsyncMock(return_value=[[1.0, 0.0]])
        await client.embed_all(["synthetic input"])
        assert client._cache_path.is_file()
        assert client._cache_path.is_relative_to(TEST_DATA_DIR)

asyncio.run(write_cache())
assert settings.cache_dir == TEST_DATA_DIR / "cache"
assert settings.shared_data_dir == TEST_DATA_DIR / "shared"
assert os.environ["NOTES_DIR"] == str(TEST_DATA_DIR / "notes")
print(json.dumps({"root": str(TEST_DATA_DIR)}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    proof = json.loads(result.stdout)
    assert not Path(proof["root"]).exists()
    assert list(ambient.iterdir()) == [sentinel]
    assert sentinel.read_text() == "untouched"
