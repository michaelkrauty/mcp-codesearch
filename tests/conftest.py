"""Shared pytest fixtures for mcp-codesearch tests."""

import atexit
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

# Pydantic matches environment names case-insensitively. Remove every spelling
# before setting defaults, including credentials and persistent data paths.
for key in list(os.environ):
    if key.upper().startswith(("VECTOR_", "CODESEARCH_", "NOTES_", "GIT_")) or key.upper() in {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    }:
        del os.environ[key]

# Stdio subprocesses inherit HOME but not necessarily the service settings.
_TEST_DATA = TemporaryDirectory(prefix="mcp-codesearch-tests-")
TEST_DATA_DIR = Path(_TEST_DATA.name)
atexit.register(_TEST_DATA.cleanup)
_QDRANT_URL = os.environ.get("MCP_CODESEARCH_TEST_QDRANT_URL", "").strip().rstrip("/")
_EMBEDDING_URL = (
    os.environ.get("MCP_CODESEARCH_TEST_EMBEDDING_URL", "").strip().rstrip("/").removesuffix("/v1")
)
_EMBEDDING_MODEL = os.environ.get("MCP_CODESEARCH_TEST_EMBEDDING_MODEL", "").strip()
# An unsupported scheme fails before opening a socket, even on a host with local services.
_OFFLINE = "offline://disabled"
os.environ.update(
    HOME=str(TEST_DATA_DIR),
    XDG_CONFIG_HOME=str(TEST_DATA_DIR / ".config"),
    XDG_CACHE_HOME=str(TEST_DATA_DIR / ".cache"),
    XDG_DATA_HOME=str(TEST_DATA_DIR / ".local/share"),
    GIT_CONFIG_NOSYSTEM="1",
    NOTES_DIR=str(TEST_DATA_DIR / "notes"),
    VECTOR_CACHE_DIR=str(TEST_DATA_DIR / "cache"),
    VECTOR_SHARED_DATA_DIR=str(TEST_DATA_DIR / "shared"),
    VECTOR_EMBEDDING_CONFIG="",
    VECTOR_QDRANT_URL=_QDRANT_URL or _OFFLINE,
    VECTOR_EMBEDDING_MODEL=_EMBEDDING_MODEL,
    VECTOR_EMBEDDING_DOCUMENT_RETRY_TIMEOUT_SECONDS="0",
    VECTOR_EMBEDDING_QUERY_RETRY_TIMEOUT_SECONDS="0",
)


def _probe_embedding_service() -> int | None:
    """Check the selected model and get its width before any settings are cached."""
    if not _EMBEDDING_URL:
        return None
    try:
        response = httpx.post(
            f"{_EMBEDDING_URL}/v1/embeddings",
            json={"model": _EMBEDDING_MODEL, "input": "probe"},
            timeout=10.0,
        )
        if response.status_code != 200:
            return None
        vector = response.json()["data"][0]["embedding"]
        return len(vector) if isinstance(vector, list) and vector else None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, LookupError, TypeError):
        return None


# Never pair a real endpoint with the fallback width used by offline tests.
EMBEDDING_DIM_FROM_SERVICE = _probe_embedding_service()
os.environ["VECTOR_EMBEDDING_URL"] = _EMBEDDING_URL if EMBEDDING_DIM_FROM_SERVICE else _OFFLINE
os.environ["VECTOR_EMBEDDING_DIM"] = str(EMBEDDING_DIM_FROM_SERVICE or 128)

from vector_core import settings as vector_core_settings  # noqa: E402
from vector_core.settings import clear_service_settings_cache  # noqa: E402

# The default settings are read on first use and then kept. Read them now, or the first
# test to use them would keep the environment it had changed for itself.
_ = vector_core_settings.qdrant_url


@pytest.fixture
def tool_error():
    """Unpack the error an MCP tool returned as ``(code, message)``."""

    def unpack(result):
        assert result.is_error is True
        error = result.structured_content["error"]
        assert json.loads(result.content[0].text) == {"error": error}
        return error["code"], error["message"]

    return unpack


@pytest.fixture(autouse=True)
def isolated_embedding_config(monkeypatch):
    """Ignore the host's embedding.toml and settings cached by earlier tests."""
    monkeypatch.setenv("VECTOR_EMBEDDING_CONFIG", "")
    clear_service_settings_cache()
    yield
    clear_service_settings_cache()


@pytest.fixture
def sample_python_code():
    """Sample Python code for testing chunking."""
    return '''"""Module docstring for testing."""

import os
from pathlib import Path

def simple_function(x, y):
    """Add two numbers."""
    return x + y


class Calculator:
    """A simple calculator class."""

    def __init__(self):
        self.value = 0

    def add(self, x):
        """Add to current value."""
        self.value += x
        return self

    def subtract(self, x):
        """Subtract from current value."""
        self.value -= x
        return self


def helper_function():
    """A helper function."""
    pass
'''


@pytest.fixture
def sample_typescript_code():
    """Sample TypeScript code for testing."""
    return """/**
 * Module for handling user operations.
 */

import { User } from "./types";

interface UserService {
    getUser(id: string): Promise<User>;
    updateUser(user: User): Promise<void>;
}

class UserServiceImpl implements UserService {
    async getUser(id: string): Promise<User> {
        // Implementation
        return { id, name: "test" };
    }

    async updateUser(user: User): Promise<void> {
        // Implementation
    }
}

export function createUserService(): UserService {
    return new UserServiceImpl();
}
"""


@pytest.fixture
def sample_rust_code():
    """Sample Rust code for testing."""
    return """//! Crate-level documentation.
//! This module handles data processing.

use std::io;

/// A data processor struct.
pub struct Processor {
    buffer: Vec<u8>,
}

impl Processor {
    /// Create a new processor.
    pub fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    /// Process the input data.
    pub fn process(&mut self, data: &[u8]) -> io::Result<()> {
        self.buffer.extend_from_slice(data);
        Ok(())
    }
}

fn helper() {
    // Internal helper
}
"""


@pytest.fixture
def temp_codebase(tmp_path):
    """Create a temporary codebase for integration tests."""
    # Create directory structure
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    # Python file
    (src_dir / "main.py").write_text('''"""Main module."""

def main():
    """Entry point."""
    print("Hello, World!")

if __name__ == "__main__":
    main()
''')

    # TypeScript file
    (src_dir / "utils.ts").write_text("""/**
 * Utility functions.
 */

export function formatDate(date: Date): string {
    return date.toISOString();
}

export function parseNumber(s: string): number {
    return parseInt(s, 10);
}
""")

    # Tests directory
    test_dir = tmp_path / "tests"
    test_dir.mkdir()

    (test_dir / "test_main.py").write_text('''"""Tests for main module."""

def test_main():
    assert True
''')

    # Track collection name for cleanup
    from mcp_codesearch.storage.qdrant import collection_name  # noqa: PLC0415

    col_name = collection_name(str(tmp_path.resolve()))

    yield tmp_path

    if not _QDRANT_URL:
        return

    # Cleanup: Delete Qdrant collection
    import asyncio  # noqa: PLC0415

    try:
        from mcp_codesearch.storage.qdrant import QdrantStorage  # noqa: PLC0415

        storage = QdrantStorage(url=_QDRANT_URL)

        async def cleanup():
            try:
                await storage.delete_collection(col_name)
            except Exception:
                pass
            await storage.close()

        asyncio.run(cleanup())
    except Exception:
        pass  # Collection may not exist


@pytest.fixture
def empty_file_content():
    """Empty file content for edge case testing."""
    return ""


@pytest.fixture
def large_class_code():
    """Python class with many methods for testing class overview generation."""
    methods = "\n\n".join(
        [
            f'''    def method_{i}(self, arg):
        """Method {i} docstring."""
        return arg * {i}'''
            for i in range(30)
        ]
    )

    return f'''"""Large class module."""

class LargeClass:
    """A class with many methods."""

{methods}
'''
