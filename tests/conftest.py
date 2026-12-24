"""Shared pytest fixtures for mcp-codesearch tests."""

import atexit
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# Isolate persistence before settings imports; live services require explicit opt-in.
_TEST_DATA = TemporaryDirectory(prefix="mcp-codesearch-tests-")
TEST_DATA_DIR = Path(_TEST_DATA.name)
atexit.register(_TEST_DATA.cleanup)
for variable, directory in (
    ("VECTOR_CACHE_DIR", "cache"),
    ("VECTOR_SHARED_DATA_DIR", "shared"),
    ("NOTES_DIR", "notes"),
):
    os.environ[variable] = str(TEST_DATA_DIR / directory)
os.environ["VECTOR_EMBEDDING_CONFIG"] = ""  # Never read the host's embedding.toml
os.environ.setdefault("VECTOR_EMBEDDING_URL", "http://127.0.0.1:1")
os.environ.setdefault("VECTOR_QDRANT_URL", "http://127.0.0.1:1")
# Simulated outages must fail at once instead of being retried for up to ten minutes.
for role in ("DOCUMENT", "QUERY"):
    os.environ[f"VECTOR_EMBEDDING_{role}_RETRY_TIMEOUT_SECONDS"] = "0"

# Settings read the environment once, at import, and an unset embedding
# dimension leaves collection creation raising "embedding_dim not yet
# initialized" for any test that stores a vector. The suite therefore needs a
# dimension established before anything imports the settings object, which is
# why this runs at the top of the root conftest.
#
# It cannot simply be a constant. Leaving the dimension unset is what lets the
# library auto-detect it from the first embedding call, so hardcoding one would
# silently pin the suite to a width the configured service may not return, and
# every collection built from it would be incompatible. So: ask the service.
# One request settles both questions this suite needs answered — whether the
# service is usable at all, and how wide its vectors are.

_FALLBACK_EMBEDDING_DIM = 128


def _probe_embedding_service() -> int | None:
    """Return the configured service's embedding width, or None if unusable.

    Deliberately a real embedding request rather than a liveness ping: a
    service can serve /v1/models while rejecting the configured model, and a
    ping cannot report a dimension. Any failure means the full-stack tests
    could not have run anyway.
    """
    url = os.environ.get("VECTOR_EMBEDDING_URL", "http://localhost:8080")
    model = os.environ.get("VECTOR_EMBEDDING_MODEL", "")
    try:
        import httpx  # noqa: PLC0415

        response = httpx.post(
            f"{url.rstrip('/')}/v1/embeddings",
            json={"model": model, "input": "probe"},
            timeout=10.0,
        )
        if response.status_code != 200:
            return None
        return len(response.json()["data"][0]["embedding"]) or None
    except Exception:
        return None


# Exposed so the integration conftest can gate on a service that genuinely
# embeds, rather than one that merely answers a health check.
EMBEDDING_DIM_FROM_SERVICE = (
    None if os.environ.get("VECTOR_EMBEDDING_DIM") else _probe_embedding_service()
)

# An explicitly exported dimension always wins: a developer pointing the suite
# at a specific service has already said what width to expect.
os.environ.setdefault(
    "VECTOR_EMBEDDING_DIM",
    str(EMBEDDING_DIM_FROM_SERVICE or _FALLBACK_EMBEDDING_DIM),
)

import pytest  # noqa: E402 - must follow the environment default above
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

    # Cleanup: Delete Qdrant collection
    import asyncio  # noqa: PLC0415

    try:
        from mcp_codesearch.storage.qdrant import QdrantStorage  # noqa: PLC0415

        storage = QdrantStorage()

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
