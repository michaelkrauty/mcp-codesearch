"""Configuration via environment variables."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from vector_core.settings import VectorCoreSettingsMixin


class CodeSearchSettings(VectorCoreSettingsMixin, BaseSettings):
    """Code-search specific settings.

    Inherits vector-core settings (embedding_url, qdrant_url, etc.) via mixin.
    """

    model_config = SettingsConfigDict(env_prefix="CODESEARCH_")

    # Selects this server's [servers] entry in the shared embedding profile file
    embedding_service_name: ClassVar[str | None] = "mcp-codesearch"

    # Tree-sitter / AST chunking settings
    class_split_threshold: int = 50  # Classes larger than this get overview + methods
    chunk_min_lines: int = 10  # Merge adjacent chunks smaller than this
    chunk_max_lines: int = 500  # Maximum lines per fallback chunk
    chunk_overlap_lines: int = 25  # Lines of overlap between fallback chunks

    # Code file extensions to index
    code_extensions: set[str] = {
        ".py",
        ".ipynb",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".scala",
        ".cs",
        ".vue",
        ".svelte",
        ".md",
        ".sql",
        ".sh",
        ".yaml",
        ".yml",
        ".json",
        ".toml",
        ".html",
        ".css",
        ".scss",
    }

    # Qdrant tuning
    upsert_concurrency: int = 1  # Max concurrent upsert batches (1 for stability)
    upsert_batch_timeout: float = 300.0  # Timeout for batch upsert operations (5 minutes)
    consistency_namespace: str | None = None  # Override cross-process journal/lock identity

    # Length discount of keyword (BM25) document weights, from 0 (none) to 1. It is
    # below vector-core's 0.75 because constants are defined in long blocks, which a
    # strong discount ranks behind the short functions that only use them.
    bm25_b: float = Field(default=0.4, ge=0, le=1)

    # Search result cache settings
    search_cache_max_size: int = 100  # Maximum cached search results
    search_cache_ttl_seconds: float = 300.0  # Cache TTL (5 minutes)
    search_cache_eviction_ratio: float = 0.2  # Fraction to evict when full

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> CodeSearchSettings:
        """Validate chunk settings to prevent invalid configurations."""
        if self.chunk_min_lines >= self.chunk_max_lines:
            raise ValueError(
                f"chunk_min_lines ({self.chunk_min_lines}) must be less than "
                f"chunk_max_lines ({self.chunk_max_lines})"
            )
        if self.chunk_overlap_lines >= self.chunk_max_lines:
            raise ValueError(
                f"chunk_overlap_lines ({self.chunk_overlap_lines}) must be less than "
                f"chunk_max_lines ({self.chunk_max_lines})"
            )
        return self


settings = CodeSearchSettings()


# Path preferences, added to scores after the best semantic hit is scaled to 1.
# Neighboring hits that both searches found are about 0.016 apart there, as RRF counts
# ranks from 60, so 0.02 is worth little more than one place. Exact matches are whole
# points apart, and only reordered within their tier.
PATH_BOOST_PATTERNS: dict[str, float] = {
    # Source code
    "src/": 0.02,
    "lib/": 0.015,
    "core/": 0.015,
    "app/": 0.01,
    "pkg/": 0.01,
    # Tests, mocks and fixtures
    "test/": -0.02,
    "tests/": -0.02,
    "__test__/": -0.03,
    ".test.": -0.02,
    ".spec.": -0.02,
    "_test.": -0.02,
    "test_": -0.015,
    "mock/": -0.03,
    "mocks/": -0.03,
    "fixture": -0.035,
    "fixtures/": -0.035,
    # Vendored and generated code
    "vendor/": -0.05,
    "third_party/": -0.05,
    "generated/": -0.06,
    ".gen.": -0.05,
    ".pb.": -0.04,  # Protocol buffers
    "_pb2.": -0.04,
    # Examples
    "example/": -0.01,
    "examples/": -0.01,
    "sample/": -0.01,
}

# Bound on the total in either direction. Where both searches agree on the order, the
# best hit stays among the first ten even if it loses this much and all others gain it.
PATH_BOOST_MAX: float = 0.06
