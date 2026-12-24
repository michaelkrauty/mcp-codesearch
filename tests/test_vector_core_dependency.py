from __future__ import annotations

import tomllib
from pathlib import Path

import mcp_codesearch

ROOT = Path(__file__).resolve().parents[1]


def test_vector_core_dependency_is_pinned() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]

    vector_specs = [dep for dep in dependencies if dep.startswith("vector-core @ git+")]

    assert vector_specs == [
        "vector-core @ git+https://github.com/michaelkrauty/vector-core.git@v2.0.0"
    ]

    uv_sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    assert uv_sources.get("vector-core", {}).get("tag") == "v2.0.0"


def test_readme_install_example_uses_current_vector_core_pin() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "vector-core.git@v2.0.0" in readme
    assert "vector-core.git@v1" not in readme


def test_changelog_starts_with_the_project_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    assert changelog.partition("## [")[2].startswith(f"{mcp_codesearch.__version__}] - ")


def test_runtime_version_matches_project_metadata() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert mcp_codesearch.__version__ == pyproject["project"]["version"]


def test_tree_sitter_language_pack_is_bounded_below_v1() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]

    tslp_specs = [dep for dep in dependencies if dep.startswith("tree-sitter-language-pack")]
    assert tslp_specs == ["tree-sitter-language-pack>=0.13.0,<1"]
