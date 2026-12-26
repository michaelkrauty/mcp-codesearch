"""Tests for query planning and execution."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from vector_core import SparseVector

from mcp_codesearch.search.preprocess import ParsedQuery, preprocess_query
from mcp_codesearch.search.query import (
    QueryType,
    _apply_path_boost,
    _filter_by_parsed_query,
    _merge_results,
    _normalize_scores,
    _plan_query,
    path_filter,
    search_codebase,
)
from mcp_codesearch.storage.qdrant import SearchResult


class TestQueryPlanner:
    """Tests for query type classification and planning."""

    def test_name_only_function(self):
        _, parsed = preprocess_query("fn:handleRequest")
        plan = _plan_query("fn:handleRequest", parsed)

        assert plan.query_type == QueryType.NAME_ONLY
        assert plan.name_filter == "handleRequest"
        assert plan.skip_embedding is True

    def test_name_only_class(self):
        _, parsed = preprocess_query("class:UserService")
        plan = _plan_query("class:UserService", parsed)

        assert plan.query_type == QueryType.NAME_ONLY
        assert plan.name_filter == "UserService"
        assert plan.skip_embedding is True

    def test_name_semantic(self):
        _, parsed = preprocess_query("fn:validate input data")
        plan = _plan_query("fn:validate input data", parsed)

        assert plan.query_type == QueryType.NAME_SEMANTIC
        assert plan.name_filter == "validate"
        assert plan.skip_embedding is False

    def test_semantic_query(self):
        _, parsed = preprocess_query("error handling code")
        plan = _plan_query("error handling code", parsed)

        assert plan.query_type == QueryType.SEMANTIC
        assert plan.name_filter is None
        assert plan.skip_embedding is False

    def test_exact_phrase(self):
        query = '"exact phrase match"'
        _, parsed = preprocess_query(query)
        plan = _plan_query(query, parsed)

        assert plan.query_type == QueryType.EXACT_PHRASE
        assert plan.skip_embedding is True
        assert "exact phrase match" in plan.search_text


class TestPathBoosting:
    """Tests for path-based score boosting."""

    def _make_result(self, path: str, score: float) -> SearchResult:
        return SearchResult(
            path=path,
            score=score,
            point_type="chunk",
            language="python",
            summary=None,
            line_count=None,
            chunk_type="function",
            name="test",
            start_line=1,
            end_line=10,
            content="test content",
        )

    def test_src_boost(self):
        results = [self._make_result("src/main.py", 0.5)]
        boosted = _apply_path_boost(results)

        # src/ should boost score
        assert boosted[0].score > 0.5

    def test_test_demotion(self):
        results = [self._make_result("tests/test_main.py", 0.5)]
        boosted = _apply_path_boost(results)

        # tests/ should demote score
        assert boosted[0].score < 0.5

    def test_vendored_code_is_demoted_most(self):
        paths = ["src/a.py", "scripts/a.py", "tests/test_a.py", "vendor/a.py"]
        boosted = _apply_path_boost([self._make_result(path, 0.5) for path in reversed(paths)])
        assert [r.path for r in boosted] == paths

    def test_reorders_only_near_ties(self):
        """One place apart, source code comes first; well apart, relevance decides."""
        second = 61 / 62  # RRF score of the second hit, relative to that of the first
        for score, first in ((second, "src/main.py"), (0.8, "tests/test_main.py")):
            boosted = _apply_path_boost(
                [
                    self._make_result("tests/test_main.py", 1.0),
                    self._make_result("src/main.py", score),
                ]
            )
            assert boosted[0].path == first

    def test_even_the_worst_path_keeps_the_best_hit_among_the_first_ten(self):
        """Path preferences of up to 0.3 used to decide between RRF scores below 0.03."""
        best = "vendor/generated/tests/fixtures/mocks/test_x.pb.gen.go"
        others = [f"src/lib/core/app/pkg/{i}.py" for i in range(2, 51)]
        paths = enumerate([best, *others], 1)
        hits = [self._make_result(path, 1.8 / (60 + rank)) for rank, path in paths]
        ranked = _apply_path_boost(_normalize_scores(hits))
        assert [r.path for r in ranked].index(best) < 10

    def test_exact_match_tiers_survive_boost(self):
        """Exact-match score tiers (name=3.0/summary=2.0/content=1.0) must not
        be clamped into a tie; sort must order by tier, not arrival order."""
        # Reverse arrival order: content tier first, name tier last
        results = [
            self._make_result("lib/content_hit.py", 1.0),
            self._make_result("lib/summary_hit.py", 2.0),
            self._make_result("lib/name_hit.py", 3.0),
        ]
        boosted = _apply_path_boost(results)

        assert [r.path for r in boosted] == [
            "lib/name_hit.py",
            "lib/summary_hit.py",
            "lib/content_hit.py",
        ]
        # Scores above 1.0 must be preserved (normalization happens later)
        assert boosted[0].score > boosted[1].score > boosted[2].score
        assert boosted[0].score > 1.0

    def test_demoted_exact_name_match_outranks_boosted_content_match(self):
        """A name-tier exact match in a demoted test path must still outrank
        a content-tier match in a boosted src path."""
        results = [
            self._make_result("src/incidental.py", 1.0),  # content tier, boosted
            self._make_result("tests/test_target.py", 3.0),  # name tier, demoted
        ]
        boosted = _apply_path_boost(results)

        assert boosted[0].path == "tests/test_target.py"
        assert boosted[0].score > boosted[1].score


class TestScoreNormalization:
    """Tests for score normalization."""

    def _make_result(self, score: float) -> SearchResult:
        return SearchResult(
            path="test.py",
            score=score,
            point_type="chunk",
            language="python",
            summary=None,
            line_count=None,
            chunk_type="function",
            name="test",
            start_line=1,
            end_line=10,
            content="test content",
        )

    def test_normalization_range(self):
        results = [
            self._make_result(2.5),
            self._make_result(1.5),
            self._make_result(0.5),
        ]
        normalized = _normalize_scores(results)

        # All scores should be in 0-1 range
        for r in normalized:
            assert 0.0 <= r.score <= 1.0

        # Top score should be 1.0
        assert normalized[0].score == 1.0

    def test_empty_results(self):
        normalized = _normalize_scores([])
        assert normalized == []

    def test_zero_scores(self):
        results = [self._make_result(0.0)]
        normalized = _normalize_scores(results)
        assert normalized[0].score == 0.0


class TestResultFiltering:
    """Tests for query-based result filtering."""

    def _make_result(self, path: str, name: str | None = None) -> SearchResult:
        return SearchResult(
            path=path,
            score=0.5,
            point_type="chunk",
            language="python",
            summary=None,
            line_count=None,
            chunk_type="function",
            name=name,
            start_line=1,
            end_line=10,
            content="test content",
        )

    def test_path_prefix_filter(self):
        parsed = ParsedQuery(text="", path_prefix="src/", exclude_paths=[])
        results = [
            self._make_result("src/main.py"),
            self._make_result("tests/test.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].path == "src/main.py"

    def test_path_prefix_matches_mid_path_component(self):
        """path:embeddings should match directories containing 'embeddings'"""
        parsed = ParsedQuery(text="", path_prefix="embeddings", exclude_paths=[])
        results = [
            self._make_result("src/mcp_codesearch/embeddings/client.py"),
            self._make_result("src/mcp_codesearch/embeddings/sparse.py"),
            self._make_result("src/mcp_codesearch/server.py"),
            self._make_result("tests/test_embeddings.py"),  # filename match, not dir
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Only matches directory components, not filenames
        assert len(filtered) == 2
        paths = [r.path for r in filtered]
        assert "src/mcp_codesearch/embeddings/client.py" in paths
        assert "src/mcp_codesearch/embeddings/sparse.py" in paths
        # test_embeddings.py should NOT match (embeddings is in filename, not dir)
        assert "tests/test_embeddings.py" not in paths

    def test_path_prefix_matches_partial_component(self):
        """path:mcp should match src/mcp_codesearch/..."""
        parsed = ParsedQuery(text="", path_prefix="mcp", exclude_paths=[])
        results = [
            self._make_result("src/mcp_codesearch/server.py"),
            self._make_result("src/other/module.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].path == "src/mcp_codesearch/server.py"

    def test_path_prefix_still_matches_from_start(self):
        """path:src should still work as prefix from start"""
        parsed = ParsedQuery(text="", path_prefix="src", exclude_paths=[])
        results = [
            self._make_result("src/main.py"),
            self._make_result("tests/test.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].path == "src/main.py"

    def test_path_exclude_filter(self):
        parsed = ParsedQuery(text="", exclude_paths=["test"])
        results = [
            self._make_result("src/main.py"),
            self._make_result("tests/test.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].path == "src/main.py"

    def test_function_name_filter(self):
        parsed = ParsedQuery(text="", function_name="handle")
        results = [
            self._make_result("a.py", "handleRequest"),
            self._make_result("b.py", "process"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].name == "handleRequest"

    def test_file_pattern_exact_filename(self):
        """file:db.py keeps src/db.py and drops src/db_pool.py."""
        parsed = ParsedQuery(text="", file_pattern="db.py")
        results = [
            self._make_result("src/db.py"),
            self._make_result("src/db_pool.py"),
            self._make_result("src/other/db.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert [r.path for r in filtered] == ["src/db.py", "src/other/db.py"]

    def test_file_pattern_glob(self):
        """file:*.sql matches by glob against the filename component."""
        parsed = ParsedQuery(text="", file_pattern="*.sql")
        results = [
            self._make_result("migrations/001_init.sql"),
            self._make_result("src/db.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].path == "migrations/001_init.sql"

    def test_file_pattern_case_insensitive(self):
        parsed = ParsedQuery(text="", file_pattern="DB.PY")
        results = [self._make_result("src/db.py")]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1

    def test_file_pattern_combined_with_path_prefix(self):
        parsed = ParsedQuery(text="", file_pattern="*.py", path_prefix="src")
        results = [
            self._make_result("src/db.py"),
            self._make_result("src/schema.sql"),
            self._make_result("tests/test_db.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].path == "src/db.py"


class TestResultMerging:
    """Tests for result merging."""

    def _make_result(self, path: str, line: int, score: float) -> SearchResult:
        return SearchResult(
            path=path,
            score=score,
            point_type="chunk",
            language="python",
            summary=None,
            line_count=None,
            chunk_type="function",
            name="test",
            start_line=line,
            end_line=line + 10,
            content="test content",
        )

    def test_exact_matches_come_first_and_once(self):
        exact = [self._make_result("a.py", 1, 3.0), self._make_result("b.py", 1, 1.0)]
        semantic = [self._make_result("c.py", 1, 1.0), self._make_result("a.py", 1, 0.8)]
        merged = _merge_results(exact, semantic)
        assert [r.path for r in merged] == ["a.py", "b.py", "c.py"]

    def test_tiers_stay_apart_whatever_the_path(self):
        """The best semantic hit scores 1, as much as a match in the content."""
        exact = [
            self._make_result("vendor/generated/name.py", 1, 3.0),
            self._make_result("vendor/generated/summary.py", 1, 2.0),
            self._make_result("vendor/generated/content.py", 1, 1.0),
        ]
        semantic = [self._make_result("src/lib/core/best.py", 1, 1.0)]
        # The lowest tiers are also the most relevant ones here.
        semantic += [
            self._make_result("vendor/generated/content.py", 1, 0.99),
            self._make_result("vendor/generated/summary.py", 1, 0.5),
        ]
        ranked = _apply_path_boost(_merge_results(exact, semantic))
        assert [r.path.rpartition("/")[2] for r in ranked] == [
            "name.py",
            "summary.py",
            "content.py",
            "best.py",
        ]

    def test_relevance_orders_matches_of_the_same_tier(self):
        """They came in the order of their random IDs, whatever else the query said."""
        exact = [self._make_result(f"{name}.py", 1, 3.0) for name in ("other", "good", "best")]
        semantic = [self._make_result("best.py", 1, 1.0), self._make_result("good.py", 1, 0.6)]
        ranked = _apply_path_boost(_merge_results(exact, semantic))
        assert [r.path for r in ranked] == ["best.py", "good.py", "other.py"]


class TestSearchCodebase:
    """Tests for search_codebase function execution paths."""

    @staticmethod
    def _hit(path: str = "src/a.py", score: float = 1.8 / 61, **fields) -> SearchResult:
        values = {"point_type": "chunk", "language": "python", "chunk_type": "function"}
        values |= {"start_line": 1, "end_line": 9, "name": "f", "content": "code", **fields}
        return SearchResult(path=path, score=score, **values)

    @staticmethod
    async def _search(query, *, hybrid=(), exact=(), indices=(0, 1), **options):
        """Search with these stored results; returns the hits and the mocked storage."""
        storage = MagicMock()
        storage.hybrid_search = AsyncMock(side_effect=lambda **_: [r.model_copy() for r in hybrid])
        storage.exact_match_search = AsyncMock(
            side_effect=lambda **_: [r.model_copy() for r in exact]
        )
        storage.rollup_files = AsyncMock(side_effect=lambda _collection, results: results)
        storage._ensure_text_indexes = AsyncMock(return_value=True)
        embedder = MagicMock()
        embedder.embed_single_cached = AsyncMock(return_value=[0.1])
        vocab = MagicMock()
        vocab.vectorize_query.return_value = SparseVector(list(indices), [1.0] * len(indices))
        found = await search_codebase(query, "/test", storage, embedder, vocab, **options)
        return found, storage

    async def test_exact_phrase_skips_the_semantic_search(self):
        found, storage = await self._search('"exact phrase"', exact=[self._hit(score=1.0)])
        assert storage.exact_match_search.await_args.kwargs["query"] == "exact phrase"
        storage.hybrid_search.assert_not_called()
        assert len(found) == 1

    async def test_exact_phrase_preserves_quotes_and_ignores_inline_filters(self):
        text = 'use path:src and "fn:f"'
        found, storage = await self._search(f'\t"{text}"\n', exact=[self._hit("readme.md")])
        assert storage.exact_match_search.await_args.kwargs["query"] == text
        assert [r.path for r in found] == ["readme.md"]

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("fn:Widget", "method"),
            ("class:Widget", "struct"),
            ("type:Widget scope:impl", "struct"),
        ],
    )
    async def test_name_filters_respect_the_kind_of_definition(self, query, expected):
        hits = [
            self._hit(f"{kind}.py", name="Widget", chunk_type=kind) for kind in ("method", "struct")
        ]
        found, storage = await self._search(query, exact=hits)
        assert [r.chunk_type for r in found] == [expected]
        assert storage.exact_match_search.await_args.kwargs["mode"] == "chunk"

    async def test_name_with_text_merges_both_searches(self):
        found, storage = await self._search(
            "fn:validate input data",
            exact=[self._hit("src/main.py", 3.0, name="validate")],
            hybrid=[self._hit("src/other.py", name="validate_all")],
        )
        storage.exact_match_search.assert_awaited_once()
        storage.hybrid_search.assert_awaited_once()
        assert [r.path for r in found] == ["src/main.py", "src/other.py"]

    @pytest.mark.parametrize(
        "query",
        [
            "how are failed requests retried",
            "error handling",
            "QdrantStorage hybrid_search",
            "std::vector",
            "a.b.c",
            "retry path:src",  # one word, but its text is not all of the query
        ],
    )
    async def test_semantic_queries_scan_nothing(self, query):
        """RRF scores never reach the old threshold of 0.3, so every query of several
        words also scanned the whole collection for its exact text, in vain."""
        _found, storage = await self._search(query, hybrid=[self._hit()])
        calls = storage.exact_match_search.await_args_list
        assert all(call.kwargs.get("names_only") for call in calls)
        assert bool(calls) is (query == "retry path:src")

    @pytest.mark.parametrize("query", ["retry", "UserService", "MAX_RETRIES", "_private", "naïve"])
    async def test_one_word_also_looks_up_a_definition(self, query):
        """Hybrid search ranks a definition like any other mention of its name."""
        usages = [self._hit(f"src/use{i}.py", 1.8 / (60 + i)) for i in range(1, 6)]
        definition = self._hit("src/define.py", 3.0, name=query)
        found, storage = await self._search(query, hybrid=usages, exact=[definition])
        assert storage.exact_match_search.await_args.kwargs["names_only"] is True
        assert [r.path for r in found[:2]] == ["src/define.py", "src/use1.py"]

    @pytest.mark.parametrize(
        ("hybrid", "indices"),
        [((), (0, 1)), ("hit", ()), ((), ())],
        ids=["no hits", "no known word", "neither"],
    )
    async def test_literal_text_is_the_last_resort(self, hybrid, indices):
        """Such as an operator, which no word of the vocabulary stands for."""
        literal = self._hit("src/literal.py", 1.0)
        found, storage = await self._search(
            "=> =>", hybrid=[self._hit()] if hybrid else [], exact=[literal], indices=indices
        )
        call = storage.exact_match_search.await_args.kwargs
        assert call["query"] == "=> =>" and "names_only" not in call
        assert found[0].path == "src/literal.py"

    async def test_rrf_scores_are_scaled_before_path_preferences(self):
        """A test both searches found loses a place or two, not to every source file."""
        hybrid = [self._hit("tests/test_retry.py", 1.8 / 61)]
        hybrid += [self._hit(f"src/{i}.py", 1.0 / (60 + i)) for i in range(1, 15)]
        found, _storage = await self._search("retry with backoff", hybrid=hybrid)
        assert found[0].path == "tests/test_retry.py"
        assert found[0].score == 1.0 and 0.5 < found[1].score < 0.65

    @pytest.mark.parametrize(
        ("query", "options", "rank"),
        [
            ("cls:Foo", {}, True),
            ("cls:Foo path:src", {}, True),
            ("cls:Foo -path:test", {}, True),
            ("cls:Foo", {"path_prefix": "src"}, True),
            ("cls:Foo scope:test", {}, False),
            ("cls:Foo", {"mode": "file"}, False),
        ],
    )
    async def test_exact_matches_are_ranked_if_the_scan_applies_every_filter(
        self, query, options, rank
    ):
        """Ranking first and filtering later could cut off every match that is wanted,
        so a filter must either be part of the scan or turn ranking off."""
        _found, storage = await self._search(query, **options)
        call = storage.exact_match_search.await_args.kwargs
        assert call["rank"] is rank
        if "path" in query or options.get("path_prefix"):
            assert call["path_predicate"]("src/a.py")
            assert not call["path_predicate"]("test/b.py")

    async def test_prefix_constrains_retrieval(self):
        """Otherwise the hits in it could all rank below the candidates retrieved."""
        paths = ("lib/mysrc/b.py", "src/my_app/a.py", "src/my_apps/c.py")
        found, storage = await self._search(
            "error handling",
            hybrid=[self._hit(path) for path in paths],
            path_prefix="src/my_app",
        )
        assert [r.path for r in found] == ["src/my_app/a.py"]
        call = storage.hybrid_search.await_args.kwargs
        assert call["path_text_tokens"] == ["src", "my", "app"] and call["limit"] == 100


class TestPathFilter:
    """``--prefix`` is a path prefix, while ``path:`` matches part of the directories."""

    @pytest.mark.parametrize(
        ("path", "prefix", "operator"),
        [
            ("src/a.py", True, True),
            ("src/deep/a.py", True, True),
            ("lib/mysrc/b.py", False, True),
            ("tests/src_helpers/c.py", False, True),
            ("src_old/d.py", False, True),
            ("vendor/src/e.py", False, True),
            ("lib/src.py", False, False),
            ("src", True, False),
        ],
    )
    def test_prefix_and_path_operator(self, path, prefix, operator):
        by_prefix = path_filter(ParsedQuery(text=""), "src")
        by_operator = path_filter(ParsedQuery(text="", path_prefix="src"))
        assert (by_prefix(path), by_operator(path)) == (prefix, operator)

    def test_prefix_can_be_a_file_or_several_components(self):
        only = path_filter(ParsedQuery(text=""), "src/app/a.py")
        assert only("src/app/a.py") and not only("src/app/a.pyi")
        below = path_filter(ParsedQuery(text=""), "src/app")
        assert below("src/app/a.py") and not below("src/apple/a.py")

    def test_path_operator_can_end_within_a_component(self):
        admits = path_filter(ParsedQuery(text="", path_prefix="src/mcp"))
        assert admits("src/mcpx/a.py") and admits("lib/src/mcp_x/a.py")
        assert not admits("src/lib/mcp/a.py") and not admits("mysrc/mcp/a.py")
        assert not admits("src/mcp.py")

    def test_every_constraint_must_hold(self):
        parsed = ParsedQuery(text="", path_prefix="app", file_pattern="*.py", exclude_paths=["gen"])
        admits = path_filter(parsed, "src")
        assert admits("src/app/A.PY")
        for path in ("app/a.py", "src/a.py", "src/app/a.rs", "src/app/gen/a.py"):
            assert not admits(path)

    def test_no_constraint_needs_no_filter(self):
        assert path_filter(ParsedQuery(text="")) is None


class TestFilterByParsedQueryEdgeCases:
    """Tests for edge cases in _filter_by_parsed_query."""

    def _make_result(self, path, name=None, chunk_type=None):
        return SearchResult(
            path=path,
            score=0.5,
            point_type="chunk",
            language="python",
            summary=None,
            line_count=10,
            chunk_type=chunk_type,
            name=name,
            start_line=1,
            end_line=10,
            content="test content",
        )

    def test_path_prefix_substring_in_component(self):
        """path:code should match mcp_codesearch (line 173 - substring match)."""
        parsed = ParsedQuery(text="", path_prefix="code", exclude_paths=[])
        results = [
            self._make_result("src/mcp_codesearch/server.py"),
            self._make_result("src/other/module.py"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # "code" is substring of "mcp_codesearch" (line 173)
        assert len(filtered) == 1
        assert filtered[0].path == "src/mcp_codesearch/server.py"

    def test_class_name_filter(self):
        """class:Foo should filter by class name (lines 187-188)."""
        parsed = ParsedQuery(text="", class_name="Service", exclude_paths=[])
        results = [
            self._make_result("src/main.py", name="UserService"),
            self._make_result("src/main.py", name="handleRequest"),
            self._make_result("src/main.py", name=None),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert len(filtered) == 1
        assert filtered[0].name == "UserService"

    def test_scope_test_filter(self):
        """scope:test filters to test files/names (lines 192-198)."""
        parsed = ParsedQuery(text="", scope="test", exclude_paths=[])
        results = [
            self._make_result("tests/test_main.py", name="test_func"),
            self._make_result("src/main.py", name="main"),
            self._make_result("src/helper.py", name="test_helper"),  # name has test
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Matches files with 'test' in path OR names with 'test'
        assert len(filtered) == 2
        paths = [r.path for r in filtered]
        assert "tests/test_main.py" in paths
        assert "src/helper.py" in paths  # name has 'test'

    def test_scope_impl_filter(self):
        """scope:impl excludes test files (lines 199-205)."""
        parsed = ParsedQuery(text="", scope="impl", exclude_paths=[])
        results = [
            self._make_result("tests/test_main.py", name="test_func"),
            self._make_result("src/main.py", name="main"),
            self._make_result("src/helper.py", name="test_helper"),  # name has test
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Only src/main.py passes (no 'test' in path or name)
        assert len(filtered) == 1
        assert filtered[0].path == "src/main.py"

    def test_scope_function_filter(self):
        """scope:function filters to function chunks (lines 206-211)."""
        parsed = ParsedQuery(text="", scope="function", exclude_paths=[])
        results = [
            self._make_result("src/main.py", name="main", chunk_type="function"),
            self._make_result("src/main.py", name="MyClass", chunk_type="class"),
            self._make_result("src/main.py", name="helper", chunk_type="method"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Only function and method types
        assert len(filtered) == 2
        names = [r.name for r in filtered]
        assert "main" in names
        assert "helper" in names

    def test_scope_class_filter(self):
        """scope:class filters to class chunks (lines 212-217)."""
        parsed = ParsedQuery(text="", scope="class", exclude_paths=[])
        results = [
            self._make_result("src/main.py", name="main", chunk_type="function"),
            self._make_result("src/main.py", name="MyClass", chunk_type="class"),
            self._make_result("src/main.py", name="MyStruct", chunk_type="struct"),
            self._make_result("src/main.py", name="Overview", chunk_type="class_overview"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Only class, struct, class_overview types
        assert len(filtered) == 3
        names = [r.name for r in filtered]
        assert "MyClass" in names
        assert "MyStruct" in names
        assert "Overview" in names

    def test_scope_test_anchored_rejects_substrings(self):
        """scope:test anchors on path/name and does not match substrings such
        as contest/latest/attestation."""
        parsed = ParsedQuery(text="", scope="test", exclude_paths=[])
        results = [
            self._make_result("src/contest.py", name="contest"),
            self._make_result("src/latest.py", name="latest"),
            self._make_result("src/attestation.py", name="attestation"),
            self._make_result("tests/test_main.py", name="test_main"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Only the genuine test file survives.
        assert [r.path for r in filtered] == ["tests/test_main.py"]

    def test_scope_impl_keeps_nontest_substrings(self):
        """scope:impl keeps non-test files whose name merely contains 'test' as
        a substring, and drops genuine tests."""
        parsed = ParsedQuery(text="", scope="impl", exclude_paths=[])
        results = [
            self._make_result("src/contest.py", name="contest"),
            self._make_result("src/latest.py", name="latest"),
            self._make_result("src/attestation.py", name="attestation"),
            self._make_result("tests/test_main.py", name="test_main"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert [r.path for r in filtered] == [
            "src/contest.py",
            "src/latest.py",
            "src/attestation.py",
        ]

    def test_scope_class_includes_enum_type_module(self):
        """scope:class includes enum, type-alias and module chunk types, which
        the indexer also emits, alongside class/struct/interface."""
        parsed = ParsedQuery(text="", scope="class", exclude_paths=[])
        results = [
            self._make_result("src/m.py", name="C", chunk_type="class"),
            self._make_result("src/m.py", name="E", chunk_type="enum"),
            self._make_result("src/m.py", name="T", chunk_type="type"),
            self._make_result("src/m.py", name="M", chunk_type="module"),
            self._make_result("src/m.py", name="S", chunk_type="struct"),
            self._make_result("src/m.py", name="O", chunk_type="class_overview"),
            self._make_result("src/m.py", name="f", chunk_type="function"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        kept = {r.name for r in filtered}
        assert kept == {"C", "E", "T", "M", "S", "O"}

    def test_scope_test_recognizes_common_conventions(self):
        """scope:test detects test directory and filename conventions across
        ecosystems (Jest __tests__, JUnit *Test, RSpec/Kotlin *Spec, dotted
        *.test/*.spec, Django tests.py, prefix Test* class names)."""
        parsed = ParsedQuery(text="", scope="test", exclude_paths=[])
        results = [
            self._make_result("src/__tests__/helpers.ts", name="buildUser"),
            self._make_result("app/UserServiceTest.java", name="setUp"),
            self._make_result("app/FooTests.cs", name="Setup"),
            self._make_result("src/OrderSpec.kt", name="describe"),
            self._make_result("pkg/foo.test.ts", name="render"),
            self._make_result("pkg/bar.spec.js", name="mount"),
            self._make_result("app/tests.py", name="run"),
            self._make_result("src/main.py", name="TestUserService"),
            self._make_result("integration_tests/runner.py", name="run"),
            self._make_result("spec/support/factory_bot.rb", name="configure"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        # Every result is recognized as a test.
        assert len(filtered) == len(results)

    def test_scope_impl_keeps_substrings_drops_conventions(self):
        """scope:impl drops the test conventions above but keeps implementation
        files whose path/name merely contain a test substring."""
        parsed = ParsedQuery(text="", scope="impl", exclude_paths=[])
        results = [
            self._make_result("src/__tests__/helpers.ts", name="buildUser"),
            self._make_result("app/UserServiceTest.java", name="setUp"),
            self._make_result("src/contest.py", name="latestEntry"),
            self._make_result("src/service.py", name="manifest"),
        ]
        filtered = _filter_by_parsed_query(results, parsed)

        assert [r.path for r in filtered] == ["src/contest.py", "src/service.py"]


class TestScopeFetchLimitWidening:
    """A scope: filter is applied after retrieval (in _filter_by_parsed_query),
    so a scope-only query must widen the candidate pool to limit*10; otherwise a
    scope filter that rejects most chunks leaves fewer than `limit` results.
    """

    def _mocks(self):
        storage = MagicMock()
        storage.hybrid_search = AsyncMock(return_value=[])
        storage.exact_match_search = AsyncMock(return_value=[])
        storage.sparse_only_search = AsyncMock(return_value=[])
        embedder = MagicMock()
        embedder.embed_single_cached = AsyncMock(return_value=[0.1, 0.2, 0.3])
        vocab = MagicMock()
        vocab.vectorize_query.return_value = MagicMock(indices=[0], values=[1.0])
        return storage, embedder, vocab

    @pytest.mark.asyncio
    @pytest.mark.parametrize("operator", ["scope:impl", "path:src", "file:main.py"])
    async def test_post_filter_does_not_hide_matches_below_a_full_pool(self, operator):
        storage, embedder, vocab = self._mocks()
        storage._ensure_text_indexes = AsyncMock(return_value=True)
        paths = [f"tests/test_main_{i}.py" for i in range(22)]
        paths += ["src/main.py", "lib/src/main.py"]

        async def retrieve(limit, **options):
            return [TestSearchCodebase._hit(path) for path in paths[:limit]]

        storage.hybrid_search.side_effect = retrieve
        found = await search_codebase(
            f"retry logic {operator}", "/test", storage, embedder, vocab, limit=2
        )
        assert {r.path for r in found} == {"src/main.py", "lib/src/main.py"}
        embedder.embed_single_cached.assert_awaited_once()
        if operator.startswith("file:"):
            assert all(c.kwargs["path_text_tokens"] for c in storage.hybrid_search.await_args_list)

    @pytest.mark.asyncio
    async def test_scope_only_query_widens_fetch_limit(self):
        """`... scope:function` (SEMANTIC + scope) fetches limit*10 candidates."""
        storage, embedder, vocab = self._mocks()

        await search_codebase(
            query="database connection scope:function",
            codebase_path="/test",
            storage=storage,
            embedder=embedder,
            global_vocab=vocab,
            mode="chunk",
            limit=10,
        )

        assert storage.hybrid_search.call_args.kwargs["limit"] == 100

    @pytest.mark.asyncio
    async def test_plain_query_uses_narrow_fetch_limit(self):
        """Control: a query with no post-retrieval filter fetches only limit*2."""
        storage, embedder, vocab = self._mocks()

        await search_codebase(
            query="database connection",
            codebase_path="/test",
            storage=storage,
            embedder=embedder,
            global_vocab=vocab,
            mode="chunk",
            limit=10,
        )

        assert storage.hybrid_search.call_args.kwargs["limit"] == 20
