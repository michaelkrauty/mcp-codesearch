"""Output shared by the CLI and the MCP tools: JSON fields and plain-text reports.

Hints that name a follow-up action are parameters, so each frontend can point at
its own syntax (a CLI command or an MCP tool call).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp_codesearch.ops.models import (
        CleanupOrphansResult,
        CollectionEntry,
        MultiSearchOpResult,
        PreviewOpResult,
    )
    from mcp_codesearch.services.indexing_service import VocabularyRepairStats
    from mcp_codesearch.storage.qdrant import SearchResult

_SKIPPED_NOTE = "(path undeterminable or inaccessible; not deleted)."


def hit_fields(result: SearchResult, **extra: Any) -> dict[str, Any]:
    """The JSON object of a hit; fields of the other type of hit are null."""
    return {
        "path": result.path,
        "score": round(result.score, 4),
        "type": result.point_type,
        "language": result.language,
        "chunk_type": result.chunk_type,
        "name": result.name,
        "start_line": result.start_line,
        "end_line": result.end_line,
        "start_byte": result.start_byte,
        "end_byte": result.end_byte,
        "line_count": result.line_count,
        "summary": result.summary,
        "content": result.content,
        "degraded": result.degraded,
        **extra,
    }


def multiple_hits(
    found: MultiSearchOpResult,
) -> list[tuple[str, SearchResult, dict[str, Any]]]:
    """The hits in several codebases in order: the root, the hit, and further JSON fields.

    Paths are relative to the root, which is not the ``source`` that a caller named if
    that is only a part of the codebase.
    """
    if not found.global_ranking:
        hits = [(s, r) for s in found.sections for r in s.results]
        return [(s.path, r, {"source": s.source, "root": s.path}) for s, r in hits]
    return [
        (
            h.root,
            h.result,
            {"source": h.source, "root": h.root, "rank": h.rank, "rrf_score": h.rrf_score},
        )
        for h in found.hits
    ]


def code_fence(code: str, language: str) -> str:
    """Fence code for Markdown, with more backticks than any run of them in the code."""
    longest = max((len(run) for run in re.findall("`+", code)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{code}\n{fence}"


def format_status(status: dict[str, Any], not_indexed_hint: str) -> str:
    identity = status["embedding_identity"]
    identity_lines = [
        "",
        "Embedding identity:",
        f"  Model: {identity['model']}",
        f"  Dimension: {identity['dimension']}",
        f"  Namespace: {identity['namespace'] or 'none'}",
        f"  Profile: {identity['active_embedding_profile'] or 'none'}",
        f"  Fingerprint: {identity['fingerprint']}",
        f"  Document fingerprint: {identity['document_fingerprint']}",
    ]
    updating = status.get("updating")
    if not status.get("indexed"):
        hint = "Another process has just begun to index it." if updating else not_indexed_hint
        return "\n".join([f"Not indexed: {status['path']}", hint, *identity_lines])
    so_far = ["Another process is updating the index. This is its state so far."]
    pending = status["pending_changes"]
    vocab = status["vocabulary"]
    return "\n".join(
        [
            f"Codebase: {status['path']}",
            f"Collection: {status['collection']}",
            f"Indexed files: {status['files_indexed']}",
            f"Last updated: {status['last_updated']}",
            *(so_far if updating else []),
            "",
            "Pending changes:",
            f"  Added: {pending['added']}",
            f"  Modified: {pending['modified']}",
            f"  Deleted: {pending['deleted']}",
            "",
            "Global vocabulary status:",
            f"  Total tokens: {vocab['total_tokens']}",
            f"  Total docs across all codebases: {vocab['total_docs']}",
            f"  Docs from this codebase: {vocab['codebase_docs']}",
            *identity_lines,
        ]
    )


def format_vocab_report(stats: VocabularyRepairStats, repair: bool) -> str:
    lines = [
        f"Vocabulary {'repair' if repair else 'audit'} complete:",
        f"  Collections checked: {stats.collections_checked}",
        f"  Count mismatches found: {stats.mismatches_found}",
        f"  Stale registrations found: {stats.stale_registrations}",
        f"  Pending intents found: {stats.pending_intents}",
        f"  Registered documents before: {stats.documents_before}",
        f"  Registered documents after: {stats.documents_after}",
    ]
    if repair:
        rebuilt = "yes" if stats.aggregate_frequencies_rebuilt else "no"
        lines += [
            f"  Collections reconstructed: {stats.collections_repaired}",
            f"  Stale registrations removed: {stats.registrations_removed}",
            f"  Interrupted operations recovered: {stats.intents_recovered}",
            f"  Aggregate frequencies rebuilt: {rebuilt}",
        ]
    return "\n".join(lines)


def format_preview(result: PreviewOpResult, show_files: bool, limit: int) -> str:
    lines = [
        f"Preview for: {result.path}",
        "",
        f"Total files: {result.total_files}",
        f"Total size: {result.total_bytes / 1024:.1f} KB",
        "",
        "Files by language:",
    ]
    by_count = sorted(result.files_by_language.items(), key=lambda x: len(x[1]), reverse=True)
    lines.extend(f"  {lang}: {len(files)}" for lang, files in by_count)
    if show_files:
        all_files = result.all_files
        lines += ["", f"File list (first {limit}):"]
        lines.extend(f"  {f}" for f in all_files[:limit])
        if len(all_files) > limit:
            lines.append(f"  ... and {len(all_files) - limit} more")
    return "\n".join(lines)


def format_collections(entries: list[CollectionEntry], cleanup_hint: str) -> str:
    if not entries:
        return "No codebases indexed yet."
    counts = {"valid": 0, "missing": 0, "orphan": 0, "retained": 0}
    current, retained = [], []
    for entry in entries:
        counts[entry.state] += 1
        if entry.state == "retained":
            retained.append(f"  {entry.name}: {entry.path or 'unknown'}")
        elif entry.state == "orphan":
            current.append(f"  {entry.name}: [ORPHAN - unknown path]")
        elif entry.state == "missing":
            current.append(f"  {entry.name}: {entry.path} [MISSING - path deleted]")
        else:
            current.append(f"  {entry.name}: {entry.path}")
    lines = ["Indexed codebases (current embedding identity):", *current]
    if counts["orphan"] or counts["missing"]:
        lines += [
            "",
            f"Summary: {counts['valid']} valid, {counts['missing']} missing, "
            f"{counts['orphan']} orphaned",
            f"Tip: Run {cleanup_hint} to preview orphan cleanup.",
        ]
    if retained:
        lines += ["", "Retained embedding generations (excluded from repair and cleanup):"]
        lines += retained
    return "\n".join(lines)


def format_cleanup(result: CleanupOrphansResult, apply_hint: str = "") -> str:
    if not result.total:
        return "No collections found."
    if result.dry_run and result.orphans:
        lines = [f"Dry run: would delete {len(result.orphans)} orphaned collection(s):"]
        lines.extend(f"  {name}" for name in result.orphans)
        lines.append(f"Valid collections: {len(result.valid)}")
        if result.skipped:
            lines.append(f"Skipped {len(result.skipped)} collection(s) {_SKIPPED_NOTE}")
        if apply_hint:
            lines.append(apply_hint)
        return "\n".join(lines)
    if not result.deleted:
        msg = f"No orphaned collections found. {len(result.valid)} collection(s) have valid paths."
        if result.skipped:
            msg += f" {len(result.skipped)} collection(s) skipped {_SKIPPED_NOTE}"
        return msg
    lines = [f"Cleaned up {len(result.deleted)} orphaned collection(s):"]
    lines.extend(f"  \u2713 {name}" for name in result.deleted)
    lines.append(f"\nRemaining valid collections: {len(result.valid)}")
    if result.skipped:
        lines.append(f"Skipped {len(result.skipped)} collection(s) {_SKIPPED_NOTE}")
    return "\n".join(lines)


def format_retire(result: dict[str, Any], fingerprint: str, dry_run: bool, apply_hint: str) -> str:
    journal = result["journal"]
    details = [
        "Vocabulary files:",
        *(f"  {path}" for path in result["vocabulary_files"] or ["none"]),
        f"Journal entries: {journal['index_intents']} pending intents, "
        f"{journal['journal_metadata']} metadata",
    ]
    if dry_run:
        return "\n".join(
            [
                f"Dry run: would retire embedding generation {fingerprint}",
                "Collections:",
                *(f"  {name}" for name in result["collections"] or ["none"]),
                *details,
                apply_hint,
            ]
        )
    return "\n".join(
        [
            f"Retired embedding generation {fingerprint}",
            "Deleted collections:",
            *(f"  {name}" for name in result["deleted_collections"] or ["none"]),
            "Also removed:",
            *details,
        ]
    )
