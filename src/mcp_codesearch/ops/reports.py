"""Plain-text reports shared by the CLI and the MCP tools.

Hints that name a follow-up action are parameters, so each frontend can point at
its own syntax (a CLI command or an MCP tool call).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mcp_codesearch.ops.models import (
        CleanupOrphansResult,
        CollectionsListResult,
        PreviewOpResult,
    )
    from mcp_codesearch.services.indexing_service import VocabularyRepairStats

_SKIPPED_NOTE = "(path undeterminable or inaccessible; not deleted)."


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
    if not status.get("indexed"):
        return "\n".join([f"Not indexed: {status['path']}", not_indexed_hint, *identity_lines])
    pending = status["pending_changes"]
    vocab = status["vocabulary"]
    return "\n".join(
        [
            f"Codebase: {status['path']}",
            f"Collection: {status['collection']}",
            f"Indexed files: {status['files_indexed']}",
            f"Last updated: {status['last_updated']}",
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
    if stats.failures:
        lines.append(f"  Failures: {len(stats.failures)}")
        lines.extend(f"    {failure}" for failure in stats.failures)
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


def format_collections(result: CollectionsListResult, cleanup_hint: str) -> str:
    if not result.collections and not result.retained:
        return "No codebases indexed yet."
    lines = ["Indexed codebases (current embedding identity):"]
    counts = {"valid": 0, "missing": 0, "orphan": 0}
    for entry in result.collections:
        counts[entry.state] += 1
        if entry.state == "orphan":
            lines.append(f"  {entry.name}: [ORPHAN - unknown path]")
        elif entry.state == "missing":
            lines.append(f"  {entry.name}: {entry.path} [MISSING - path deleted]")
        else:
            lines.append(f"  {entry.name}: {entry.path}")
    if counts["orphan"] or counts["missing"]:
        lines += [
            "",
            f"Summary: {counts['valid']} valid, {counts['missing']} missing, "
            f"{counts['orphan']} orphaned",
            f"Tip: Run {cleanup_hint} to remove stale collections.",
        ]
    if result.retained:
        lines.append("\nRetained embedding generations (excluded from repair and cleanup):")
        lines.extend(f"  {e.name}: {e.path or 'unknown'}" for e in result.retained)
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
    if not result.deleted and not result.failed:
        msg = f"No orphaned collections found. {len(result.valid)} collection(s) have valid paths."
        if result.skipped:
            msg += f" {len(result.skipped)} collection(s) skipped {_SKIPPED_NOTE}"
        return msg
    lines = [f"Cleaned up {len(result.deleted)} orphaned collection(s):"]
    lines.extend(f"  \u2713 {name}" for name in result.deleted)
    if result.failed:
        lines.append(f"\nFailed to delete {len(result.failed)} collection(s):")
        lines.extend(f"  \u2717 {msg}" for msg in result.failed)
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
    lines = [
        f"Retired embedding generation {fingerprint}"
        if result["complete"]
        else f"Generation {fingerprint} is in use; nothing deleted",
        "Deleted collections:",
        *(f"  {name}" for name in result["deleted_collections"] or ["none"]),
    ]
    if result["skipped_collections"]:
        lines.append("Busy collections (in use):")
        lines.extend(f"  {name}" for name in result["skipped_collections"])
    if result["complete"]:
        lines += ["Also removed:", *details]
    else:
        lines.append("Collections, vocabulary, and journal were left unchanged. Run again later.")
    return "\n".join(lines)
