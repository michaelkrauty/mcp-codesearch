"""Change detection for incremental indexing."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, computed_field

from .chunker import CHUNK_POLICIES
from .discovery import EXTENSION_TO_LANGUAGE, FileInfo, read_specific_files, scan_file_metadata

logger = logging.getLogger(__name__)


class ChangeSet(BaseModel):
    """Set of changes detected in codebase."""

    added: list[FileInfo]  # New files
    modified: list[FileInfo]  # Changed files
    deleted: list[str]  # Deleted file paths (relative)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_changes(self) -> int:
        return len(self.added) + len(self.modified) + len(self.deleted)


def detect_changes_fast(
    codebase_path: str | Path,
    indexed_metadata: dict[str, dict[str, Any]],
) -> ChangeSet:
    """
    Fast change detection using mtime+size first, then hash verification.

    Read existing files only when their stats or chunking policy have changed.

    Args:
        codebase_path: Root path of codebase
        indexed_metadata: Map of path -> file_hash, mtime, size_bytes and optional chunk_policy

    Returns:
        ChangeSet with added, modified, deleted files
    """
    codebase_path = Path(codebase_path).resolve()

    # Phase 1: Fast scan using mtime+size only (no file reads)
    current_stats: dict[str, tuple[float, int]] = {}  # path -> (mtime, size)
    unreadable: list[str] = []
    for rel_path, mtime, size in scan_file_metadata(codebase_path, on_error=unreadable.append):
        current_stats[rel_path] = (mtime, size)

    # Identify candidates for change
    new_paths: set[str] = set()
    potentially_modified: set[str] = set()
    definitely_modified: set[str] = set()  # Skip hash verification for these
    seen_paths = set(current_stats.keys())

    # Size difference threshold for skipping hash verification
    # If both mtime changed AND size differs by >10 bytes, file is definitely modified
    _DEFINITELY_MODIFIED_SIZE_THRESHOLD = 10

    for rel_path, (mtime, size) in current_stats.items():
        meta = indexed_metadata.get(rel_path)
        if meta is None:
            # Definitely new
            new_paths.add(rel_path)
            continue
        extension = os.path.splitext(rel_path)[1].lower()
        policy = CHUNK_POLICIES.get(EXTENSION_TO_LANGUAGE.get(extension, ""))
        if policy is not None and meta.get("chunk_policy") != policy:
            # Neither unchanged stats nor an identical source hash proves that
            # the file was indexed with the current chunk boundaries and names.
            definitely_modified.add(rel_path)
            continue
        indexed_mtime = meta.get("mtime", 0.0)
        size_change = abs(size - meta.get("size_bytes", 0))

        # Fast check: if mtime and size are unchanged, the file is likely unchanged,
        # unless mtime=0 in the index (legacy data), which needs the hash check
        if mtime == indexed_mtime != 0 and not size_change:
            continue
        # If both mtime changed AND size differs significantly, skip the hash.
        # Notebooks are indexed by their extracted code, so a large raw size delta
        # (e.g. new cell outputs) does not imply the code changed: always
        # hash-verify them. The suffix is compared as discovery detects notebooks.
        if (
            mtime != indexed_mtime
            and size_change > _DEFINITELY_MODIFIED_SIZE_THRESHOLD
            and extension != ".ipynb"
        ):
            definitely_modified.add(rel_path)
        else:
            potentially_modified.add(rel_path)

    missing = [path for path in indexed_metadata if path not in seen_paths]

    # Phase 2: Read only the files we actually need (new + potentially/definitely modified)
    # This is more efficient than discover_files() which would scan everything
    added: list[FileInfo] = []
    modified: list[FileInfo] = []
    paths_to_read = new_paths | potentially_modified | definitely_modified

    read_paths: set[str] = set()
    for file_info in read_specific_files(codebase_path, paths_to_read, unreadable.append):
        rel_path = file_info.rel_path
        read_paths.add(rel_path)

        if rel_path in new_paths:
            added.append(file_info)
        elif rel_path in definitely_modified or file_info.content_hash != indexed_metadata[
            rel_path
        ].get("file_hash", ""):
            modified.append(file_info)

    # A previously-indexed file that is now unindexable yields no FileInfo above
    # even though the metadata scan still reports it (so it isn't in `deleted`).
    # This happens when a notebook's code cells are removed or it becomes
    # malformed, or when a file is emptied. Treat it as deleted so its now-stale
    # chunks are removed from the index.
    missing.extend((potentially_modified | definitely_modified) - read_paths)

    # Only what could be looked for is known to be gone. The rest can be on a network
    # share that is offline, and stays in the index as it was.
    out_of_reach = tuple(unreadable)
    deleted = [path for path in missing if not path.startswith(out_of_reach)]
    if len(deleted) < len(missing):
        logger.warning(
            "Keeping %d indexed files of %s, as these cannot be read: %s%s",
            len(missing) - len(deleted),
            codebase_path,
            ", ".join(path or "everything" for path in out_of_reach[:3]),
            ", ..." if len(out_of_reach) > 3 else "",
        )
    return ChangeSet(added=added, modified=modified, deleted=deleted)
