"""Add files and folders to the index, in a way that can stop after any file and go on later."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core import ingest as ingest_module
from ..core.audit import AuditAction, AuditEntry, get_audit_log
from ..core.auth import get_auth
from ..core.cache import get_cache_manager
from ..core.document_acl import get_acl_enforcer, resolve_acl_defaults
from ..core.folder_watcher import ALLOWED_EXTENSIONS, FolderWatcherConfig, WatchDirError, _is_ignored_name, validate_watch_dir
from ..core.persistence import get_disk_query_cache
from ..schemas.config import OCRPolicy
from .contract import BAD_INPUT, AgentError

if TYPE_CHECKING:
    from ..services import ServiceContainer
    from .gate import Gate

logger = logging.getLogger(__name__)

Progress = Callable[[str], bool]  # Tells the caller how far it is. False when the caller has gone, so the work stops.
_MOST_NAMED = 100


def add_files(container: ServiceContainer, paths: list[str], gate: Gate, progress: Progress) -> dict[str, Any]:
    most = FolderWatcherConfig.load(data_dir=container.data_dir).max_file_bytes
    roots = [_checked(raw, container.data_dir) for raw in paths]
    counts: Counter[str] = Counter({name: 0 for name in ("added", "updated", "unchanged", "failed", "skipped")})
    named: dict[str, list[dict[str, str]]] = {"failed": [], "skipped": []}
    known = {path: document for document in container.document_store.list() if (path := document.metadata.get("source_path"))}
    files: dict[str, tuple[Path, str]] = {}
    for root in roots:
        for path in _walk(root, container.data_dir):
            name = path.relative_to(root.parent if root.is_file() else root).as_posix()
            files.setdefault(str(path), (path, unicodedata.normalize("NFC", name)))
    stopped = False

    def note(kind: str, path: Path, reason: str) -> None:
        counts[kind] += 1
        if len(named[kind]) < _MOST_NAMED:
            shown, reason = gate.names(str(path), reason)
            named[kind].append({"path": shown, "reason": reason})

    for number, (path, name) in enumerate(files.values(), 1):
        if not progress(f"{number} of {len(files)}: {gate.names(name)[0]}"):
            stopped = True
            break
        try:
            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                note("skipped", path, f"{path.suffix or 'a file without an ending'} can't be read")
                continue
            info = path.stat()
            if info.st_size > most:
                note("skipped", path, f"larger than {most // 1024**2} MB")
                continue
            content = path.read_bytes()
            before = known.get(str(path))
            if before is not None and not gate.may_replace(before):
                note("failed", path, "your key may not replace the document that was read from this file")
                continue
            if before is not None and before.metadata.get("file_bytes_sha256") == hashlib.sha256(content).hexdigest() \
                    and before.metadata.get("processing_status") != "error":
                counts["unchanged"] += 1
                continue
            _store(container, path, content, info.st_mtime, before.title if before else _free_title(container, name),
                   replaces=before is not None, user_id=gate.user)
            counts["updated" if before else "added"] += 1
        except Exception as error:
            logger.warning("A file could not be added", exc_info=True)
            note("failed", path, str(error) or type(error).__name__)
    ingest_module._INDEX_EXECUTOR.submit(lambda: None).result()  # From here on, words find every file that was added.
    seen = [] if stopped else gate.documents()[0]
    gone = sorted(gate.known(document).path for document in seen if (path := document.metadata.get("source_path"))
                  and path not in files and any(_below(path, root) for root in roots))
    return {
        "stopped": stopped, "counts": {**counts, "gone": len(gone)}, **named,
        "gone": gone[:_MOST_NAMED],
        "meaning": "Documents of files that are gone stay in the index until someone deletes them in the console."
                   if gone else "Search finds the new files by words now, and by meaning once status says complete.",
    }


def _checked(raw: str, data_dir: Path) -> Path:
    path = Path(os.path.expanduser(raw))
    example = 'jr-autorag index "/Users/me/Contracts 2026"'
    if not path.is_absolute():
        raise AgentError(BAD_INPUT, "bad_path", f"{raw} is not a full path.", "Give the path from the root.", example, "paths")
    if not path.exists():
        raise AgentError(BAD_INPUT, "bad_path", f"{raw} does not exist.", "Check the path. Put it in quotes when it has blanks.", example, "paths")
    if path.is_dir():
        try:
            return validate_watch_dir(str(path), data_dir=data_dir)
        except WatchDirError as error:
            raise AgentError(BAD_INPUT, "bad_path", str(error), "Name the folder that holds the files.", example, "paths") from None
    path = path.resolve()
    if path.is_relative_to(data_dir.resolve()):
        raise AgentError(BAD_INPUT, "bad_path", f"{raw} belongs to the app itself.", "Name a file of your own.", example, "paths")
    return path


def _walk(root: Path, data_dir: Path) -> Iterator[Path]:
    """The files below, in order of their names. Links are not followed: they can lead out of the folder."""
    if root.is_file():
        yield root
        return
    own = data_dir.resolve()
    for folder, folders, names in os.walk(root):
        folders[:] = sorted(name for name in folders if not _is_ignored_name(name) and Path(folder, name) != own)
        for name in sorted(names):
            path = Path(folder, name)
            if not _is_ignored_name(name) and not path.is_symlink() and path.is_file():
                yield path


def _below(path: str, root: Path) -> bool:
    return Path(path).is_relative_to(root)


def _free_title(container: ServiceContainer, name: str) -> str:
    """The name below the folder. Another document may have it already, from another folder."""
    title, number = name, 1
    while container.document_store.get_by_title(title) is not None:
        number += 1
        title = f"{name} ({number})"
    return title


def _store(container: ServiceContainer, path: Path, content: bytes, saved: float, title: str, *, replaces: bool, user_id: str | None) -> None:
    auth_enabled = get_auth().require_auth()
    default_public, new_doc_public = resolve_acl_defaults(auth_enabled)
    enforcer = get_acl_enforcer(default_public=default_public)

    def set_access_rule(document_id: str) -> None:
        if enforcer.store.get(document_id) is None:
            enforcer.create_acl_for_document(
                document_id, owner=user_id or "anonymous", public=new_doc_public if auth_enabled and user_id else True)

    # A vision model must not read scans here, whatever the settings say. The scan reader on this computer may.
    ocr = OCRPolicy.OFF if container.config_store.read().ingest.ocr.policy is OCRPolicy.OFF else OCRPolicy.DEDICATED_OCR
    result = container.ingest.ingest_file(
        title=title, content=content,
        metadata={
            "filename": path.name, "content_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "source_path": str(path), "source_modified": f"{datetime.fromtimestamp(saved):%Y-%m-%d}", "ocr_policy": ocr.value,
        },
        on_duplicate="replace" if replaces else "reject", before_store=set_access_rule, with_model=False,
    )
    get_cache_manager().queries.invalidate_all()
    get_disk_query_cache().clear()
    get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC), action=AuditAction.INGEST, user_id=user_id,
        details={"source": "agent_layer", "document_id": result.document_id, "title": result.title,
                 "chunk_count": result.chunk_count, "updated": replaces},
    ))
