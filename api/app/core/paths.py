"""Single resolver for the local data directory.

Every store that persists local state asks this module where to write, at the
time it needs the path. The order is:

1. the directory the live ``ServiceContainer`` chose (its ``base_path``, or the
   demo-mode temporary directory),
2. ``JR_DATA_DIR``,
3. ``<cwd>/data``.

Nothing is resolved at import time, so tests and demo mode can change it.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import uuid
import weakref
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Files that cannot be rebuilt from documents. Older releases wrote these to
# ./data even when JR_DATA_DIR was set, so they are copied across once.
# The key goes before the vault it opens, so the data directory never holds a
# vault without its key.
LEGACY_PRESERVED_FILES = (
    ".vault_key",
    "secrets.vault",
    "document_acls.json",
    "config_snapshots.json",
)

# Files the service must not start without once they exist in the legacy
# location. Starting with no ACL file makes every document public by default,
# and starting with a vault but not its key makes the stored provider keys
# unreadable and the next save overwrite them. A failed copy of one of these
# stops startup.
LEGACY_REQUIRED_FILES = frozenset({".vault_key", "secrets.vault", "document_acls.json"})


class LegacyMigrationError(RuntimeError):
    """A file the service needs could not be copied into the data directory."""

# Stores an older release left in ./data that hold questions, answers or
# document text, written before redaction applied to them. Once JR_DATA_DIR
# points elsewhere nothing reads them. They are reported at startup and never
# deleted automatically.
LEGACY_TEXT_LEFTOVERS = (
    "query_cache.db",
    "query_cache.db-wal",
    "query_cache.db-shm",
    "rag_training_logs",
    "extractions",
    "traces.json",
    "indexes",
    "documents.db",
    "documents.db-wal",
    "documents.db-shm",
)

# Audit history is a record, so it follows the data directory too.
LEGACY_AUDIT_SUBDIR = "audit"
LEGACY_AUDIT_PATTERN = "audit_*.jsonl"

_BOUND_ATTR = "_jr_bound_data_dir"

_active_dir: Path | None = None
_active_owner: weakref.ReferenceType[Any] | None = None


def configured_data_dir() -> Path:
    """``JR_DATA_DIR`` if set, else ``./data``. Ignores the running container."""
    env = os.environ.get("JR_DATA_DIR")
    if env:
        return Path(env).expanduser().absolute()
    return legacy_data_dir()


def legacy_data_dir() -> Path:
    """The ``./data`` directory under the current working directory."""
    return Path.cwd() / "data"


def set_active_data_dir(path: Path | str | None, owner: object | None = None) -> None:
    """Record the directory chosen by a running ``ServiceContainer``.

    When ``owner`` is given, the directory stays active only while that object
    is alive. Passing ``None`` clears it.
    """
    global _active_dir, _active_owner
    _active_dir = Path(path).absolute() if path is not None else None
    _active_owner = weakref.ref(owner) if owner is not None else None


def release_active_data_dir(owner: object) -> None:
    """Closing an older container must leave the current one's directory alone."""
    if _active_owner is not None and _active_owner() is owner:
        set_active_data_dir(None)


def get_active_data_dir() -> Path | None:
    """The directory set by the running container, if it is still in use.

    The choice lapses when the container is gone, and also when the directory
    itself has been removed. A container can outlive its directory: a test or
    demo temporary directory is deleted on exit while something still holds a
    reference to the container. Writing into a removed directory fails, so the
    resolver falls back to the configured one. Outside demo mode and tests the
    two are the same directory, so this never redirects a real install.
    """
    if _active_dir is None:
        return None
    if _active_owner is not None and _active_owner() is None:
        return None
    if not _active_dir.is_dir():
        return None
    return _active_dir


def get_data_dir() -> Path:
    """Resolve the data directory now."""
    return get_active_data_dir() or configured_data_dir()


def keep_private(path: Path) -> None:
    """Take the rights of all other accounts away from a file or folder of this user.

    Left as it is when it belongs to somebody else, or on a file system that is read-only or knows no such rights.
    """
    if not hasattr(os, "getuid"):
        return  # Windows gives a folder the rights of the one above it.
    try:
        info = path.stat()
        if info.st_uid == os.getuid() and info.st_mode & 0o077:
            path.chmod(info.st_mode & 0o700)
    except OSError:
        logger.debug("The rights of %s stay as they are", path, exc_info=True)


def data_path(*parts: str) -> Path:
    """A path inside the resolved data directory."""
    return get_data_dir().joinpath(*parts)


def _same_dir(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a.absolute() == b.absolute()


def _legacy_dir_to_migrate(target_dir: Path) -> Path | None:
    """The legacy ``./data`` directory, when files should be copied out of it.

    Copies only happen when ``JR_DATA_DIR`` decides the data directory (not an
    explicit ``base_path`` or a demo directory) and it differs from ``./data``.
    """
    if not os.environ.get("JR_DATA_DIR"):
        return None
    if not _same_dir(target_dir, configured_data_dir()):
        return None
    legacy_dir = legacy_data_dir()
    if _same_dir(legacy_dir, target_dir):
        return None
    return legacy_dir


def _copy_atomic(source: Path, target: Path) -> bool:
    """Copy ``source`` to ``target`` unless ``target`` already exists.

    Returns True when this call created ``target``.

    Several API workers can start at once, so two rules hold. A reader never
    sees a partial file: the copy goes to a temporary name in the same
    directory first. And a finished target is never replaced: the first worker
    may already be appending to an audit file or saving new ACLs, so the
    temporary file is published with a hard link, which fails if the target
    exists, instead of a rename, which would overwrite it.

    On a filesystem without hard links both rules are kept with a lock file:
    one worker at a time checks that the target is absent and renames its
    complete temporary file into place.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(source, temporary)
        try:
            os.link(temporary, target)
        except FileExistsError:
            return False
        except OSError:
            return _publish_under_lock(temporary, target)
        return True
    finally:
        temporary.unlink(missing_ok=True)


# How long a worker waits for another worker's migration of the same file.
_MIGRATION_LOCK_WAIT_SECONDS = 10.0


def _publish_under_lock(temporary: Path, target: Path) -> bool:
    """Rename ``temporary`` to ``target`` unless ``target`` exists, one worker at a time.

    ``os.replace`` is atomic but overwrites, and checking first leaves a gap in
    which another worker can publish the file and start writing to it. The
    lock file is created exclusively, so only its holder checks and renames.
    A worker that cannot get the lock waits for the holder to finish. If the
    lock is still held after the wait (a worker died holding it), this raises
    and the caller decides whether that stops startup.
    """
    lock = target.with_name(f".{target.name}.migrating")
    deadline = time.monotonic() + _MIGRATION_LOCK_WAIT_SECONDS
    while True:
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if target.exists():
                return False
            if time.monotonic() >= deadline:
                raise OSError(
                    f"another process holds {lock.name} and {target.name} has not appeared. "
                    f"If no other JR AutoRAG process is starting, delete {lock}."
                ) from None
            time.sleep(0.05)
            continue
        try:
            os.close(fd)
            if target.exists():
                return False
            os.replace(temporary, target)
            return True
        finally:
            lock.unlink(missing_ok=True)


def migrate_legacy_file(name: str) -> Path:
    """Return ``data_path(name)``, copying it once from ``./data`` if needed.

    The file is copied when it is missing in the data directory and the legacy
    ``./data`` has it. The legacy file is left in place.

    A failed copy of a file in ``LEGACY_REQUIRED_FILES`` raises
    ``LegacyMigrationError``: carrying on without the ACL file or the vault
    key would open private documents or lose the stored provider keys. Other
    files log a warning and are skipped.
    """
    target_dir = get_data_dir()
    target = target_dir / name
    if target.exists():
        return target
    legacy_dir = _legacy_dir_to_migrate(target_dir)
    if legacy_dir is None:
        return target
    source = legacy_dir / name
    if not source.is_file():
        return target
    try:
        created = _copy_atomic(source, target)
    except OSError as exc:
        if name in LEGACY_REQUIRED_FILES:
            raise LegacyMigrationError(
                f"Could not copy {name} from {legacy_dir} to JR_DATA_DIR {target_dir}: {exc}. "
                f"JR AutoRAG will not start without it, because the copy in {legacy_dir} holds "
                "access rules or stored keys. Fix the cause, or copy the file there yourself, and start again."
            ) from exc
        logger.warning("Could not copy %s from %s to %s: %s", name, legacy_dir, target_dir, exc)
        return target
    if created:
        logger.warning("Copied %s from legacy %s to JR_DATA_DIR %s", name, legacy_dir, target_dir)
    return target


def migrate_legacy_audit_logs() -> None:
    """Copy audit log files that exist only in the legacy ``./data/audit``.

    The audit log is a record, not a cache: queries, exports and statistics
    read only the current directory, so history left behind would vanish from
    them. A day file that already exists in the data directory is not merged
    or overwritten, and the legacy copy stays where it is.
    """
    target_dir = get_data_dir()
    legacy_dir = _legacy_dir_to_migrate(target_dir)
    if legacy_dir is None:
        return
    source_dir = legacy_dir / LEGACY_AUDIT_SUBDIR
    if not source_dir.is_dir():
        return
    copied = 0
    for source in sorted(source_dir.glob(LEGACY_AUDIT_PATTERN)):
        target = target_dir / LEGACY_AUDIT_SUBDIR / source.name
        if target.exists() or not source.is_file():
            continue
        try:
            created = _copy_atomic(source, target)
        except OSError as exc:
            logger.warning("Could not copy audit log %s to %s: %s", source, target.parent, exc)
            continue
        copied += int(created)
    if copied:
        logger.warning(
            "Copied %d audit log file(s) from legacy %s to JR_DATA_DIR %s",
            copied, source_dir, target_dir / LEGACY_AUDIT_SUBDIR,
        )


def migrate_legacy_files() -> None:
    """Copy every non-rebuildable legacy file that is missing in the data dir."""
    for name in LEGACY_PRESERVED_FILES:
        migrate_legacy_file(name)
    migrate_legacy_audit_logs()


def warn_about_legacy_leftovers() -> list[Path]:
    """Name the old stores ``./data`` still holds after ``JR_DATA_DIR`` moved them.

    Logs a warning and writes a SYSTEM audit entry. Deletes nothing: the
    operator decides when the new directory works and the old files can go.
    """
    target_dir = get_data_dir()
    legacy_dir = _legacy_dir_to_migrate(target_dir)
    if legacy_dir is None:
        return []
    leftovers = [legacy_dir / name for name in LEGACY_TEXT_LEFTOVERS if (legacy_dir / name).exists()]
    if not leftovers:
        return []
    names = [path.name for path in leftovers]
    logger.warning(
        "%s is no longer used: JR_DATA_DIR is %s. It still holds %s, which can contain "
        "unredacted questions, answers and document text. JR AutoRAG does not delete them. "
        "Delete them once the new data directory works.",
        legacy_dir, target_dir, ", ".join(names),
    )
    # The audit module imports this one.
    from .audit import AuditAction, AuditEntry, get_audit_log

    get_audit_log().log(AuditEntry(
        timestamp=datetime.now(UTC),
        action=AuditAction.SYSTEM,
        details={"event": "legacy_data_left_behind", "directory": str(legacy_dir), "files": names},
    ))
    return leftovers


def bind_to_data_dir(instance: Any, data_dir: Path | None = None) -> Any:
    """Mark a singleton as built for ``data_dir`` (default: the current one)."""
    setattr(instance, _BOUND_ATTR, data_dir or get_data_dir())
    return instance


def is_stale(instance: Any) -> bool:
    """True when ``instance`` is missing or was built for another data dir.

    Instances that were not built through ``bind_to_data_dir`` (for example a
    test double assigned directly to a module global) are never stale.
    """
    if instance is None:
        return True
    bound = getattr(instance, "__dict__", {}).get(_BOUND_ATTR)
    return bound is not None and bound != get_data_dir()


__all__ = [
    "LEGACY_PRESERVED_FILES",
    "LEGACY_REQUIRED_FILES",
    "LEGACY_TEXT_LEFTOVERS",
    "LegacyMigrationError",
    "bind_to_data_dir",
    "configured_data_dir",
    "data_path",
    "get_active_data_dir",
    "get_data_dir",
    "is_stale",
    "legacy_data_dir",
    "migrate_legacy_audit_logs",
    "migrate_legacy_file",
    "migrate_legacy_files",
    "release_active_data_dir",
    "set_active_data_dir",
    "warn_about_legacy_leftovers",
]
