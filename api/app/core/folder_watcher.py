"""Opt-in local folder watcher for automatic document ingestion.

Zero external dependencies: uses ``os.scandir`` inside an async polling loop.

Configuration (environment variables, overlaid by ``JR_DATA_DIR/watcher_config.json``):
- ``AUTORAG_WATCH_DIRS``: Comma or pathsep-separated list of local directories
  to watch. Empty/unset disables the watcher by default.
- ``AUTORAG_WATCH_INTERVAL_SECONDS``: Poll interval in seconds (default: 5.0).
- ``AUTORAG_WATCH_STABILITY_SECONDS``: Minimum unchanged window before ingesting
  a new/modified file (default: 2.0).
- ``AUTORAG_WATCH_RECURSIVE``: Watch subdirectories recursively (default: false).
- ``AUTORAG_WATCH_MAX_FILE_BYTES``: Maximum file size in bytes (default: 25MB).
- ``AUTORAG_WATCH_ALLOWED_BASE_DIRS``: Optional comma/pathsep-separated base
  directories confining runtime-added watch directories.

The watcher never deletes a document. A scan can meet a folder while its files are being replaced, or
another disk in its place, so a file that can't be found is only marked, and its owner decides.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import json
import logging
import math
import mimetypes
import os
import stat
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from starlette.concurrency import run_in_threadpool

from .audit import AuditAction, AuditEntry, get_audit_log
from .auth import get_auth
from .cache import get_cache_manager
from .disks import SHARE, disk_of, mount_of
from .document_acl import get_acl_enforcer, resolve_acl_defaults
from .monitoring_events import publish_monitoring_event
from .paths import bind_to_data_dir, data_path, get_data_dir, is_stale
from .persistence import get_disk_query_cache

if TYPE_CHECKING:
    from ..services import ServiceContainer

logger = logging.getLogger("autorag.folder_watcher")

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({
    ".txt",
    ".md",
    ".markdown",
    ".pdf",
    ".docx",
    ".xlsx",
    ".pptx",
    ".eml",
    ".html",
    ".htm",
    ".csv",
    ".json",
})

SKIP_SUFFIXES: tuple[str, ...] = (
    ".tmp",
    ".part",
    ".crdownload",
    ".swp",
    ".swo",
    ".bak",
    "~",
)

SKIP_EXACT_NAMES: frozenset[str] = frozenset({
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
})

DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25MB
DEFAULT_MAX_CONCURRENT = 2
DEFAULT_MAX_FAILURES = 3
DEFAULT_BASE_BACKOFF_SECONDS = 30.0
MAX_BACKOFF_SECONDS = 3600.0
REPLACED_WITHIN_SECONDS = 60.0
FOLDER_REPLACED_WITHIN_SECONDS = 3600.0  # An export may delete the whole folder and take a while.

MAX_WATCH_DIRS = 32
MIN_INTERVAL_SECONDS = 0.1
MAX_INTERVAL_SECONDS = 3600.0
MIN_STABILITY_SECONDS = 0.0
MAX_STABILITY_SECONDS = 300.0
MIN_MAX_FILE_BYTES = 1
MAX_MAX_FILE_BYTES = 500 * 1024 * 1024  # 500MB

_EXACT_FORBIDDEN_ROOTS: tuple[str, ...] = (
    "/",
    "/Users",
    "/home",
    "/Volumes",
    "/mnt",
    "/media",
    "/tmp",
    "/private/tmp",
    "/var",
    "/private/var",
)

_SUBTREE_FORBIDDEN_DIRS: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/bin",
    "/sbin",
    "/usr",
    "/System",
    "/Library",
    "/Applications",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/root",
    "/run",
    "/var/run",
    "/private/var/run",
    "/var/log",
    "/private/var/log",
    "/var/db",
    "/private/var/db",
)

_HOME_SUBTREE_FORBIDDEN_REL: tuple[str, ...] = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".config/gcloud",
    "Library/Keychains",
)


class WatchDirError(ValueError):
    """Raised when a watch directory or watcher configuration value is invalid."""


class WatchDirConflictError(WatchDirError):
    """Raised when attempting to add a watch directory that is already configured."""


class WatchDirNotFoundError(WatchDirError):
    """Raised when attempting to remove a watch directory that is not configured."""


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
        if not math.isfinite(parsed):
            return default
        return max(minimum, parsed)
    except ValueError:
        return default


def _parse_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _parse_watch_dirs(raw: str) -> list[Path]:
    """Parse comma- or os.pathsep-separated watch directories."""
    if not raw or not raw.strip():
        return []
    parts: list[str] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if os.pathsep == ":":
            parts.extend(p.strip() for p in chunk.split(":") if p.strip())
        else:
            parts.extend(p.strip() for p in chunk.split(os.pathsep) if p.strip())
    seen: set[str] = set()
    dirs: list[Path] = []
    for item in parts:
        expanded = Path(os.path.expanduser(item))
        key = str(expanded)
        if key not in seen:
            seen.add(key)
            dirs.append(expanded)
    return dirs


def _folder_id(folder: Path, disks: dict[tuple[int, str], str | None]) -> list[Any]:
    """Which folder this is, and on which disk. An empty folder left where a disk was connected has another id."""
    found = folder.stat()
    mount = mount_of(folder)
    if mount not in disks:
        disks[mount] = disk_of(folder, get_data_dir())
    return [disks[mount], found.st_ino, int(getattr(found, "st_birthtime", 0))]


def _mounted_on_its_own(file: Path, device: int, disks: dict[tuple[int, str], str | None]) -> list[list[Any]]:
    """The disk of a file that is not on the disk of its folder. A container can get a single file from its host."""
    return [] if device == file.parent.stat().st_dev else [_folder_id(file, disks)]


def _same_place(before: Any, now: list[list[Any]]) -> bool:
    """Whether a path leads to where it led before: the same path on the same disks.

    A folder may be deleted and made again, as an export does. Only behind a share, where another disk
    may have taken the place of the first one, must the watched folder itself be the same.
    """
    return (
        isinstance(before, list) and len(before) == len(now)
        and (before[0] == now[0] or not str(now[0][0]).startswith(SHARE))
        and all(disk is not None and disk == known for (known, *_), (disk, *_) in zip(before, now, strict=True))
    )


def _folders_above(rel: str) -> list[Path]:
    """The folders of a file inside the watched one, from the outside in."""
    return list(Path(rel).parents)[::-1]


def _is_there(path: Path) -> bool:
    """Whether a file is at this path. Raises OSError when that can't be found out."""
    try:
        return not stat.S_ISDIR(path.lstat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        pass
    try:  # What iCloud leaves when it takes a file off the disk to save space.
        path.with_name(f".{path.name}.icloud").lstat()
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _may_be_there(path: Path) -> bool:
    try:
        return _is_there(path)
    except OSError:
        return True


def _nearest_folder(folder: Path, disks: dict[tuple[int, str], str | None]) -> tuple[Path | None, str | None]:
    """The folder itself, or the closest one above it that is there, and its disk."""
    try:
        for near in (folder, *folder.parents):
            if near.is_dir():
                return near, _folder_id(near, disks)[0]
    except OSError:
        pass
    return None, None


def _gone_from_disk(root: Path, entries: dict[str, dict[str, Any]], rels: Iterable[str]) -> set[str]:
    """Those of these missing files that are gone from their disk. For the others the disk itself may be away."""
    disks: dict[tuple[int, str], str | None] = {}
    near: dict[Path, tuple[Path | None, str | None]] = {}  # There may be thousands of files in one folder.
    gone = set()
    for rel in rels:
        folder = (root / rel).parent
        if folder not in near:
            near[folder] = _nearest_folder(folder, disks)
        there, disk = near[folder]
        read_from = entries[rel].get("folders")
        if there is None or not isinstance(read_from, list):
            continue
        # Every folder from there on down was on the disk that is there now.
        above = len(there.relative_to(root).parts) if there.is_relative_to(root) else 0
        if all(known == disk for known, *_ in read_from[above:]) and not _may_be_there(root / rel):
            gone.add(rel)
    return gone


def _can_be_used(entry: Any) -> bool:
    """Whether a record about a file is whole. One damaged record must not stop the others."""
    if not isinstance(entry, dict) or not isinstance(entry.get("gone_since", 0), int | float):
        return False
    folders = entry.get("folders", [])
    return isinstance(folders, list) and all(isinstance(folder, list) and folder for folder in folders)


def _was_long_gone(entry: dict[str, Any], folders: list[list[Any]]) -> bool:
    """Whether a name was free for so long that it may be used for something else now, such as the next scan.pdf."""
    limit = REPLACED_WITHIN_SECONDS if entry.get("folders") == folders else FOLDER_REPLACED_WITHIN_SECONDS
    return time.time() - entry.get("gone_since", time.time()) >= limit


def _respelled(root: Path, missing: list[str], new: list[str]) -> dict[str, str]:
    """Files whose name changed only in capitals or in how accents are written: old path to new path."""
    by_name: dict[str, list[str]] = {}
    for rel in new:
        by_name.setdefault(_same_name(rel).casefold(), []).append(rel)
    moved: dict[str, str] = {}
    for old in missing:
        found = by_name.get(_same_name(old).casefold(), [])
        if len(found) != 1:
            continue
        try:
            # A disk that ignores case still finds the file under its old name.
            same = os.path.samefile(root / old, root / found[0])
        except FileNotFoundError:
            same = _same_name(old) == _same_name(found[0])
        except OSError:
            same = False
        if same:
            moved[old] = found.pop()
    return moved


def _same_name(rel: str) -> str:
    return unicodedata.normalize("NFC", rel).lower()  # "Straße" and "Strasse" are two names, unless the disk says otherwise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON to disk via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def _is_ignored_name(name: str) -> bool:
    """Return True for dotfiles, Office lock files, and temp files."""
    lower = name.lower()
    if name.startswith(".") or name.startswith("~$"):
        return True
    if lower in SKIP_EXACT_NAMES:
        return True
    return any(lower.endswith(suffix) for suffix in SKIP_SUFFIXES)


def _safe_resolve(path: Path) -> Path:
    """Resolve ``path`` without raising on missing trailing components."""
    try:
        return path.resolve()
    except (OSError, RuntimeError):  # RuntimeError: a link to itself, before Python 3.13.
        return path.absolute()


def _paths_overlap_data_dir(candidate: Path, data_dir: Path) -> bool:
    """Return True when ``candidate`` equals, is inside, or is an ancestor of ``data_dir``."""
    resolved_candidate = _safe_resolve(candidate)
    resolved_data = _safe_resolve(data_dir)
    return (
        resolved_candidate == resolved_data
        or resolved_candidate.is_relative_to(resolved_data)
        or resolved_data.is_relative_to(resolved_candidate)
    )


def _validate_float_bound(name: str, value: Any, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WatchDirError(f"{name} must be a number.")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < minimum or parsed > maximum:
        raise WatchDirError(f"{name} must be between {minimum} and {maximum}.")
    return parsed


def _validate_int_bound(name: str, value: Any, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WatchDirError(f"{name} must be an integer.")
    if value < minimum or value > maximum:
        raise WatchDirError(f"{name} must be between {minimum} and {maximum}.")
    return value


def validate_watch_dir(
    raw_path: str,
    *,
    data_dir: Path | None = None,
) -> Path:
    """Validate and resolve a local watch directory against safety and confinement rules."""
    if not isinstance(raw_path, str):
        raise WatchDirError("Watch directory path must be a string.")
    if "\x00" in raw_path:
        raise WatchDirError("Watch directory path must not contain NUL bytes.")
    stripped = raw_path.strip()
    if not stripped:
        raise WatchDirError("Watch directory path must not be empty.")

    expanded_str = os.path.expanduser(stripped)
    candidate = Path(expanded_str)
    if not candidate.is_absolute():
        raise WatchDirError(f"Watch directory path must be absolute: {stripped}")

    if not candidate.exists():
        raise WatchDirError(f"Watch directory does not exist: {candidate}")
    if not candidate.is_dir():
        raise WatchDirError(f"Watch path is not a directory: {candidate}")

    try:
        resolved = candidate.resolve(strict=True)
        with os.scandir(resolved) as probe:
            next(probe, None)
    except OSError as exc:
        raise WatchDirError(f"Watch directory is not readable ({candidate}): {exc}") from exc

    # Reject exact-only broad root directories.
    exact_forbidden: set[Path] = set()
    for root_str in _EXACT_FORBIDDEN_ROOTS:
        root_path = Path(root_str)
        exact_forbidden.add(root_path)
        if root_path.exists():
            exact_forbidden.add(_safe_resolve(root_path))
    try:
        home_path = Path.home()
        exact_forbidden.add(home_path)
        exact_forbidden.add(_safe_resolve(home_path))
    except RuntimeError:
        pass

    if resolved in exact_forbidden:
        raise WatchDirError(
            f"Refusing to watch broad root directory: {resolved}. Choose a specific subdirectory."
        )

    # Reject system and credential subtrees.
    subtree_forbidden: list[Path] = []
    for sys_str in _SUBTREE_FORBIDDEN_DIRS:
        sys_path = Path(sys_str)
        subtree_forbidden.append(sys_path)
        if sys_path.exists():
            resolved_sys = _safe_resolve(sys_path)
            if resolved_sys != sys_path:
                subtree_forbidden.append(resolved_sys)

    try:
        home_candidates = {Path.home(), _safe_resolve(Path.home())}
    except RuntimeError:
        home_candidates = set()

    for home_base in home_candidates:
        for rel in _HOME_SUBTREE_FORBIDDEN_REL:
            cred_path = home_base / rel
            subtree_forbidden.append(cred_path)
            if cred_path.exists():
                resolved_cred = _safe_resolve(cred_path)
                if resolved_cred != cred_path:
                    subtree_forbidden.append(resolved_cred)

    for forbidden in subtree_forbidden:
        if resolved == forbidden or resolved.is_relative_to(forbidden):
            raise WatchDirError(
                f"Refusing to watch protected system or credential directory: {resolved}"
            )

    # Reject any path equal to, inside, or an ancestor of JR_DATA_DIR / container.data_dir.
    active_data_dir = _safe_resolve(data_dir if data_dir is not None else get_data_dir())
    if _paths_overlap_data_dir(resolved, active_data_dir):
        raise WatchDirError(
            f"Watch directory must not equal, lie inside, or contain the JR AutoRAG data directory ({active_data_dir})."
        )

    # Optional enterprise confinement via AUTORAG_WATCH_ALLOWED_BASE_DIRS.
    raw_allowed = os.environ.get("AUTORAG_WATCH_ALLOWED_BASE_DIRS", "").strip()
    if raw_allowed:
        allowed_bases = [_safe_resolve(base) for base in _parse_watch_dirs(raw_allowed)]
        if not allowed_bases or not any(
            resolved == base or resolved.is_relative_to(base) for base in allowed_bases
        ):
            raise WatchDirError(
                f"Watch directory {resolved} is outside AUTORAG_WATCH_ALLOWED_BASE_DIRS."
            )

    return resolved


def _validate_configured_watch_dirs(
    candidates: list[str] | list[Path],
    *,
    source: str,
    data_dir: Path | None = None,
) -> tuple[Path, ...]:
    """Validate configured watch directories, skipping and warning on unsafe or invalid paths."""
    validated: list[Path] = []
    seen: set[str] = set()
    for item in candidates:
        if isinstance(item, Path):
            raw = str(item)
        elif isinstance(item, str):
            raw = item
        else:
            logger.warning("Ignoring non-string watch directory entry in %s", source)
            continue

        if not raw.strip() or "\x00" in raw:
            logger.warning("Ignoring invalid watch directory entry in %s", source)
            continue

        try:
            resolved = validate_watch_dir(raw, data_dir=data_dir)
        except WatchDirError as exc:
            logger.warning("Skipping disallowed watch directory from %s (%r): %s", source, raw, exc)
            continue

        key = str(resolved)
        if key not in seen:
            seen.add(key)
            validated.append(resolved)
        if len(validated) >= MAX_WATCH_DIRS:
            break
    return tuple(validated)


@dataclass(frozen=True)
class FolderWatcherConfig:
    """Configuration for FolderWatcher."""

    watch_dirs: tuple[Path, ...] = ()
    interval_seconds: float = 5.0
    stability_seconds: float = 2.0
    recursive: bool = False
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    max_failures: int = DEFAULT_MAX_FAILURES
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS

    @property
    def enabled(self) -> bool:
        return len(self.watch_dirs) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "watch_dirs": [str(p) for p in self.watch_dirs],
            "interval_seconds": self.interval_seconds,
            "stability_seconds": self.stability_seconds,
            "recursive": self.recursive,
            "max_file_bytes": self.max_file_bytes,
        }

    @classmethod
    def from_env(cls, *, data_dir: Path | None = None) -> FolderWatcherConfig:
        raw_dirs = os.environ.get("AUTORAG_WATCH_DIRS", "")
        validated_dirs = _validate_configured_watch_dirs(
            _parse_watch_dirs(raw_dirs),
            source="AUTORAG_WATCH_DIRS",
            data_dir=data_dir,
        )
        return cls(
            watch_dirs=validated_dirs,
            interval_seconds=_parse_float_env(
                "AUTORAG_WATCH_INTERVAL_SECONDS", 5.0, minimum=MIN_INTERVAL_SECONDS
            ),
            stability_seconds=_parse_float_env(
                "AUTORAG_WATCH_STABILITY_SECONDS", 2.0, minimum=MIN_STABILITY_SECONDS
            ),
            recursive=_parse_bool_env("AUTORAG_WATCH_RECURSIVE", False),
            max_file_bytes=_parse_int_env(
                "AUTORAG_WATCH_MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES, minimum=MIN_MAX_FILE_BYTES
            ),
        )

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        *,
        data_dir: Path | None = None,
    ) -> FolderWatcherConfig:
        """Load environment defaults and overlay persisted ``watcher_config.json`` if present."""
        base = cls.from_env(data_dir=data_dir)
        path = config_path if config_path is not None else data_path("watcher_config.json")
        if not path.exists():
            return base

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("watcher_config.json root must be a JSON object")
        except Exception as exc:
            logger.warning(
                "Failed to load watcher config %s; falling back to environment defaults: %s",
                path,
                exc,
            )
            return base

        watch_dirs = base.watch_dirs
        if "watch_dirs" in raw:
            raw_watch_dirs = raw["watch_dirs"]
            if isinstance(raw_watch_dirs, list):
                watch_dirs = _validate_configured_watch_dirs(
                    raw_watch_dirs,
                    source=str(path),
                    data_dir=data_dir,
                )
            else:
                logger.warning("Ignoring invalid watch_dirs in %s", path)

        interval_seconds = base.interval_seconds
        if "interval_seconds" in raw:
            try:
                interval_seconds = _validate_float_bound(
                    "interval_seconds",
                    raw["interval_seconds"],
                    minimum=MIN_INTERVAL_SECONDS,
                    maximum=MAX_INTERVAL_SECONDS,
                )
            except WatchDirError as exc:
                logger.warning("Ignoring invalid interval_seconds in %s: %s", path, exc)

        stability_seconds = base.stability_seconds
        if "stability_seconds" in raw:
            try:
                stability_seconds = _validate_float_bound(
                    "stability_seconds",
                    raw["stability_seconds"],
                    minimum=MIN_STABILITY_SECONDS,
                    maximum=MAX_STABILITY_SECONDS,
                )
            except WatchDirError as exc:
                logger.warning("Ignoring invalid stability_seconds in %s: %s", path, exc)

        recursive = base.recursive
        if "recursive" in raw:
            if isinstance(raw["recursive"], bool):
                recursive = raw["recursive"]
            else:
                logger.warning("Ignoring invalid recursive flag in %s", path)

        max_file_bytes = base.max_file_bytes
        if "max_file_bytes" in raw:
            try:
                max_file_bytes = _validate_int_bound(
                    "max_file_bytes",
                    raw["max_file_bytes"],
                    minimum=MIN_MAX_FILE_BYTES,
                    maximum=MAX_MAX_FILE_BYTES,
                )
            except WatchDirError as exc:
                logger.warning("Ignoring invalid max_file_bytes in %s: %s", path, exc)

        return replace(
            base,
            watch_dirs=watch_dirs,
            interval_seconds=interval_seconds,
            stability_seconds=stability_seconds,
            recursive=recursive,
            max_file_bytes=max_file_bytes,
        )


@dataclass
class _PendingObservation:
    """Tracks a file waiting to pass stability debounce."""

    mtime_ns: int
    size: int
    first_seen_mono: float
    seen_scans: int = 1


@dataclass
class _FailureRecord:
    """Per-file failure and dead-letter backoff state."""

    count: int = 0
    last_error: str = ""
    last_mtime_ns: int = 0
    last_size: int = 0
    next_retry_mono: float = 0.0
    dead_lettered: bool = False
    last_failed_at: str = ""


@dataclass
class _RootState:
    """Live health state for one watched root."""

    configured_path: str
    resolved_path: str | None = None
    status: str = "pending"  # ok | unavailable | pending
    last_warning: str | None = None
    last_scan_at: str | None = None


@dataclass
class _DiscoveredFile:
    """Validated file candidate inside a confined root."""

    root_key: str
    root_name: str
    rel_posix: str
    resolved_path: Path
    mtime_ns: int
    size: int
    folders: list[list[Any]] = field(default_factory=list)


def _place_of(file: _DiscoveredFile) -> str:
    """The path and the disks that a document was read from, for comparing only. Empty when a disk has no ID."""
    disks = [disk for disk, *_ in file.folders]
    if not disks or None in disks:
        return ""
    root = file.folders[0] if str(disks[0]).startswith(SHARE) else []  # As in _same_place.
    return hashlib.sha256(json.dumps([file.root_key, file.rel_posix, disks, root]).encode()).hexdigest()


@dataclass
class _RootScanResult:
    """Synchronous filesystem walk outcome for a single watched root."""

    ok: bool
    root_key: str
    root_name: str
    files: dict[str, _DiscoveredFile] = field(default_factory=dict)
    skipped_unsafe: int = 0
    skipped_oversized: int = 0
    warning: str | None = None


class FolderWatcher:
    """Opt-in local directory watcher with manifest deduplication and stability debounce."""

    MANIFEST_VERSION = 1
    CONFIG_VERSION = 1

    def __init__(
        self,
        container: ServiceContainer,
        config: FolderWatcherConfig | None = None,
        *,
        manifest_path: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self._container = container
        self._config_path = config_path or data_path("watcher_config.json")
        self._config = config or FolderWatcherConfig.load(
            self._config_path, data_dir=getattr(container, "data_dir", None)
        )
        self._manifest_path = manifest_path or data_path("watcher_manifest.json")
        self._manifest_roots: dict[str, dict[str, dict[str, Any]]] = {}
        self._pending: dict[tuple[str, str], _PendingObservation] = {}
        self._failures: dict[tuple[str, str], _FailureRecord] = {}
        self._root_states: dict[str, _RootState] = {
            str(root): _RootState(configured_path=str(root))
            for root in self._config.watch_dirs
        }
        self._scan_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._wake_event = asyncio.Event()
        self._semaphore = asyncio.Semaphore(max(1, self._config.max_concurrent))
        self._title_lock = threading.Lock()
        self._titles_taken: set[str] = set()  # by files that are being read
        self._left_over: dict[tuple[str, str], str] = {}
        self._not_marked: set[str] = set()  # documents without a file, when the marks could not be saved
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._last_scan_at: str | None = None
        self._last_scan_summary: dict[str, Any] | None = None
        self._warnings: list[str] = []

        self._load_manifest()
        self._note_folders_that_are_gone()

    @property
    def config(self) -> FolderWatcherConfig:
        return self._config

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    def _load_manifest(self) -> None:
        if not self._manifest_path.exists():
            self._manifest_roots = {}
            return
        try:
            raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            roots = raw.get("roots", {}) if isinstance(raw, dict) else {}
            if isinstance(roots, dict):
                self._manifest_roots = {
                    str(root_key): {rel: entry for rel, entry in entries.items() if _can_be_used(entry)}
                    for root_key, entries in roots.items()
                    if isinstance(entries, dict)
                }
            else:
                self._manifest_roots = {}
        except Exception as exc:
            logger.warning("Failed to load watcher manifest %s; starting fresh: %s", self._manifest_path, exc)
            self._manifest_roots = {}

    def _note_folders_that_are_gone(self) -> None:
        """A watched folder that is missing when the app starts is not in the list, so no scan would notice."""
        active = self._active_root_keys()
        noted = False
        for root, entries in self._manifest_roots.items():
            for rel in self._just_gone(Path(root), entries, list(entries)) if root not in active else ():
                entries[rel]["gone_since"] = time.time()
                noted = True
        if noted:
            with contextlib.suppress(OSError):
                self._save_manifest()

    def _save_manifest(self) -> None:
        payload = {
            "version": self.MANIFEST_VERSION,
            "updated_at": datetime.now(UTC).isoformat(),
            "roots": self._manifest_roots,
        }
        _atomic_write_json(self._manifest_path, payload)

    def _save_config(self, config: FolderWatcherConfig) -> None:
        payload = {
            "version": self.CONFIG_VERSION,
            "updated_at": datetime.now(UTC).isoformat(),
            **config.to_dict(),
        }
        _atomic_write_json(self._config_path, payload)

    async def start(self) -> None:
        """Start background polling loop if watch directories are configured."""
        async with self._lifecycle_lock:
            if not self._config.enabled:
                return
            if self._task is not None and not self._task.done():
                self._wake_event.set()
                return
            self._running = True
            self._wake_event.clear()
            self._task = asyncio.create_task(self._poll_loop(), name="autorag-folder-watcher")

    async def stop(self) -> None:
        """Stop background polling loop cleanly."""
        async with self._lifecycle_lock:
            self._running = False
            self._wake_event.set()
            task = self._task
            self._task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _poll_loop(self) -> None:
        while self._running:
            self._wake_event.clear()
            try:
                await self.scan_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("FolderWatcher scan cycle failed")
            if not self._running:
                break
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._wake_event.wait(),
                    timeout=self._config.interval_seconds,
                )

    def _matches_watch_dir(self, existing: Path, target_raw: str, target_resolved: Path | None) -> bool:
        existing_str = str(existing)
        if existing_str == target_raw:
            return True
        if target_resolved is not None:
            if existing_str == str(target_resolved):
                return True
            state = self._root_states.get(existing_str)
            if state is not None and state.resolved_path == str(target_resolved):
                return True
            if _safe_resolve(existing) == target_resolved:
                return True
        return False

    async def add_watch_dir(self, path: str) -> dict[str, Any]:
        """Validate, persist, and start watching a new local directory at runtime."""
        resolved = await run_in_threadpool(
            validate_watch_dir,
            path,
            data_dir=self._container.data_dir,
        )
        resolved_str = str(resolved)

        async with self._scan_lock:
            for existing in self._config.watch_dirs:
                if self._matches_watch_dir(existing, resolved_str, resolved):
                    raise WatchDirConflictError(f"Directory is already being watched: {resolved}")
            if len(self._config.watch_dirs) >= MAX_WATCH_DIRS:
                raise WatchDirError(f"Maximum of {MAX_WATCH_DIRS} watched directories reached.")

            new_config = replace(self._config, watch_dirs=(*self._config.watch_dirs, resolved))
            await run_in_threadpool(self._save_config, new_config)
            self._config = new_config
            self._root_states[resolved_str] = _RootState(
                configured_path=resolved_str,
                resolved_path=resolved_str,
            )

        await self.start()
        self._wake_event.set()
        publish_monitoring_event("watcher_config", {"action": "add_dir", "path": resolved_str})
        return self.get_status()

    async def remove_watch_dir(self, path: str) -> dict[str, Any]:
        """Remove a configured watch directory, prune its state, persist, and stop if empty."""
        if not isinstance(path, str) or "\x00" in path or not path.strip():
            raise WatchDirError("Watch directory path must be a non-empty string.")
        raw = path.strip()
        expanded = Path(os.path.expanduser(raw))
        expanded_str = str(expanded)
        resolved_target = _safe_resolve(expanded) if expanded.is_absolute() else None

        should_stop = False
        matched_str = ""

        async with self._scan_lock:
            matched: Path | None = None
            for existing in self._config.watch_dirs:
                if self._matches_watch_dir(existing, raw, resolved_target) or self._matches_watch_dir(
                    existing, expanded_str, resolved_target
                ):
                    matched = existing
                    break

            if matched is None:
                raise WatchDirNotFoundError(f"Watched directory not found: {raw}")

            matched_str = str(matched)
            remaining_dirs = tuple(d for d in self._config.watch_dirs if d != matched)
            new_config = replace(self._config, watch_dirs=remaining_dirs)
            await run_in_threadpool(self._save_config, new_config)
            self._config = new_config

            removed_state = self._root_states.pop(matched_str, None)

            # Determine root keys exclusively owned by the removed directory.
            still_active_keys = self._active_root_keys()
            candidate_prune_keys: set[str] = {matched_str, str(_safe_resolve(matched))}
            if removed_state is not None and removed_state.resolved_path:
                candidate_prune_keys.add(removed_state.resolved_path)
            prune_keys = candidate_prune_keys - still_active_keys

            for pending_key in [k for k in self._pending if k[0] in prune_keys]:
                self._pending.pop(pending_key, None)
            for failure_key in [k for k in self._failures if k[0] in prune_keys]:
                self._failures.pop(failure_key, None)

            manifest_changed = False
            for root_key in list(prune_keys):
                if root_key in self._manifest_roots:
                    self._manifest_roots.pop(root_key, None)
                    manifest_changed = True
            if manifest_changed:
                await run_in_threadpool(self._save_manifest)

            should_stop = not self._config.enabled

        # Release _scan_lock before calling stop() so any in-flight scan cannot deadlock.
        if should_stop:
            await self.stop()
        else:
            self._wake_event.set()

        publish_monitoring_event("watcher_config", {"action": "remove_dir", "path": matched_str})
        return self.get_status()

    async def update_config(
        self,
        *,
        interval_seconds: float | None = None,
        stability_seconds: float | None = None,
        recursive: bool | None = None,
        max_file_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Validate, persist, and apply runtime watcher configuration updates."""
        updates: dict[str, Any] = {}
        if interval_seconds is not None:
            updates["interval_seconds"] = _validate_float_bound(
                "interval_seconds",
                interval_seconds,
                minimum=MIN_INTERVAL_SECONDS,
                maximum=MAX_INTERVAL_SECONDS,
            )
        if stability_seconds is not None:
            updates["stability_seconds"] = _validate_float_bound(
                "stability_seconds",
                stability_seconds,
                minimum=MIN_STABILITY_SECONDS,
                maximum=MAX_STABILITY_SECONDS,
            )
        if recursive is not None:
            if not isinstance(recursive, bool):
                raise WatchDirError("recursive must be a boolean.")
            updates["recursive"] = recursive
        if max_file_bytes is not None:
            updates["max_file_bytes"] = _validate_int_bound(
                "max_file_bytes",
                max_file_bytes,
                minimum=MIN_MAX_FILE_BYTES,
                maximum=MAX_MAX_FILE_BYTES,
            )
        async with self._scan_lock:
            new_config = replace(self._config, **updates) if updates else self._config

            if new_config.recursive:
                active_data_dir = _safe_resolve(self._container.data_dir)
                for root in new_config.watch_dirs:
                    if _paths_overlap_data_dir(root, active_data_dir):
                        raise WatchDirError(
                            f"Cannot enable recursive watching because {root} overlaps JR AutoRAG data directory ({active_data_dir})."
                        )

            await run_in_threadpool(self._save_config, new_config)
            self._config = new_config

        self._wake_event.set()
        publish_monitoring_event(
            "watcher_config",
            {"action": "update_config", "fields": sorted(updates.keys())},
        )
        return self.get_status()

    def _scan_root_sync(self, configured_root: Path) -> _RootScanResult:
        """Walk a single watched root safely in a worker thread."""
        try:
            if not configured_root.exists():
                return _RootScanResult(
                    ok=False,
                    root_key=str(configured_root),
                    root_name=configured_root.name or str(configured_root),
                    warning=f"Watched directory is unavailable or unmounted: {configured_root}",
                )
            if not configured_root.is_dir():
                return _RootScanResult(
                    ok=False,
                    root_key=str(configured_root),
                    root_name=configured_root.name or str(configured_root),
                    warning=f"Watched path is not a directory: {configured_root}",
                )
            resolved_root = configured_root.resolve(strict=True)
            disks: dict[tuple[int, str], str | None] = {}
            folder_ids = {resolved_root: _folder_id(resolved_root, disks)}
            # Probe readability right away so unmounted/unreadable roots fail cleanly.
            with os.scandir(resolved_root) as probe:
                list(probe)
        except OSError as exc:
            return _RootScanResult(
                ok=False,
                root_key=str(configured_root),
                root_name=configured_root.name or str(configured_root),
                warning=f"Watched directory is unreadable ({configured_root}): {exc}",
            )

        root_key = str(resolved_root)
        root_name = resolved_root.name or root_key
        files: dict[str, _DiscoveredFile] = {}
        skipped_unsafe = 0
        skipped_oversized = 0
        visited_dirs: set[Path] = {resolved_root}

        def walk_dir(current_dir: Path) -> None:
            nonlocal skipped_unsafe, skipped_oversized
            with os.scandir(current_dir) as it:
                entries = list(it)

            for entry in entries:
                if _is_ignored_name(entry.name):
                    continue

                entry_path = Path(entry.path)
                try:
                    is_symlink = entry.is_symlink()
                    resolved_entry = entry_path.resolve(strict=True)
                except OSError:
                    skipped_unsafe += 1
                    continue

                # Strict root confinement: reject any symlink or path escaping root.
                if not resolved_entry.is_relative_to(resolved_root):
                    skipped_unsafe += 1
                    logger.warning(
                        "FolderWatcher rejected path escaping root %s: %s -> %s",
                        resolved_root,
                        entry_path,
                        resolved_entry,
                    )
                    continue

                try:
                    if resolved_entry.is_dir():
                        if self._config.recursive and not is_symlink and resolved_entry not in visited_dirs:
                            visited_dirs.add(resolved_entry)
                            walk_dir(resolved_entry)
                        elif self._config.recursive and is_symlink:
                            # Skip symlinked subdirectories to avoid loops/duplication.
                            skipped_unsafe += 1
                        continue
                    if not resolved_entry.is_file():
                        continue
                except OSError:
                    continue

                if resolved_entry.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue

                rel_posix = resolved_entry.relative_to(resolved_root).as_posix()
                try:
                    stat_result = resolved_entry.stat()
                    for folder in _folders_above(rel_posix):
                        if resolved_root / folder not in folder_ids:
                            folder_ids[resolved_root / folder] = _folder_id(resolved_root / folder, disks)
                    on_its_own = _mounted_on_its_own(resolved_entry, stat_result.st_dev, disks)
                except OSError:
                    continue

                if stat_result.st_size > self._config.max_file_bytes:
                    skipped_oversized += 1
                    continue

                files[rel_posix] = _DiscoveredFile(
                    root_key=root_key,
                    root_name=root_name,
                    rel_posix=rel_posix,
                    resolved_path=resolved_entry,
                    mtime_ns=stat_result.st_mtime_ns,
                    size=stat_result.st_size,
                    folders=[
                        *(folder_ids[resolved_root / folder] for folder in _folders_above(rel_posix)), *on_its_own,
                    ],
                )

        try:
            walk_dir(resolved_root)
        except OSError as exc:
            return _RootScanResult(
                ok=False,
                root_key=root_key,
                root_name=root_name,
                warning=f"Error scanning watched directory {configured_root}: {exc}",
            )

        return _RootScanResult(
            ok=True,
            root_key=root_key,
            root_name=root_name,
            files=files,
            skipped_unsafe=skipped_unsafe,
            skipped_oversized=skipped_oversized,
        )

    def _has_duplicate_root_name(self, root_name: str) -> bool:
        matches = 0
        for root in self._config.watch_dirs:
            state = self._root_states.get(str(root))
            if state is not None and state.resolved_path:
                name = Path(state.resolved_path).name or state.resolved_path
            else:
                name = root.name or str(root)
            if name == root_name:
                matches += 1
                if matches > 1:
                    return True
        return False

    def _compute_title(self, candidate: _DiscoveredFile) -> str:
        if len(self._config.watch_dirs) > 1:
            if self._has_duplicate_root_name(candidate.root_name):
                root_hash = hashlib.sha256(candidate.root_key.encode("utf-8")).hexdigest()[:6]
                return f"{candidate.root_name}-{root_hash}/{candidate.rel_posix}"
            return f"{candidate.root_name}/{candidate.rel_posix}"
        return candidate.rel_posix

    def _paths_of(self, document_ids: set[Any]) -> list[tuple[str, str]]:
        """The watched files that have these documents.

        A folder that is no longer watched counts only while the file is still in it: it may have been moved.
        """
        active = self._active_root_keys()
        return [
            (root, rel)
            for root, entries in list(self._manifest_roots.items())
            for rel, entry in list(entries.items())
            if entry.get("document_id") in document_ids and (root in active or _may_be_there(Path(root) / rel))
        ]

    @staticmethod
    def _just_gone(root: Path, entries: dict[str, dict[str, Any]], rels: Iterable[str]) -> set[str]:
        """Those of these files that are gone from their disk and were not known to be."""
        return _gone_from_disk(root, entries, [rel for rel in rels if "gone_since" not in entries[rel]])

    def _is_of_another_file(self, document_id: str, path: Path) -> bool:
        """Whether a watched file other than this one, by whatever name, has this document."""
        for root, rel in self._paths_of({document_id}):
            try:
                if not os.path.samefile(Path(root) / rel, path):
                    return True
            except OSError:  # Gone, or on a disk that is not connected.
                return True
        return False

    def _find_title(self, candidate: _DiscoveredFile, file_sha256: str) -> tuple[str, str | None, str | None]:
        """A title for a file whose document is not known for certain.

        Returns the title, the id of a document that was read from the same bytes, and the title of a
        document from other bytes that this file must not write over. The title stays taken until it is given back.
        """
        store = self._container.document_store
        plain = self._compute_title(candidate)
        taken = store.get_by_title(plain)
        if taken is not None and taken.metadata.get("watch_source") != "folder_watcher":
            plain = f"{plain} [watched:{candidate.root_name}]"
        title, number, beside = plain, 1, None
        with self._title_lock:
            while True:
                found = store.get_by_title(title)
                if found is None and (left := store.get(self._left_over.pop((file_sha256, candidate.rel_posix), ""))):
                    return left.title, left.id, None
                if found is None and title.strip().casefold() not in self._titles_taken:
                    self._titles_taken.add(title.strip().casefold())
                    return title, None, beside
                if found is not None and found.metadata.get("file_bytes_sha256") == file_sha256:
                    return found.title, found.id, None
                beside = beside or plain
                number += 1
                title = f"{plain} ({number})"

    def _find_left_over(self) -> dict[tuple[str, str], str]:
        """Documents that no watched file has, by their bytes and path: from a folder that may be added again.

        Its titles change when the number of watched folders does. Two that look the same are left out.
        """
        documents = {d.id: d for d in self._container.document_store.list() if d.metadata.get("watch_source") == "folder_watcher"}
        for root, rel in self._paths_of(set(documents)):
            documents.pop(self._manifest_roots[root][rel]["document_id"], None)
        by_file: dict[tuple[str, str], list[str]] = {}
        for document in documents.values():
            key = (document.metadata.get("file_bytes_sha256", ""), document.metadata.get("watch_relative_path", ""))
            by_file.setdefault(key, []).append(document.id)
        return {key: ids[0] for key, ids in by_file.items() if len(ids) == 1}

    def _existing_doc_ids_sync(self, doc_ids: set[str]) -> set[str]:
        """Check which document IDs still exist in the store (worker thread)."""
        return {
            doc_id
            for doc_id in doc_ids
            if doc_id and self._container.document_store.get(doc_id) is not None
        }

    def _mark_missing_sync(self, found: set[str], missing: set[str]) -> int:
        """Say in the Library which documents have no file any more. The documents stay as they are."""
        store = self._container.document_store
        changed = 0
        for doc_id, mark in [*((doc_id, "") for doc_id in found), *((doc_id, "yes") for doc_id in missing - self._with_a_file(missing))]:
            document = store.get(doc_id)
            if document is not None and document.metadata.get("watch_missing", "") != mark:
                changed += store.update_metadata_fields(doc_id, {"watch_missing": mark})
        return changed

    def _with_a_file(self, document_ids: set[str]) -> set[str]:
        """Those of these documents that a watched file still has."""
        entries = [self._manifest_roots[root][rel] for root, rel in self._paths_of(document_ids)]
        return {entry["document_id"] for entry in entries if not entry.get("missing")}

    def _ingest_candidate_sync(
        self,
        candidate: _DiscoveredFile,
        existing_entry: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Re-verify confinement, read bounded bytes, check SHA-256, and ingest if changed."""
        try:
            root_path = Path(candidate.root_key).resolve(strict=True)
            verified_path = candidate.resolved_path.resolve(strict=True)
        except OSError:
            return {"status": "skipped_unsafe"}

        if not verified_path.is_relative_to(root_path):
            logger.warning(
                "FolderWatcher rejected TOCTOU path escape on read: %s outside %s",
                verified_path,
                root_path,
            )
            return {"status": "skipped_unsafe"}

        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(str(verified_path), open_flags)
        except OSError as exc:
            if exc.errno in {errno.ELOOP, errno.EISDIR, errno.ENXIO}:
                logger.warning(
                    "FolderWatcher rejected unsafe file open (%s): %s",
                    verified_path,
                    exc,
                )
                return {"status": "skipped_unsafe"}
            raise

        try:
            with os.fdopen(fd, "rb") as handle:
                fd = -1
                st = os.fstat(handle.fileno())
                if not stat.S_ISREG(st.st_mode):
                    logger.warning(
                        "FolderWatcher rejected non-regular file on open: %s (mode=%o)",
                        verified_path,
                        st.st_mode,
                    )
                    return {"status": "skipped_unsafe"}
                if st.st_size > self._config.max_file_bytes:
                    return {"status": "skipped_oversized"}
                # While the file is open its disk stays connected, so this is where the bytes come from.
                disks: dict[tuple[int, str], str | None] = {}
                folders = [_folder_id(root_path / folder, disks) for folder in _folders_above(candidate.rel_posix)]
                folders += _mounted_on_its_own(verified_path, st.st_dev, disks)
                if folders != candidate.folders:
                    return {"status": "skipped_unstable"}
                raw_bytes = handle.read(self._config.max_file_bytes + 1)
        finally:
            if fd >= 0:
                os.close(fd)

        if len(raw_bytes) > self._config.max_file_bytes:
            return {"status": "skipped_oversized"}

        known = self._container.document_store.get(str((existing_entry or {}).get("document_id") or ""))
        if not raw_bytes and known is not None:
            return {"status": "emptied", "title": known.title}

        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        if existing_entry and existing_entry.get("file_bytes_sha256") == file_sha256:
            doc_id = existing_entry.get("document_id")
            if doc_id and self._container.document_store.get(doc_id) is not None:
                return {
                    "status": "unchanged_hash",
                    "file_bytes_sha256": file_sha256,
                    "document_id": doc_id,
                    "copy": existing_entry.get("copy", False) or _was_long_gone(existing_entry, candidate.folders),
                    "title": existing_entry.get("title") or self._compute_title(candidate),
                }

        is_an_edit = (
            existing_entry is not None and known is not None
            and _same_place(existing_entry.get("folders"), candidate.folders)
            # An edit is newer. An older file may be from another disk with the same ID.
            and candidate.mtime_ns >= existing_entry.get("mtime_ns", 0)
            # The document was read from another file, which only had the same bytes.
            and not existing_entry.get("copy")
            and not _was_long_gone(existing_entry, candidate.folders)
            and not self._is_of_another_file(known.id, verified_path)
        )
        title, same_bytes, beside = self._find_title(candidate, file_sha256)
        if same_bytes is not None:
            if not is_an_edit or not self._is_of_another_file(same_bytes, verified_path):
                document = self._container.document_store.get(same_bytes)
                place = _place_of(candidate)
                return {
                    "status": "unchanged_hash", "file_bytes_sha256": file_sha256, "document_id": same_bytes, "title": title,
                    "copy": (
                        not place or document is None or document.metadata.get("watch_place") != place
                        # On this disk the name had another text meanwhile, so this may be a second file with the first text.
                        or (existing_entry is not None and _same_place(existing_entry.get("folders"), candidate.folders))
                    ),
                }
            return self._store_candidate(candidate, verified_path, raw_bytes, file_sha256, known.title, replaces=True)
        try:
            if is_an_edit:
                return self._store_candidate(candidate, verified_path, raw_bytes, file_sha256, known.title, replaces=True)
            outcome = self._store_candidate(candidate, verified_path, raw_bytes, file_sha256, title, replaces=False)
        finally:
            with self._title_lock:
                self._titles_taken.discard(title.strip().casefold())
        return {**outcome, "beside": beside}

    def _store_candidate(
        self, candidate: _DiscoveredFile, verified_path: Path, raw_bytes: bytes, file_sha256: str, title: str, *, replaces: bool,
    ) -> dict[str, Any]:
        """Read the bytes into a document: a new one, or in place of the one with this title."""
        auth_enabled = get_auth().require_auth()
        default_public, new_doc_public = resolve_acl_defaults(auth_enabled)
        enforcer = get_acl_enforcer(default_public=default_public)

        def set_access_rule(document_id: str) -> None:
            if enforcer.store.get(document_id) is None:
                enforcer.create_acl_for_document(
                    document_id, owner="folder_watcher", public=not auth_enabled or new_doc_public,
                )

        content_type, _ = mimetypes.guess_type(verified_path.name)
        result = self._container.ingest.ingest_file(
            title=title,
            content=raw_bytes,
            metadata={
                "filename": verified_path.name,
                "content_type": content_type or "application/octet-stream",
                "watch_source": "folder_watcher",
                "watch_relative_path": candidate.rel_posix,
                "watch_place": _place_of(candidate),
                "watch_file": f"{candidate.root_name}/{candidate.rel_posix}, "
                f"saved {datetime.fromtimestamp(candidate.mtime_ns / 1e9):%Y-%m-%d %H:%M}",
                "file_bytes_sha256": file_sha256,
            },
            sync=not replaces,
            on_duplicate="replace" if replaces else "reject",
            before_store=set_access_rule,
        )

        get_cache_manager().queries.invalidate_all()
        get_disk_query_cache().clear()

        get_audit_log().log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.INGEST,
            details={
                "source": "folder_watcher",
                "document_id": result.document_id,
                "title": result.title,
                "relative_path": candidate.rel_posix,
                "file_bytes_sha256": file_sha256,
                "chunk_count": result.chunk_count,
                "updated": replaces,
            },
        ))

        return {
            "status": "updated" if replaces else "ingested",
            "file_bytes_sha256": file_sha256,
            "document_id": result.document_id,
            "title": result.title,
        }

    async def scan_once(self, *, force: bool = False, retry_failed: bool = False) -> dict[str, Any]:
        """Run one scan cycle across all configured roots."""
        async with self._scan_lock:
            started_mono = time.monotonic()
            now_iso = datetime.now(UTC).isoformat()
            summary: dict[str, Any] = {
                "enabled": self._config.enabled,
                "scanned_at": now_iso,
                "scanned_roots": 0,
                "unavailable_roots": 0,
                "ingested": 0,
                "updated": 0,
                "skipped_unchanged": 0,
                "skipped_unstable": 0,
                "skipped_unsafe": 0,
                "skipped_oversized": 0,
                "skipped_backoff": 0,
                "missing": 0,
                "failed": 0,
                "warnings": [],
                "duration_ms": 0.0,
            }
            if not self._config.enabled:
                self._last_scan_at = now_iso
                self._last_scan_summary = summary
                return summary

            prev_root_statuses = {
                str(root): self._root_states[str(root)].status
                for root in self._config.watch_dirs
                if str(root) in self._root_states
            }

            warnings: list[str] = []
            found: set[str] = set()  # documents whose file is there again
            missing = self._not_marked  # documents whose file can't be found
            self._not_marked = set()
            added_beside: dict[str, list[tuple[str, str]]] = {}
            emptied: dict[str, list[str]] = {}
            manifest_dirty = False
            work_items: list[tuple[_DiscoveredFile, dict[str, Any] | None]] = []

            for configured_root in self._config.watch_dirs:
                root_state = self._root_states.setdefault(
                    str(configured_root),
                    _RootState(configured_path=str(configured_root)),
                )
                scan_result = await run_in_threadpool(self._scan_root_sync, configured_root)
                root_state.last_scan_at = now_iso
                summary["skipped_unsafe"] += scan_result.skipped_unsafe
                summary["skipped_oversized"] += scan_result.skipped_oversized

                if not scan_result.ok:
                    summary["unavailable_roots"] += 1
                    root_state.status = "unavailable"
                    root_state.last_warning = scan_result.warning
                    if scan_result.warning:
                        warnings.append(scan_result.warning)
                        logger.warning(scan_result.warning)
                    # Unreadable/unmounted roots MUST preserve all indexed documents.
                    root_path = Path(os.path.realpath(configured_root))
                    entries = self._manifest_roots.get(str(root_path), {})
                    for rel in await run_in_threadpool(self._just_gone, root_path, entries, list(entries)):
                        entries[rel]["gone_since"] = time.time()
                        manifest_dirty = True
                    continue

                summary["scanned_roots"] += 1
                root_state.status = "ok"
                root_state.resolved_path = scan_result.root_key
                root_state.last_warning = None

                root_manifest = self._manifest_roots.setdefault(scan_result.root_key, {})
                seen_rel_paths = set(scan_result.files.keys())

                # Drop pending observations for files that vanished.
                for pending_key in list(self._pending.keys()):
                    if pending_key[0] == scan_result.root_key and pending_key[1] not in seen_rel_paths:
                        self._pending.pop(pending_key, None)

                root_path = Path(scan_result.root_key)
                not_seen = [rel for rel in root_manifest if rel not in seen_rel_paths]
                respelled = await run_in_threadpool(
                    _respelled, root_path, not_seen, [rel for rel in seen_rel_paths if rel not in root_manifest],
                ) if not_seen else {}
                for old_rel, new_rel in respelled.items():
                    if not _same_place(root_manifest[old_rel].get("folders"), scan_result.files[new_rel].folders):
                        continue
                    # Still the same document, with its access rule and its trust.
                    root_manifest[new_rel] = root_manifest.pop(old_rel)
                    not_seen.remove(old_rel)
                    manifest_dirty = True

                elsewhere = 0
                for rel_posix, candidate in scan_result.files.items():
                    entry = root_manifest.get(rel_posix)
                    # Another file under the same name says nothing about the folder the known one is in.
                    if entry is None or (entry.get("size"), entry.get("mtime_ns")) != (candidate.size, candidate.mtime_ns):
                        continue
                    if entry.pop("gone_since", None):
                        manifest_dirty = True
                    if entry.pop("missing", False):
                        found.add(entry["document_id"])
                        manifest_dirty = True
                    if entry.get("folders") == candidate.folders:
                        continue
                    if entry.get("folders") and not _same_place(entry["folders"], candidate.folders):
                        elsewhere += 1  # A copy. Its original may still exist, so an edit here must not reach the document.
                        continue
                    entry["folders"] = candidate.folders
                    manifest_dirty = True
                notes: list[str] = []
                if elsewhere:
                    notes.append(
                        f"{configured_root} may not be the folder that {elsewhere} of its documents were read from. Another disk "
                        "may be connected. Changes here are added beside them. If it is the right folder, "
                        "for example on a new disk, remove it from Watched Folders and add it again."
                    )

                # Nothing is deleted. The file may be back in a moment, or be on a disk that is not connected.
                # One that the scan passed over, because it grew too large for example, is still there.
                if not_seen:
                    gone = await run_in_threadpool(
                        lambda paths=not_seen, root=root_path: {rel for rel in paths if not _may_be_there(root / rel)}
                    )
                    just_gone = await run_in_threadpool(self._just_gone, root_path, root_manifest, gone)
                    seen_names = {_same_name(rel).casefold() for rel in seen_rel_paths}
                    gone |= {rel for rel in not_seen if _same_name(rel).casefold() in seen_names}  # Another file has the name now.
                    for rel in not_seen:
                        entry = root_manifest[rel]
                        if rel not in gone and entry.pop("missing", False):  # Something is there, but not known what.
                            found.add(entry["document_id"])
                            manifest_dirty = True
                        elif rel in gone and not entry.get("missing"):
                            entry["missing"] = manifest_dirty = True
                        if rel in just_gone:
                            entry["gone_since"] = time.time()
                            manifest_dirty = True
                    no_file = {str(root_manifest[rel].get("document_id") or "") for rel in gone}
                    left = await run_in_threadpool(self._existing_doc_ids_sync, no_file)
                    left -= await run_in_threadpool(self._with_a_file, left)
                    for rel in gone:
                        if root_manifest[rel].get("document_id") not in left:  # Deleted in the Library, or another file has it.
                            root_manifest.pop(rel)
                            self._failures.pop((scan_result.root_key, rel), None)
                            manifest_dirty = True
                    missing |= left
                    summary["missing"] += len(left)
                    if left:
                        notes.append(
                            f"{len(left)} {'file' if len(left) == 1 else 'files'} in {configured_root} can't be found. "
                            'The documents stay in the Library, marked "File not found". Delete them there if you no longer need them.'
                        )
                if notes:
                    root_state.last_warning = " ".join(notes)
                    warnings.append(root_state.last_warning)
                    logger.warning(root_state.last_warning)

                # Offload document existence check to worker thread (never block event loop on SQLite).
                candidate_doc_ids: set[str] = set()
                for rel_posix, candidate in scan_result.files.items():
                    existing_entry = root_manifest.get(rel_posix)
                    if (
                        existing_entry is not None
                        and existing_entry.get("mtime_ns") == candidate.mtime_ns
                        and existing_entry.get("size") == candidate.size
                    ):
                        doc_id = existing_entry.get("document_id")
                        if isinstance(doc_id, str) and doc_id:
                            candidate_doc_ids.add(doc_id)

                existing_doc_ids: set[str] = (
                    await run_in_threadpool(self._existing_doc_ids_sync, candidate_doc_ids)
                    if candidate_doc_ids
                    else set()
                )

                now_mono = time.monotonic()
                for rel_posix, candidate in scan_result.files.items():
                    file_key = (scan_result.root_key, rel_posix)
                    existing_entry = root_manifest.get(rel_posix)

                    # Fast unchanged check: same mtime_ns + size and document still exists.
                    if existing_entry is not None:
                        doc_id = existing_entry.get("document_id")
                        if (
                            existing_entry.get("mtime_ns") == candidate.mtime_ns
                            and existing_entry.get("size") == candidate.size
                            and isinstance(doc_id, str)
                            and doc_id in existing_doc_ids
                        ):
                            self._pending.pop(file_key, None)
                            summary["skipped_unchanged"] += 1
                            continue

                    # Check per-file dead-letter / backoff state.
                    failure = self._failures.get(file_key)
                    if failure is not None:
                        changed_since_failure = (
                            failure.last_mtime_ns != candidate.mtime_ns
                            or failure.last_size != candidate.size
                        )
                        if changed_since_failure or retry_failed:
                            self._failures.pop(file_key, None)
                        elif failure.dead_lettered or now_mono < failure.next_retry_mono:
                            summary["skipped_backoff"] += 1
                            continue

                    # Stability debounce: require unchanged (mtime_ns, size) across >= 2 scans
                    # and >= stability_seconds elapsed (unless force=True).
                    if not force:
                        obs = self._pending.get(file_key)
                        if obs is None or obs.mtime_ns != candidate.mtime_ns or obs.size != candidate.size:
                            self._pending[file_key] = _PendingObservation(
                                mtime_ns=candidate.mtime_ns,
                                size=candidate.size,
                                first_seen_mono=now_mono,
                                seen_scans=1,
                            )
                            summary["skipped_unstable"] += 1
                            continue
                        obs.seen_scans += 1
                        if obs.seen_scans < 2 or (now_mono - obs.first_seen_mono) < self._config.stability_seconds:
                            summary["skipped_unstable"] += 1
                            continue

                    self._pending.pop(file_key, None)
                    work_items.append((candidate, existing_entry))

            async def _process_one(
                candidate: _DiscoveredFile,
                existing_entry: dict[str, Any] | None,
            ) -> tuple[_DiscoveredFile, dict[str, Any] | None, Exception | None]:
                async with self._semaphore:
                    try:
                        outcome = await run_in_threadpool(
                            self._ingest_candidate_sync, candidate, existing_entry
                        )
                        return candidate, outcome, None
                    except Exception as exc:
                        return candidate, None, exc

            if work_items:
                self._left_over = await run_in_threadpool(self._find_left_over)
                outcomes = await asyncio.gather(
                    *(_process_one(candidate, existing) for candidate, existing in work_items)
                )
                for candidate, outcome, exc in outcomes:
                    file_key = (candidate.root_key, candidate.rel_posix)
                    root_manifest = self._manifest_roots.setdefault(candidate.root_key, {})

                    if exc is not None:
                        summary["failed"] += 1
                        prev = self._failures.get(file_key)
                        count = (prev.count + 1) if prev is not None else 1
                        delay = min(
                            MAX_BACKOFF_SECONDS,
                            self._config.base_backoff_seconds * (2 ** max(0, count - 1)),
                        )
                        dead_lettered = count >= self._config.max_failures
                        self._failures[file_key] = _FailureRecord(
                            count=count,
                            last_error=str(exc),
                            last_mtime_ns=candidate.mtime_ns,
                            last_size=candidate.size,
                            next_retry_mono=time.monotonic() + delay,
                            dead_lettered=dead_lettered,
                            last_failed_at=datetime.now(UTC).isoformat(),
                        )
                        warning = (
                            f"Failed to ingest watched file {candidate.rel_posix} "
                            f"(attempt {count}/{self._config.max_failures}"
                            f"{', dead-lettered' if dead_lettered else ''}): {exc}"
                        )
                        warnings.append(warning)
                        logger.warning(warning)
                        continue

                    assert outcome is not None
                    self._failures.pop(file_key, None)
                    status = outcome["status"]
                    if status == "skipped_oversized":
                        summary["skipped_oversized"] += 1
                        continue
                    if status == "emptied":
                        summary["skipped_unstable"] += 1
                        emptied.setdefault(candidate.root_key, []).append(outcome["title"])
                        continue
                    if status in ("skipped_unsafe", "skipped_unstable"):
                        summary[status] += 1
                        continue

                    known_entry = root_manifest.get(candidate.rel_posix) or {}
                    folders = candidate.folders
                    if (
                        known_entry.get("document_id") == outcome["document_id"] and known_entry.get("folders")
                        and not _same_place(known_entry["folders"], folders)
                    ):
                        folders = known_entry["folders"]  # The same bytes elsewhere: a copy, as above.
                    if outcome.get("beside"):
                        added_beside.setdefault(candidate.root_key, []).append((outcome["title"], outcome["beside"]))
                    found.add(outcome["document_id"])
                    if known_entry.get("document_id"):
                        missing.add(known_entry["document_id"])  # unless it is the same one, or another file has it

                    root_manifest[candidate.rel_posix] = {
                        "file_bytes_sha256": outcome["file_bytes_sha256"],
                        "document_id": outcome["document_id"],
                        "title": outcome["title"],
                        "size": candidate.size,
                        "mtime_ns": candidate.mtime_ns,
                        "folders": folders,
                        "copy": outcome.get("copy", False),
                        "ingested_at": datetime.now(UTC).isoformat(),
                    }
                    manifest_dirty = True

                    if status == "unchanged_hash":
                        summary["skipped_unchanged"] += 1
                    elif status == "updated":
                        summary["updated"] += 1
                    else:
                        summary["ingested"] += 1

            for root_state in self._root_states.values():
                notes = []
                if new := added_beside.get(root_state.resolved_path or ""):
                    title, earlier = new[0]
                    more = f" and {len(new) - 1} more" if len(new) > 1 else ""
                    notes.append(
                        f'"{title}"{more} added as new, because it may not be the file that "{earlier}" was read from. Both are kept. '
                        "Delete the earlier one in the Library if you no longer need it."
                    )
                if empty := emptied.get(root_state.resolved_path or ""):
                    more = f" and {len(empty) - 1} more" if len(empty) > 1 else ""
                    notes.append(
                        f'The file of "{empty[0]}"{more} is empty now, which can happen when a sync program has not loaded it. '
                        "The Library keeps the earlier text. Delete it there if you no longer need it."
                    )
                if notes:
                    logger.warning(" ".join(notes))
                    warnings.extend(notes)
                    root_state.last_warning = " ".join(filter(None, [root_state.last_warning, *notes]))
            try:
                marked = await run_in_threadpool(self._mark_missing_sync, found, missing - found)
            except Exception as exc:
                marked = 0
                self._not_marked = missing - found
                for entries in self._manifest_roots.values():
                    for entry in entries.values():
                        if entry.get("document_id") in found:
                            entry["missing"] = True  # so that the next scan tries again
                warnings.append(f'Could not update the "File not found" marks: {exc}')
                logger.warning(warnings[-1])

            if manifest_dirty:
                await run_in_threadpool(self._save_manifest)

            summary["warnings"] = warnings
            summary["duration_ms"] = round((time.monotonic() - started_mono) * 1000.0, 2)
            self._warnings = warnings
            self._last_scan_at = now_iso
            self._last_scan_summary = summary

            current_root_statuses = {
                str(root): self._root_states[str(root)].status
                for root in self._config.watch_dirs
                if str(root) in self._root_states
            }
            work_occurred = marked > 0 or any(
                summary[key] > 0 for key in ("ingested", "updated", "failed")
            )
            if work_occurred or current_root_statuses != prev_root_statuses:
                publish_monitoring_event(
                    "watcher_scan",
                    {
                        "ingested": summary["ingested"],
                        "updated": summary["updated"],
                        "missing": summary["missing"],
                        "failed": summary["failed"],
                        "unavailable_roots": summary["unavailable_roots"],
                    },
                )

            return summary

    def _active_root_keys(self) -> set[str]:
        keys: set[str] = set()
        for root in self._config.watch_dirs:
            root_str = str(root)
            state = self._root_states.get(root_str)
            if state is not None and state.resolved_path:
                keys.add(state.resolved_path)
            else:
                keys.update((root_str, str(_safe_resolve(root))))
        return keys

    def get_status(self) -> dict[str, Any]:
        """Return live watcher status for health and operator inspection."""
        active_root_keys = self._active_root_keys()
        tracked_files = sum(
            len(self._manifest_roots.get(root_key, {}))
            for root_key in active_root_keys
        )
        pending_stable_files = sum(
            1 for (root_key, _) in self._pending if root_key in active_root_keys
        )
        dead_letters = [
            {
                "root": root_key,
                "relative_path": rel_posix,
                "attempts": rec.count,
                "last_error": rec.last_error,
                "last_failed_at": rec.last_failed_at,
            }
            for (root_key, rel_posix), rec in self._failures.items()
            if rec.dead_lettered and root_key in active_root_keys
        ]

        roots_out: list[dict[str, Any]] = []
        any_unavailable = False
        for root in self._config.watch_dirs:
            state = self._root_states.get(str(root), _RootState(configured_path=str(root)))
            if state.status == "unavailable":
                any_unavailable = True
            tracked_for_root = (
                len(self._manifest_roots.get(state.resolved_path, {}))
                if state.resolved_path
                else 0
            )
            roots_out.append({
                "path": state.configured_path,
                "resolved_path": state.resolved_path,
                "status": state.status,
                "tracked_files": tracked_for_root,
                "last_warning": state.last_warning,
                "last_scan_at": state.last_scan_at,
            })

        healthy = (not self._config.enabled) or (not any_unavailable and len(dead_letters) == 0)
        return {
            "enabled": self._config.enabled,
            "running": self.running,
            "healthy": healthy,
            "watch_dirs": [str(p) for p in self._config.watch_dirs],
            "interval_seconds": self._config.interval_seconds,
            "stability_seconds": self._config.stability_seconds,
            "recursive": self._config.recursive,
            "max_file_bytes": self._config.max_file_bytes,
            "tracked_files": tracked_files,
            "pending_stable_files": pending_stable_files,
            "dead_letter_count": len(dead_letters),
            "dead_letter_files": dead_letters[:20],
            "last_scan_at": self._last_scan_at,
            "last_scan_summary": self._last_scan_summary,
            "warnings": list(self._warnings),
            "roots": roots_out,
        }


_folder_watcher_lock = threading.Lock()
_folder_watcher: FolderWatcher | None = None


def get_folder_watcher() -> FolderWatcher | None:
    """Return the active process-level FolderWatcher, if initialized."""
    with _folder_watcher_lock:
        return _folder_watcher


def set_folder_watcher(watcher: FolderWatcher | None) -> None:
    """Set or clear the active process-level FolderWatcher."""
    global _folder_watcher
    with _folder_watcher_lock:
        _folder_watcher = watcher


def get_or_create_folder_watcher(container: ServiceContainer) -> FolderWatcher:
    """Return the active FolderWatcher bound to ``container``, creating it if needed."""
    global _folder_watcher
    with _folder_watcher_lock:
        if (
            _folder_watcher is not None
            and _folder_watcher._container is container
            and not is_stale(_folder_watcher)
        ):
            return _folder_watcher

        config_path = container.data_dir / "watcher_config.json"
        manifest_path = container.data_dir / "watcher_manifest.json"
        watcher = FolderWatcher(
            container,
            FolderWatcherConfig.load(config_path, data_dir=container.data_dir),
            manifest_path=manifest_path,
            config_path=config_path,
        )
        bind_to_data_dir(watcher, container.data_dir)
        _folder_watcher = watcher
        return watcher


__all__ = [
    "ALLOWED_EXTENSIONS",
    "FolderWatcher",
    "FolderWatcherConfig",
    "MAX_INTERVAL_SECONDS",
    "MAX_MAX_FILE_BYTES",
    "MAX_STABILITY_SECONDS",
    "MAX_WATCH_DIRS",
    "MIN_INTERVAL_SECONDS",
    "MIN_MAX_FILE_BYTES",
    "MIN_STABILITY_SECONDS",
    "WatchDirConflictError",
    "WatchDirError",
    "WatchDirNotFoundError",
    "get_folder_watcher",
    "get_or_create_folder_watcher",
    "set_folder_watcher",
    "validate_watch_dir",
]
