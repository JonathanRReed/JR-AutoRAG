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
- ``AUTORAG_WATCH_DELETE_MISSING``: Delete indexed documents when their source
  file disappears from a healthy watched root (default: false).
- ``AUTORAG_WATCH_ALLOWED_BASE_DIRS``: Optional comma/pathsep-separated base
  directories confining runtime-added watch directories.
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
from typing import TYPE_CHECKING, Any

from starlette.concurrency import run_in_threadpool

from .audit import AuditAction, AuditEntry, get_audit_log
from .auth import get_auth
from .cache import get_cache_manager
from .decision_logger import get_decision_logger
from .disks import can_miss_files, disk_of
from .document_acl import get_acl_enforcer, get_acl_store, resolve_acl_defaults
from .ingest import _INDEX_LOCK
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


def _folder_id(folder: Path, disks: dict[int, str | None]) -> list[Any]:
    """Which folder this is, and on which disk. An empty folder left where a disk was connected has another id."""
    found = folder.stat()
    if found.st_dev not in disks:
        disks[found.st_dev] = disk_of(folder, get_data_dir())
    return [disks[found.st_dev], found.st_ino, int(getattr(found, "st_birthtime", 0))]


def _mounted_on_its_own(file: Path, device: int, disks: dict[int, str | None]) -> list[list[Any]]:
    """The disk of a file that is not on the disk of its folder. A container can get a single file from its host."""
    return [] if device == file.parent.stat().st_dev else [_folder_id(file, disks)]


def _same_place(before: Any, now: list[list[Any]]) -> bool:
    """Whether a path leads to where it led before: the same path on the same disks.

    A folder may be deleted and made again, as an export does. Only behind a share, where another disk
    may have taken the place of the first one, must the watched folder itself be the same.
    """
    return (
        isinstance(before, list) and len(before) == len(now)
        and (before[0] == now[0] or not can_miss_files(now[0][0]))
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


def _same_folders(root: Path, rel: str, read_from: Any) -> bool:
    """Whether the folders are certainly the ones the file was read from, or were deleted along with it."""
    folders = _folders_above(rel)
    if not isinstance(read_from, list) or len(read_from) != len(folders):
        return False
    if any(can_miss_files(disk) for disk, *_ in read_from):
        return False
    now: dict[int, str | None] = {}
    for depth, folder in enumerate(folders):
        try:
            # The number first: it is quick, and an empty folder without its disk mostly has another one.
            if (root / folder).stat().st_ino != read_from[depth][1] or _folder_id(root / folder, now) != read_from[depth]:
                return False
        except (FileNotFoundError, NotADirectoryError):
            # The folder went with its files. If a disk was connected in it, that disk may come back.
            disks = {disk for disk, *_ in read_from[max(depth - 1, 0):]}
            return depth > 0 and len(disks) == 1
    return True


def _file_state(root: Path, rel: str, read_from: Any) -> str:
    """"there", "gone", or "unknown" when the folders are not the ones the file was read from.

    A disk that is unplugged takes all its files along, and none of them was deleted.
    """
    try:
        if _is_there(root / rel):
            return "there"
        if not _same_folders(root, rel, read_from):
            return "unknown"
        # The disk may have come back between the two looks.
        return "there" if _is_there(root / rel) else "gone"
    except OSError:
        return "unknown"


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
    delete_missing: bool = False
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
            "delete_missing": self.delete_missing,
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
            delete_missing=_parse_bool_env("AUTORAG_WATCH_DELETE_MISSING", False),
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

        delete_missing = base.delete_missing
        if "delete_missing" in raw:
            if isinstance(raw["delete_missing"], bool):
                delete_missing = raw["delete_missing"]
            else:
                logger.warning("Ignoring invalid delete_missing flag in %s", path)

        return replace(
            base,
            watch_dirs=watch_dirs,
            interval_seconds=interval_seconds,
            stability_seconds=stability_seconds,
            recursive=recursive,
            max_file_bytes=max_file_bytes,
            delete_missing=delete_missing,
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
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._last_scan_at: str | None = None
        self._last_scan_summary: dict[str, Any] | None = None
        self._warnings: list[str] = []

        self._load_manifest()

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
                    str(root_key): dict(entries)
                    for root_key, entries in roots.items()
                    if isinstance(entries, dict)
                }
            else:
                self._manifest_roots = {}
        except Exception as exc:
            logger.warning("Failed to load watcher manifest %s; starting fresh: %s", self._manifest_path, exc)
            self._manifest_roots = {}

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
        delete_missing: bool | None = None,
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
        if delete_missing is not None:
            if not isinstance(delete_missing, bool):
                raise WatchDirError("delete_missing must be a boolean.")
            updates["delete_missing"] = delete_missing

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
            disks: dict[int, str | None] = {}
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
                if found is None and title.strip().casefold() not in self._titles_taken:
                    self._titles_taken.add(title.strip().casefold())
                    return title, None, beside
                if found is not None and found.metadata.get("file_bytes_sha256") == file_sha256:
                    return found.title, found.id, None
                beside = beside or plain
                number += 1
                title = f"{plain} ({number})"

    def _existing_doc_ids_sync(self, doc_ids: set[str]) -> set[str]:
        """Check which document IDs still exist in the store (worker thread)."""
        return {
            doc_id
            for doc_id in doc_ids
            if doc_id and self._container.document_store.get(doc_id) is not None
        }

    def _clear_post_delete_state_sync(self, doc_ids: list[str]) -> dict[str, Any]:
        """Rebuild index once and clear every cache, conversation, trace, and artifact."""
        cleared: dict[str, Any] = {
            "traces_cleared": 0,
            "trace_bundle_cleared": False,
            "training_log_files_cleared": 0,
        }

        with contextlib.suppress(Exception):
            self._container.orchestrator.forget_derived_artifacts()

        for doc_id in doc_ids:
            with contextlib.suppress(Exception):
                get_acl_store().delete(doc_id)

        with _INDEX_LOCK:
            try:
                self._container.orchestrator.forget_derived_artifacts()
            finally:
                generation = self._container.orchestrator.derived_generation
                self._container.retrieval_engine.build()
                self._container.orchestrator.take_derived_artifacts_after_rebuild(generation)

        with contextlib.suppress(Exception):
            get_cache_manager().queries.invalidate_all()
        with contextlib.suppress(Exception):
            get_disk_query_cache().clear()

        memory = getattr(self._container, "memory", None)
        if memory is not None and hasattr(memory, "clear_all"):
            with contextlib.suppress(Exception):
                memory.clear_all()

        with contextlib.suppress(Exception):
            cleared["traces_cleared"] = self._container.telemetry.clear()
        with contextlib.suppress(Exception):
            cleared["trace_bundle_cleared"] = self._container.orchestrator.forget_trace_bundle()
        with contextlib.suppress(Exception):
            cleared["training_log_files_cleared"] = get_decision_logger().clear()

        for doc_id in doc_ids:
            with contextlib.suppress(Exception):
                self._container.ingest.remove_document_artifacts(doc_id)

        return cleared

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
                disks: dict[int, str | None] = {}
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
                    "title": existing_entry.get("title") or self._compute_title(candidate),
                }

        if (
            existing_entry is not None and known is not None
            and _same_place(existing_entry.get("folders"), candidate.folders)
            # An edit is newer. An older file may be from a backup disk with the same ID.
            and candidate.mtime_ns >= existing_entry.get("mtime_ns", 0)
            and not self._is_of_another_file(known.id, verified_path)
        ):
            return self._store_candidate(candidate, verified_path, raw_bytes, file_sha256, known.title, replaces=True)

        title, same_bytes, beside = self._find_title(candidate, file_sha256)
        if same_bytes is not None:
            return {
                "status": "unchanged_hash", "file_bytes_sha256": file_sha256, "document_id": same_bytes, "title": title,
            }
        try:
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
                "watch_file": f"{candidate.root_name}/{candidate.rel_posix}, "
                f"saved {datetime.fromtimestamp(candidate.mtime_ns / 1e9):%Y-%m-%d %H:%M}",
                "file_bytes_sha256": file_sha256,
            },
            sync=True,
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

    def _delete_missing_batch_sync(
        self,
        items: list[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        """Delete a batch of missing watched documents, clearing all derived state and rebuilding once."""
        deleted_records: list[tuple[str, str, str]] = []
        for doc_id, rel_posix in items:
            existing = self._container.document_store.get(doc_id)
            if existing is None:
                continue
            self._container.document_store.delete(doc_id)
            deleted_records.append((doc_id, existing.title, rel_posix))

        if not deleted_records:
            return []

        deleted_ids = [doc_id for doc_id, _, _ in deleted_records]
        cleared = self._clear_post_delete_state_sync(deleted_ids)

        audit_log = get_audit_log()
        now = datetime.now(UTC)
        for doc_id, title, rel_posix in deleted_records:
            audit_log.log(AuditEntry(
                timestamp=now,
                action=AuditAction.DELETE,
                details={
                    "source": "folder_watcher",
                    "document_id": doc_id,
                    "title": title,
                    "relative_path": rel_posix,
                    **cleared,
                },
            ))
        return [(doc_id, rel_posix) for doc_id, _, rel_posix in deleted_records]

    def _delete_missing_sync(self, doc_id: str, rel_posix: str) -> bool:
        """Delete a single document whose watched file disappeared from a healthy root."""
        return bool(self._delete_missing_batch_sync([(doc_id, rel_posix)]))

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
                "deleted": 0,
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
                    if entry.get("folders") == candidate.folders:
                        continue
                    if entry.get("folders") and not _same_place(entry["folders"], candidate.folders):
                        elsewhere += 1  # A copy. Its original may still exist, so it has no say over the document.
                        continue
                    entry["folders"] = candidate.folders
                    manifest_dirty = True
                notes: list[str] = []
                if elsewhere:
                    notes.append(
                        f"{configured_root} may not be the folder that {elsewhere} of its documents were read from. Another disk "
                        "may be connected. Changes here are added beside them, and nothing is deleted. If it is the right folder, "
                        "for example on a new disk, remove it from Watched Folders and add it again."
                    )

                # Optionally delete documents whose files disappeared from a healthy root (batched).
                # A file the scan passed over, such as one that grew too large, is still there and stays.
                missing_paths: list[str] = []
                if self._config.delete_missing and not_seen:
                    states = await run_in_threadpool(
                        lambda entries=root_manifest: {
                            rel: _file_state(root_path, rel, entries[rel].get("folders")) for rel in not_seen
                        }
                    )
                    unknown = [rel for rel in not_seen if states[rel] == "unknown"]
                    still_stored = await run_in_threadpool(
                        self._existing_doc_ids_sync, {str(root_manifest[rel].get("document_id") or "") for rel in unknown}
                    ) if unknown else set()
                    kept = [rel for rel in unknown if root_manifest[rel].get("document_id") in still_stored]
                    missing_paths = [rel for rel in not_seen if states[rel] == "gone" or (rel in unknown and rel not in kept)]
                    if kept:
                        notes.append(
                            f"{len(kept)} {'file' if len(kept) == 1 else 'files'} in {configured_root} can't be found, "
                            "but the folder may not be the one they were read from, or it can't be opened. Their documents are kept. "
                            "A disk may not be connected, or it is a network drive, which can hide files for a moment. "
                            "Delete them in the Library if you no longer need them."
                        )
                if notes:
                    root_state.last_warning = " ".join(notes)
                    warnings.append(root_state.last_warning)
                    logger.warning(root_state.last_warning)
                if missing_paths:
                    leaving = {(scan_result.root_key, rel) for rel in missing_paths}
                    still_used = {
                        self._manifest_roots[key][rel].get("document_id")
                        for key, rel in await run_in_threadpool(
                            self._paths_of, {root_manifest[rel].get("document_id") for rel in missing_paths}
                        )
                        if (key, rel) not in leaving
                    }
                    delete_batch: list[tuple[str, str]] = []
                    no_doc_id_paths: list[str] = []
                    for rel_posix in missing_paths:
                        entry = root_manifest.get(rel_posix)
                        doc_id = entry.get("document_id") if isinstance(entry, dict) else None
                        if doc_id and doc_id not in still_used:
                            delete_batch.append((str(doc_id), rel_posix))
                        else:
                            no_doc_id_paths.append(rel_posix)

                    for rel_posix in no_doc_id_paths:
                        root_manifest.pop(rel_posix, None)
                        self._failures.pop((scan_result.root_key, rel_posix), None)
                        manifest_dirty = True

                    if delete_batch:
                        try:
                            removed = await run_in_threadpool(self._delete_missing_batch_sync, delete_batch)
                            summary["deleted"] += len(removed)
                            for _, rel_posix in delete_batch:
                                root_manifest.pop(rel_posix, None)
                                self._failures.pop((scan_result.root_key, rel_posix), None)
                            manifest_dirty = True
                        except Exception as exc:
                            warning = f"Failed to delete missing watched documents: {exc}"
                            warnings.append(warning)
                            logger.warning(warning)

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
                        warning = (
                            f'{candidate.rel_posix} is empty now, which can happen when a sync program has not loaded it. '
                            f'"{outcome["title"]}" keeps the earlier text. Delete it in the Library if you no longer need it.'
                        )
                        warnings.append(warning)
                        logger.warning(warning)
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
                        warning = (
                            f'{candidate.rel_posix} was added as "{outcome["title"]}", because it may not be the file that '
                            f'"{outcome["beside"]}" was read from. Both are kept. Delete the one you do not need in the Library.'
                        )
                        warnings.append(warning)
                        logger.warning(warning)

                    root_manifest[candidate.rel_posix] = {
                        "file_bytes_sha256": outcome["file_bytes_sha256"],
                        "document_id": outcome["document_id"],
                        "title": outcome["title"],
                        "size": candidate.size,
                        "mtime_ns": candidate.mtime_ns,
                        "folders": folders,
                        "ingested_at": datetime.now(UTC).isoformat(),
                    }
                    manifest_dirty = True

                    if status == "unchanged_hash":
                        summary["skipped_unchanged"] += 1
                    elif status == "updated":
                        summary["updated"] += 1
                    else:
                        summary["ingested"] += 1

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
            work_occurred = any(
                summary[key] > 0 for key in ("ingested", "updated", "deleted", "failed")
            )
            if work_occurred or current_root_statuses != prev_root_statuses:
                publish_monitoring_event(
                    "watcher_scan",
                    {
                        "ingested": summary["ingested"],
                        "updated": summary["updated"],
                        "deleted": summary["deleted"],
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
            "delete_missing": self._config.delete_missing,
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
