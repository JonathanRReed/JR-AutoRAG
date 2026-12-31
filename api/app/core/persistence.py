"""Index persistence for FAISS/BM25 indexes and disk-backed caching.

This module provides:
- DiskEmbeddingCache: SQLite-backed embedding cache with model+text hash keys
- IndexPersistence: Save/load FAISS and BM25 indexes to disk
- Cache invalidation with corpus version + config hash
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .own_files import HALF_SAVED, OwnList, is_away, is_gone, is_linked, plain_file, say_what_stays
from .paths import bind_to_data_dir, data_path, is_stale
from .telemetry import is_provider_error_answer
from .persistence_validation import (
    INVALID_DATA_ERRORS,
    decode_json,
    encode_json,
    finite_number,
    nonnegative_int,
    require,
    validate_chunk_records,
    validate_dense_array,
    validate_graph,
    validate_json,
    validate_metadata,
    validate_query_result,
    validate_trees,
    validate_vector,
)

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, text: str, begin: Callable[[str], None] | None = None) -> None:
    """Atomically write UTF-8 text via a temp file in the same directory. ``begin`` gets its name while it's empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            if begin is not None:
                begin(os.path.basename(tmp_path))
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


class SavedFileUnreachableError(OSError):
    """A saved file is there, or may be, but can't be read now. Nothing may be saved over it."""

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"{path.name} can't be read right now, so nothing was changed or saved. The file is still as it was. "
            "Check that its disk is connected and that the app may read it, then try again."
        )


def read_saved_json(path: Path, check: Callable[[Any], dict[str, Any]]) -> dict[str, Any] | None:
    """What ``check`` makes of a saved JSON file, or None if there is no file.

    A file that is damaged, or that ``check`` refuses, is moved aside, so the
    next save does not write over what someone may still want to rescue.
    """
    try:
        saved = path.read_bytes()
    except FileNotFoundError as exc:
        if path.is_symlink():  # The file is on a disk that is not connected.
            raise SavedFileUnreachableError(path) from exc
        return None
    except OSError as exc:
        raise SavedFileUnreachableError(path) from exc
    try:
        return check(json.loads(saved.decode("utf-8")))
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        aside = path.with_name(f"{path.stem}.corrupt.{time.time_ns()}{path.suffix}")
        try:
            changed = path.read_bytes() != saved
            if not changed:
                os.replace(path, aside)
        except FileNotFoundError:
            changed = True
        if changed:  # Someone else has just moved it aside, and may have saved a new one.
            return read_saved_json(path, check)
        logger.warning("%s could not be read (%s). It was moved to %s, and a new one is started.", path, exc, aside)
        return None


def _atomic_save_npy(path: Path, array: np.ndarray, begin: Callable[[str], None] | None = None, whole: Callable[[Path], None] | None = None) -> None:
    """Atomically save a NumPy .npy array via a temp file in the same directory.

    ``begin`` gets the name of that file while it's empty, and ``whole`` the file before it takes its place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            if begin is not None:
                begin(os.path.basename(tmp_path))
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        if whole is not None:
            whole(Path(tmp_path))
        os.replace(tmp_path, path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


class DiskCacheBase:
    """Base class for disk-backed SQLite caches."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    def _get_conn(self) -> sqlite3.Connection:
        """Get or create database connection."""
        with self._lock:
            if self._conn is None:
                conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA busy_timeout=5000")
                self._conn = conn
            return self._conn

    def leave_nothing_behind(self) -> None:
        """Write the file again without the rows that were deleted, so that none of them can be read in it."""
        with self._lock:
            conn = self._get_conn()
            conn.commit()
            conn.execute("VACUUM")
            if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise sqlite3.OperationalError("the file is in use")

    def close(self) -> None:
        """Close database connection cleanly."""
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._conn.close()
                self._conn = None


@dataclass
class CacheConfig:
    """Configuration for disk cache."""

    db_path: Path
    model_name: str = "default"
    max_entries: int = 100000
    ttl_days: int = 30

    @property
    def corpus_version_key(self) -> str:
        """Key for corpus version tracking."""
        return f"__corpus_version__{self.model_name}"


class DiskEmbeddingCache(DiskCacheBase):
    """SQLite-backed embedding cache with model+text hash keys.

    Persists embeddings across restarts with automatic expiration.
    Keys are (model_name, text_hash) to prevent model mismatch issues.
    """

    def __init__(self, config: CacheConfig | None = None) -> None:
        if config is None:
            config = CacheConfig(db_path=data_path("embedding_cache.db"))

        self._config = config
        super().__init__(config.db_path)
        self._approx_count = 0
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    text_hash TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_model_hash
                ON embeddings(model, text_hash)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_created_at
                ON embeddings(created_at)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            # int8 rows of the light models: a 16-byte key and one byte per dimension.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS vectors (
                    key BLOB PRIMARY KEY,
                    row BLOB NOT NULL,
                    day INTEGER NOT NULL
                ) WITHOUT ROWID
            """)
            conn.execute("DELETE FROM vectors WHERE day < ?", (self._today() - self._config.ttl_days,))
            conn.commit()
            self._approx_count = int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])

    @staticmethod
    def _today() -> int:
        return int(time.time() // 86400)

    @staticmethod
    def _row_key(text: str, model: str) -> bytes:
        return hashlib.sha256(f"{model}\0{text}".encode()).digest()[:16]

    def get_rows(self, texts: list[str], model: str, dimensions: int) -> dict[str, np.ndarray]:
        """Stored int8 rows for these texts. A row of another length is a miss."""
        by_key = {self._row_key(text, model): text for text in texts}
        keys, found = list(by_key), {}
        with self._lock:
            conn = self._get_conn()
            for start in range(0, len(keys), 500):
                part = keys[start:start + 500]
                marks = ",".join("?" for _ in part)
                for key, row in conn.execute(f"SELECT key, row FROM vectors WHERE key IN ({marks})", part):
                    if isinstance(row, bytes) and len(row) == dimensions:
                        found[by_key[key]] = np.frombuffer(row, dtype=np.int8)
        return found

    def set_rows(self, texts: list[str], rows: np.ndarray, model: str) -> None:
        """Store int8 rows. At the entry limit the oldest days go first."""
        require(rows.dtype == np.int8 and rows.ndim == 2 and len(rows) == len(texts), "Invalid int8 rows")
        day = self._today()
        with self._lock:
            conn = self._get_conn()
            conn.executemany(
                "INSERT OR REPLACE INTO vectors (key, row, day) VALUES (?, ?, ?)",
                [(self._row_key(text, model), row.tobytes(), day) for text, row in zip(texts, rows, strict=True)])
            extra = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] - self._config.max_entries
            if extra > 0:
                conn.execute("DELETE FROM vectors WHERE key IN (SELECT key FROM vectors ORDER BY day LIMIT ?)", (extra,))
            conn.commit()

    def keep_only(self, texts: Iterable[str], model: str) -> None:
        """Delete every vector that is not of one of these texts."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("CREATE TEMP TABLE kept (name PRIMARY KEY) WITHOUT ROWID")
            try:
                conn.executemany("INSERT OR IGNORE INTO kept VALUES (?)", (
                    (name,) for text in texts for name in (self._row_key(text, model), self._make_key(text, model)[0])))
                conn.execute("DELETE FROM vectors WHERE key NOT IN (SELECT name FROM kept)")
                conn.execute("DELETE FROM embeddings WHERE key NOT IN (SELECT name FROM kept)")
                conn.commit()
            finally:
                conn.rollback()
                conn.execute("DROP TABLE kept")
            self._approx_count = int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])

    def _make_key(self, text: str, model: str | None = None) -> tuple[str, str]:
        """Create cache key from text and model."""
        model = model or self._config.model_name
        text_hash = hashlib.sha256(text.encode()).hexdigest()[:32]
        key = f"{model}:{text_hash}"
        return key, text_hash

    def get(self, text: str, model: str | None = None) -> list[float] | None:
        """Get cached embedding for text."""
        key, _ = self._make_key(text, model)
        with self._lock:
            conn = self._get_conn()

            cursor = conn.execute(
                "SELECT embedding, created_at FROM embeddings WHERE key = ?", (key,)
            )
            row = cursor.fetchone()

            if row is None:
                return None

            created_at = row[1]
            if not finite_number(created_at):
                return None
            if time.time() - created_at > self._config.ttl_days * 86400:
                conn.execute("DELETE FROM embeddings WHERE key = ?", (key,))
                conn.commit()
                self._approx_count = max(0, self._approx_count - 1)
                return None

            # Legacy and malformed bytes are cache misses, never migration inputs.
            try:
                embedding = validate_vector(decode_json(row[0]))
            except INVALID_DATA_ERRORS:
                return None

            conn.execute(
                "UPDATE embeddings SET hit_count = hit_count + 1 WHERE key = ?", (key,)
            )
            conn.commit()
            return embedding

    def set(
        self,
        text: str,
        embedding: list[float],
        model: str | None = None,
    ) -> None:
        """Cache embedding for text."""
        embedding_bytes = encode_json(validate_vector(embedding)).encode("utf-8")
        model = model or self._config.model_name
        key, text_hash = self._make_key(text, model)
        with self._lock:
            conn = self._get_conn()

            if self._approx_count >= self._config.max_entries:
                count = int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
                if count >= self._config.max_entries:
                    to_remove = max(1, int(self._config.max_entries * 0.1))
                    deleted = conn.execute(
                        """
                        DELETE FROM embeddings WHERE key IN (
                            SELECT key FROM embeddings
                            ORDER BY created_at ASC
                            LIMIT ?
                        )
                    """,
                        (to_remove,),
                    ).rowcount
                    count = max(0, count - max(0, deleted))
                self._approx_count = count

            conn.execute(
                """
                INSERT OR REPLACE INTO embeddings
                (key, model, text_hash, embedding, created_at, hit_count)
                VALUES (?, ?, ?, ?, ?, 0)
            """,
                (key, model, text_hash, embedding_bytes, time.time()),
            )
            conn.commit()
            self._approx_count += 1

    def get_many(
        self,
        texts: list[str],
        model: str | None = None,
        *,
        expected_dim: int | None = None,
        track_hits: bool = False,
    ) -> dict[str, np.ndarray]:
        """Get cached embeddings for multiple texts in SQLite batches of 500."""
        if not texts:
            return {}

        key_to_texts: dict[str, list[str]] = {}
        for text in dict.fromkeys(texts):
            key, _ = self._make_key(text, model)
            key_to_texts.setdefault(key, []).append(text)

        keys = list(key_to_texts.keys())
        hits: dict[str, np.ndarray] = {}
        hit_keys: list[str] = []
        expired_keys: list[str] = []
        batch_size = 500
        now = time.time()
        ttl_seconds = self._config.ttl_days * 86400

        with self._lock:
            conn = self._get_conn()
            for start in range(0, len(keys), batch_size):
                batch_keys = keys[start : start + batch_size]
                placeholders = ",".join("?" for _ in batch_keys)
                cursor = conn.execute(
                    f"SELECT key, embedding, created_at FROM embeddings WHERE key IN ({placeholders})",
                    batch_keys,
                )
                for key, raw_embedding, created_at in cursor.fetchall():
                    if not finite_number(created_at):
                        continue
                    if now - created_at > ttl_seconds:
                        expired_keys.append(key)
                        continue
                    try:
                        vec = validate_vector(decode_json(raw_embedding))
                    except INVALID_DATA_ERRORS:
                        continue
                    if expected_dim is not None and len(vec) != expected_dim:
                        continue
                    arr = np.asarray(vec, dtype=np.float32)
                    if arr.ndim != 1 or arr.size == 0 or not bool(np.isfinite(arr).all()):
                        continue
                    for text in key_to_texts[key]:
                        hits[text] = arr
                    if track_hits:
                        hit_keys.append(key)

            mutated = False
            if expired_keys:
                deleted_total = 0
                for start in range(0, len(expired_keys), batch_size):
                    batch_expired = expired_keys[start : start + batch_size]
                    placeholders = ",".join("?" for _ in batch_expired)
                    deleted_total += max(
                        0,
                        conn.execute(
                            f"DELETE FROM embeddings WHERE key IN ({placeholders})",
                            batch_expired,
                        ).rowcount,
                    )
                self._approx_count = max(0, self._approx_count - deleted_total)
                mutated = True

            if track_hits and hit_keys:
                for start in range(0, len(hit_keys), batch_size):
                    batch_hits = hit_keys[start : start + batch_size]
                    placeholders = ",".join("?" for _ in batch_hits)
                    conn.execute(
                        f"UPDATE embeddings SET hit_count = hit_count + 1 WHERE key IN ({placeholders})",
                        batch_hits,
                    )
                mutated = True

            if mutated:
                conn.commit()

        return hits

    def set_many(
        self,
        texts: list[str],
        embeddings: list[list[float]] | list[np.ndarray] | np.ndarray,
        model: str | None = None,
    ) -> int:
        """Validate and cache multiple embeddings in a single transaction."""
        if len(texts) != len(embeddings):
            raise ValueError(
                f"Mismatched texts ({len(texts)}) and embeddings ({len(embeddings)}) lengths"
            )
        model = model or self._config.model_name
        now = time.time()
        rows_by_key: dict[str, tuple[str, str, str, bytes, float]] = {}

        for text, embedding in zip(texts, embeddings, strict=True):
            raw_vec = embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
            validated = validate_vector(raw_vec)
            embedding_bytes = encode_json(validated).encode("utf-8")
            key, text_hash = self._make_key(text, model)
            rows_by_key[key] = (key, model, text_hash, embedding_bytes, now)

        if not rows_by_key:
            return 0

        rows = list(rows_by_key.values())
        with self._lock:
            conn = self._get_conn()
            if self._approx_count + len(rows) > self._config.max_entries or (
                self._approx_count >= self._config.max_entries
            ):
                count = int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
                if count + len(rows) > self._config.max_entries or count >= self._config.max_entries:
                    overflow = max(0, (count + len(rows)) - self._config.max_entries)
                    to_remove = max(overflow, max(1, int(self._config.max_entries * 0.1)))
                    deleted = conn.execute(
                        """
                        DELETE FROM embeddings WHERE key IN (
                            SELECT key FROM embeddings
                            ORDER BY created_at ASC
                            LIMIT ?
                        )
                    """,
                        (to_remove,),
                    ).rowcount
                    count = max(0, count - max(0, deleted))
                self._approx_count = count

            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings
                (key, model, text_hash, embedding, created_at, hit_count)
                VALUES (?, ?, ?, ?, ?, 0)
            """,
                rows,
            )
            conn.commit()
            self._approx_count += len(rows)
            return len(rows)

    def invalidate_by_model(self, model: str) -> int:
        """Invalidate all entries for a model."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute("DELETE FROM embeddings WHERE model = ?", (model,))
            conn.commit()
            removed = max(0, cursor.rowcount)
            self._approx_count = max(0, self._approx_count - removed)
            return cursor.rowcount

    def set_corpus_version(self, version: str) -> None:
        """Set corpus version for invalidation tracking."""
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata (key, value, updated_at)
                VALUES (?, ?, ?)
            """,
                (self._config.corpus_version_key, version, time.time()),
            )
            conn.commit()

    def get_corpus_version(self) -> str | None:
        """Get current corpus version."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (self._config.corpus_version_key,),
            )
            row = cursor.fetchone()
            return row[0] if row else None

    def clear(self) -> None:
        """Clear all cached embeddings."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM embeddings")
            conn.execute("DELETE FROM vectors")
            conn.commit()
            self._approx_count = 0

    def cleanup_expired(self) -> int:
        """Remove expired entries."""
        cutoff = time.time() - self._config.ttl_days * 86400
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute("DELETE FROM embeddings WHERE created_at < ?", (cutoff,))
            conn.commit()
            removed = max(0, cursor.rowcount)
            self._approx_count = max(0, self._approx_count - removed)
            return cursor.rowcount

    def stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(hit_count) as total_hits,
                    COUNT(DISTINCT model) as models
                FROM embeddings
            """)
            row = cursor.fetchone()
            self._approx_count = int(row[0])

            return {
                "total_entries": row[0],
                "total_hits": row[1] or 0,
                "models": row[2],
                "db_path": str(self._db_path),
                "max_entries": self._config.max_entries,
            }


@dataclass
class CacheEvent:
    """Record of a cache operation for tracing."""

    hit: bool
    key: str
    reason: str | None = None  # Why cache missed: "expired", "version_mismatch", etc.
    corpus_version: str = ""
    retrieval_mode: int = 1
    preset_id: str = ""
    scope_key: str = ""
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "key": self.key[:16] + "..." if len(self.key) > 16 else self.key,
            "reason": self.reason,
            "corpus_version": self.corpus_version,
            "retrieval_mode": self.retrieval_mode,
            "preset_id": self.preset_id,
            "scope_key": self.scope_key[:12] + "..."
            if len(self.scope_key) > 12
            else self.scope_key,
        }


@dataclass
class QueryCacheConfig:
    """Configuration for disk query cache."""

    db_path: Path
    max_entries: int = 10000
    ttl_hours: int = 24  # Queries expire faster than embeddings


class DiskQueryCache(DiskCacheBase):
    """SQLite-backed query result cache with versioned keys.

    Implements P0.3: Cache keys include corpus version, retrieval mode,
    preset ID, model IDs, request scope, and normalized query.

    Cache persists across sessions to disk.
    """

    def __init__(self, config: QueryCacheConfig | None = None) -> None:
        if config is None:
            config = QueryCacheConfig(db_path=data_path("query_cache.db"))

        self._config = config
        super().__init__(config.db_path)
        self._last_event_var: ContextVar[CacheEvent | None] = ContextVar(
            f"disk_query_cache_last_event_{id(self)}", default=None
        )
        self._approx_count = 0
        self._init_db()

    @property
    def _last_event(self) -> CacheEvent | None:
        return self._last_event_var.get()

    @_last_event.setter
    def _last_event(self, event: CacheEvent | None) -> None:
        self._last_event_var.set(event)

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("""
                CREATE TABLE IF NOT EXISTS query_cache (
                    key TEXT PRIMARY KEY,
                    query_normalized TEXT NOT NULL,
                    corpus_version TEXT NOT NULL,
                    retrieval_mode INTEGER NOT NULL,
                    preset_id TEXT NOT NULL,
                    model_ids TEXT NOT NULL,
                    result BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    hit_count INTEGER DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_corpus
                ON query_cache(query_normalized, corpus_version)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_cache_created_at
                ON query_cache(created_at)
            """)
            # query_normalized is never read: lookups go by the hashed key. It
            # used to hold the question text, and rows written before PII
            # redaction ran by default also hold unredacted answers and sources
            # in ``result``. Those rows are the ones with a non-empty
            # query_normalized (this version writes ''), so they are deleted once
            # on open; it is a cache, so they are simply recomputed. secure_delete
            # overwrites the old text on disk instead of leaving it in free pages.
            if conn.execute(
                "SELECT 1 FROM query_cache WHERE query_normalized != '' LIMIT 1"
            ).fetchone():
                conn.execute("PRAGMA secure_delete = ON")
                conn.execute("DELETE FROM query_cache WHERE query_normalized != ''")
                conn.commit()
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            else:
                conn.commit()
            self._approx_count = int(conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0])

    def _normalize_query(self, query: str) -> str:
        """Normalize query for cache key generation."""
        normalized = " ".join(query.lower().strip().split())
        return normalized

    def _make_key(
        self,
        query: str,
        corpus_version: str,
        retrieval_mode: int,
        preset_id: str,
        model_ids: dict[str, str] | None = None,
        scope_key: str | None = None,
    ) -> str:
        """Create versioned cache key."""
        normalized = self._normalize_query(query)
        model_str = json.dumps(model_ids or {}, sort_keys=True)

        scope = scope_key or ""
        combined = f"{normalized}|v{corpus_version}|m{retrieval_mode}|p{preset_id}|s{scope}|{model_str}"
        return hashlib.sha256(combined.encode()).hexdigest()[:32]

    def get(
        self,
        query: str,
        corpus_version: str = "",
        retrieval_mode: int = 1,
        preset_id: str = "balanced",
        model_ids: dict[str, str] | None = None,
        scope_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Get cached query result.

        Returns None on miss. Records cache event for tracing.
        """
        key = self._make_key(
            query, corpus_version, retrieval_mode, preset_id, model_ids, scope_key
        )
        with self._lock:
            conn = self._get_conn()

            cursor = conn.execute(
                """SELECT result, created_at, corpus_version, retrieval_mode, preset_id
                   FROM query_cache WHERE key = ?""",
                (key,),
            )
            row = cursor.fetchone()

            if row is None:
                self._last_event = CacheEvent(
                    hit=False,
                    key=key,
                    reason="not_found",
                    corpus_version=corpus_version,
                    retrieval_mode=retrieval_mode,
                    preset_id=preset_id,
                    scope_key=scope_key or "",
                )
                return None

            result_bytes, created_at, stored_version, stored_mode, stored_preset = row

            # Invalid row timestamps cannot be used as live cache entries.
            if not finite_number(created_at):
                self._last_event = CacheEvent(
                    hit=False,
                    key=key,
                    reason="invalid_data",
                    corpus_version=corpus_version,
                    retrieval_mode=retrieval_mode,
                    preset_id=preset_id,
                    scope_key=scope_key or "",
                )
                return None

            if time.time() - created_at > self._config.ttl_hours * 3600:
                conn.execute("DELETE FROM query_cache WHERE key = ?", (key,))
                conn.commit()
                self._approx_count = max(0, self._approx_count - 1)
                self._last_event = CacheEvent(
                    hit=False,
                    key=key,
                    reason="expired",
                    corpus_version=corpus_version,
                    retrieval_mode=retrieval_mode,
                    preset_id=preset_id,
                    scope_key=scope_key or "",
                )
                return None

            # Verify version match (defense in depth)
            if (
                stored_version != corpus_version
                or stored_mode != retrieval_mode
                or stored_preset != preset_id
            ):
                self._last_event = CacheEvent(
                    hit=False,
                    key=key,
                    reason="version_mismatch",
                    corpus_version=corpus_version,
                    retrieval_mode=retrieval_mode,
                    preset_id=preset_id,
                    scope_key=scope_key or "",
                )
                return None

            try:
                result = decode_json(result_bytes)
                validate_query_result(result)
            except INVALID_DATA_ERRORS:
                self._last_event = CacheEvent(
                    hit=False,
                    key=key,
                    reason="invalid_data",
                    corpus_version=corpus_version,
                    retrieval_mode=retrieval_mode,
                    preset_id=preset_id,
                    scope_key=scope_key or "",
                )
                return None

            # Version 0.3.2 and older saved both kinds.
            answer = result.get("answer")
            blank = isinstance(answer, str) and not answer.strip()
            if blank or is_provider_error_answer(answer):
                conn.execute("DELETE FROM query_cache WHERE key = ?", (key,))
                conn.commit()
                self._approx_count = max(0, self._approx_count - 1)
                self._last_event = CacheEvent(
                    hit=False,
                    key=key,
                    reason="empty_answer" if blank else "provider_error",
                    corpus_version=corpus_version,
                    retrieval_mode=retrieval_mode,
                    preset_id=preset_id,
                    scope_key=scope_key or "",
                )
                return None

            conn.execute(
                "UPDATE query_cache SET hit_count = hit_count + 1 WHERE key = ?", (key,)
            )
            conn.commit()

            self._last_event = CacheEvent(
                hit=True,
                key=key,
                corpus_version=corpus_version,
                retrieval_mode=retrieval_mode,
                preset_id=preset_id,
                scope_key=scope_key or "",
            )
            return result

    def set(
        self,
        query: str,
        result: dict[str, Any],
        corpus_version: str = "",
        retrieval_mode: int = 1,
        preset_id: str = "balanced",
        model_ids: dict[str, str] | None = None,
        scope_key: str | None = None,
    ) -> None:
        """Cache JSON-compatible query results with finite numeric values."""
        validate_query_result(result)
        result_bytes = encode_json(result).encode("utf-8")
        key = self._make_key(
            query, corpus_version, retrieval_mode, preset_id, model_ids, scope_key
        )
        model_str = json.dumps(model_ids or {}, sort_keys=True)
        with self._lock:
            conn = self._get_conn()

            if self._approx_count >= self._config.max_entries:
                count = int(conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0])
                if count >= self._config.max_entries:
                    to_remove = max(1, int(self._config.max_entries * 0.1))
                    deleted = conn.execute(
                        """
                        DELETE FROM query_cache WHERE key IN (
                            SELECT key FROM query_cache
                            ORDER BY created_at ASC
                            LIMIT ?
                        )
                    """,
                        (to_remove,),
                    ).rowcount
                    count = max(0, count - max(0, deleted))
                self._approx_count = count

            conn.execute(
                """
                INSERT OR REPLACE INTO query_cache
                (key, query_normalized, corpus_version, retrieval_mode, preset_id, model_ids, result, created_at, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
                (
                    key,
                    "",  # query_normalized: kept for schema compatibility, never read
                    corpus_version,
                    retrieval_mode,
                    preset_id,
                    model_str,
                    result_bytes,
                    time.time(),
                ),
            )
            conn.commit()
            self._approx_count += 1

    def get_last_event(self) -> CacheEvent | None:
        """Get the last cache event for tracing."""
        return self._last_event

    def invalidate_by_corpus(self, corpus_version: str) -> int:
        """Invalidate all entries for a corpus version."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                "DELETE FROM query_cache WHERE corpus_version = ?", (corpus_version,)
            )
            conn.commit()
            removed = max(0, cursor.rowcount)
            self._approx_count = max(0, self._approx_count - removed)
            return cursor.rowcount

    def clear(self) -> None:
        """Clear all cached queries."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM query_cache")
            conn.commit()
            self._approx_count = 0

    def count_created_before(self, cutoff: float) -> int:
        """How many cached answers were written before ``cutoff`` (epoch seconds)."""
        with self._lock:
            row = self._get_conn().execute("SELECT COUNT(*) FROM query_cache WHERE created_at < ?", (cutoff,)).fetchone()
            return int(row[0])

    def delete_created_before(self, cutoff: float) -> int:
        """Delete cached answers written before ``cutoff`` (epoch seconds), for retention."""
        with self._lock:
            conn = self._get_conn()
            deleted = conn.execute("DELETE FROM query_cache WHERE created_at < ?", (cutoff,)).rowcount
            conn.commit()
            self._approx_count = max(0, self._approx_count - max(0, deleted))
            return deleted

    def stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(hit_count) as total_hits,
                    COUNT(DISTINCT corpus_version) as versions,
                    COUNT(DISTINCT preset_id) as presets
                FROM query_cache
            """)
            row = cursor.fetchone()
            self._approx_count = int(row[0])

            return {
                "total_entries": row[0],
                "total_hits": row[1] or 0,
                "corpus_versions": row[2],
                "presets": row[3],
                "db_path": str(self._db_path),
                "max_entries": self._config.max_entries,
                "ttl_hours": self._config.ttl_hours,
            }


_disk_caches_lock = threading.Lock()
_disk_embedding_cache: DiskEmbeddingCache | None = None
_disk_query_cache: DiskQueryCache | None = None


def get_disk_embedding_cache() -> DiskEmbeddingCache:
    """Get or create global disk embedding cache."""
    global _disk_embedding_cache
    with _disk_caches_lock:
        if is_stale(_disk_embedding_cache):
            if _disk_embedding_cache is not None:
                _disk_embedding_cache.close()
            _disk_embedding_cache = bind_to_data_dir(DiskEmbeddingCache())
        return _disk_embedding_cache


def get_disk_query_cache() -> DiskQueryCache:
    """Get or create global disk query cache."""
    global _disk_query_cache
    with _disk_caches_lock:
        if is_stale(_disk_query_cache):
            if _disk_query_cache is not None:
                _disk_query_cache.close()
            _disk_query_cache = bind_to_data_dir(DiskQueryCache())
        return _disk_query_cache


def close_disk_caches() -> None:
    """Close any initialized global SQLite caches cleanly."""
    global _disk_embedding_cache, _disk_query_cache
    with _disk_caches_lock:
        if _disk_embedding_cache is not None:
            _disk_embedding_cache.close()
            _disk_embedding_cache = None
        if _disk_query_cache is not None:
            _disk_query_cache.close()
            _disk_query_cache = None


@dataclass
class IndexMetadata:
    """Metadata for persisted indexes."""

    corpus_version: str
    config_hash: str
    chunk_count: int
    created_at: float
    model_name: str = ""

    def to_dict(self) -> dict:
        return {
            "corpus_version": self.corpus_version,
            "config_hash": self.config_hash,
            "chunk_count": self.chunk_count,
            "created_at": self.created_at,
            "model_name": self.model_name,
        }

    @classmethod
    def from_dict(cls, data: dict) -> IndexMetadata:
        validate_metadata(data)
        return cls(**data)


def half_written_index_file(index_name: str) -> re.Pattern[str]:
    """The names that ``_atomic_write_text`` and ``_atomic_save_npy`` give to a file of this index until it is whole."""
    return re.compile(rf"\.{re.escape(index_name)}_(?:embeddings\.npy|(?:chunks|metadata|graph|graph_metadata|trees|trees_metadata"
                      rf"|bm25|tokenized|sparse_metadata)\.json){HALF_SAVED}")


class IndexPersistence:
    """Persist and load FAISS/BM25 indexes to disk."""

    def __init__(self, base_path: Path | str | None = None) -> None:
        self._base_path = Path(base_path) if base_path is not None else data_path("indexes")
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._own = OwnList(self._base_path)
        try:
            self.delete_marked()
        except OSError as exc:
            logger.warning("Could not delete the old index files: %s", exc)

    def delete_marked(self) -> None:
        """Delete what could not be deleted before. Raises if some of it still can't be."""
        part = re.compile(r"(.+?)(?:_embeddings\.npy|_chunks\.json|(?:_graph|_trees)?(?:_metadata)?\.json)")
        for name in {found[1] for name in self._own.names("-") if (found := part.fullmatch(name))}:
            self.delete_index(name, marked=True)
        noted = self._own.prints("-")
        for name in noted:
            self._own.holds(self._base_path / name, strict=True, noted=noted)

    def _metadata_path(self, index_name: str) -> Path:
        return self._base_path / f"{index_name}_metadata.json"

    def _embeddings_path(self, index_name: str) -> Path:
        return self._base_path / f"{index_name}_embeddings.npy"

    def _chunks_path(self, index_name: str) -> Path:
        return self._base_path / f"{index_name}_chunks.json"

    def _bm25_path(self, index_name: str) -> Path:
        return self._base_path / f"{index_name}_bm25.json"

    def _tokenized_path(self, index_name: str) -> Path:
        return self._base_path / f"{index_name}_tokenized.json"

    def _parts(self, index_name: str) -> dict[Path, list[Path]]:
        """Each metadata file with the files that it is about."""
        return {
            self._metadata_path(index_name): [self._embeddings_path(index_name), self._chunks_path(index_name)],
            self._metadata_path(f"{index_name}_graph"): [self._base_path / f"{index_name}_graph.json"],
            self._metadata_path(f"{index_name}_trees"): [self._base_path / f"{index_name}_trees.json"],
        }

    def _legacy_sparse_paths(self, index_name: str) -> tuple[Path, ...]:
        return (
            self._bm25_path(index_name),
            self._tokenized_path(index_name),
            self._metadata_path(f"{index_name}_sparse"),
            self._base_path / f"{index_name}_chunks.pkl",
            self._base_path / f"{index_name}_bm25.pkl",
            self._base_path / f"{index_name}_tokenized.pkl",
        )

    def remove_legacy_sparse_files(self, index_name: str) -> None:
        """Remove obsolete sparse and pickle index files for ``index_name``."""
        if is_linked(self._base_path) and not self._own.holds(self._metadata_path(index_name)):
            return
        for path in filter(plain_file, self._legacy_sparse_paths(index_name)):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not delete the old index file %s: %s", path, exc)

    def _save(self, path: Path, content: str | np.ndarray) -> None:
        """In a linked folder, the list says whose each file is, also when the files after it are never written."""
        array = isinstance(content, np.ndarray)
        if not is_linked(self._base_path):
            _atomic_save_npy(path, content) if array else _atomic_write_text(path, content)
            return
        with self._own.saving() as begin:  # Of two saves at once, the last note and the last file must be of the same one.
            if array:
                _atomic_save_npy(path, content, begin, lambda copy: self._own.note(path.name, copy))
            else:
                self._own.note(path.name, content.replace("\n", os.linesep).encode())
                _atomic_write_text(path, content, begin)
            self._own.written(path.name)

    def take_over(self, index_name: str, corpus_version: str) -> None:
        """An index that was loaded fits the documents stored here, so its files are this installation's."""
        if not is_linked(self._base_path):
            return
        for path, files in self._parts(index_name).items():
            try:
                text = path.read_bytes()
                if decode_json(text)["corpus_version"] == corpus_version and not self._own.holds(path):
                    for file in filter(plain_file, files):  # The list can still have what an earlier save wrote there.
                        self._own.note(file.name, file)
                        self._own.written(file.name)
                    self._own.note(path.name, text)
                    self._own.written(path.name)
            except INVALID_DATA_ERRORS:
                continue

    def compute_config_hash(self, config: dict) -> str:
        """Compute hash of config for invalidation."""
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]

    def compute_corpus_version(self, doc_ids: list[str]) -> str:
        """Compute version hash from document IDs."""
        sorted_ids = sorted(doc_ids)
        ids_str = ",".join(sorted_ids)
        return hashlib.sha256(ids_str.encode()).hexdigest()[:16]

    def save_dense_index(
        self,
        index_name: str,
        embeddings: np.ndarray,
        chunks: list[tuple[str, Any]],
        metadata: IndexMetadata,
        sources: dict[str, str] | None = None,
    ) -> Path:
        """Save validated real embeddings and explicit JSON chunk records.

        With ``sources`` (document id to text) only the place of each passage is
        written, not its text. Loading then needs the same sources.
        """
        from .chunking import Chunk

        validate_metadata(metadata.to_dict())
        if sources is not None:
            return self._save_spans(index_name, embeddings, chunks, metadata, sources)
        require(isinstance(embeddings, np.ndarray) and embeddings.ndim == 2, "Invalid embeddings")
        records = []
        for doc_id, chunk in chunks:
            require(isinstance(chunk, Chunk), "Expected a Chunk object")
            records.append({
                "doc_id": doc_id,
                "chunk": {
                    "text": chunk.text,
                    "index": chunk.index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "metadata": chunk.metadata,
                },
            })
        data = {
            "format_version": 1,
            "embedding_dimensions": embeddings.shape[1],
            "chunks": records,
        }
        validate_chunk_records(data)
        require(len(records) == metadata.chunk_count, "Chunk count mismatch")
        validate_dense_array(embeddings, len(records), data["embedding_dimensions"])
        chunks_json = encode_json(data)
        metadata_json = encode_json(metadata.to_dict())

        embeddings_path = self._embeddings_path(index_name)
        self._save(embeddings_path, embeddings)
        self._save(self._chunks_path(index_name), chunks_json)
        self._save(self._metadata_path(index_name), metadata_json)
        self.remove_legacy_sparse_files(index_name)
        return embeddings_path

    def _save_spans(
        self, index_name: str, embeddings: np.ndarray, chunks: list[tuple[str, Any]],
        metadata: IndexMetadata, sources: dict[str, str],
    ) -> Path:
        numbers: dict[str, int] = {}
        spans, extra, digest = [], {}, hashlib.sha256()
        for row, (doc_id, chunk) in enumerate(chunks):
            require(sources[doc_id][chunk.start_char:chunk.end_char] == chunk.text, "Chunk text is not in its source")
            spans.append([numbers.setdefault(doc_id, len(numbers)), chunk.index, chunk.start_char, chunk.end_char])
            if chunk.metadata:
                extra[str(row)] = chunk.metadata
            digest.update(chunk.text.encode() + b"\0")
        require(isinstance(embeddings, np.ndarray) and embeddings.ndim == 2, "Invalid embeddings")
        require(len(spans) == metadata.chunk_count, "Chunk count mismatch")
        validate_dense_array(embeddings, len(spans), embeddings.shape[1])
        data = {
            "format_version": 2, "embedding_dimensions": embeddings.shape[1], "documents": list(numbers),
            "spans": spans, "metadata": extra, "text_sha256": digest.hexdigest(),
        }
        validate_json(data)
        path = self._embeddings_path(index_name)
        self._save(path, embeddings)
        self._save(self._chunks_path(index_name), json.dumps(data, allow_nan=False, separators=(",", ":")))
        self._save(self._metadata_path(index_name), encode_json(metadata.to_dict()))
        # Earlier versions kept the words of every passage here. Nothing updates them now, so they would outlive a document.
        self.remove_legacy_sparse_files(index_name)
        return path

    @staticmethod
    def _records_from_spans(data: dict[str, Any], sources: dict[str, str]) -> dict[str, Any]:
        """Turn stored places back into full chunk records, checking the text they give."""
        require({"documents", "spans", "metadata", "text_sha256"} <= data.keys(), "Missing chunk fields")
        documents, extra, digest, records = data["documents"], data["metadata"], hashlib.sha256(), []
        require(isinstance(documents, list) and isinstance(extra, dict) and isinstance(data["spans"], list), "Invalid spans")
        for row, span in enumerate(data["spans"]):
            require(isinstance(span, list) and len(span) == 4 and all(nonnegative_int(n) for n in span), "Invalid span")
            number, index, start, end = span
            text = sources[documents[number]][start:end] if number < len(documents) else ""
            require(number < len(documents) and start <= end and len(text) == end - start, "Span is outside its source")
            digest.update(text.encode() + b"\0")
            records.append({"doc_id": documents[number], "chunk": {
                "text": text, "index": index, "start_char": start, "end_char": end, "metadata": extra.get(str(row))}})
        require(digest.hexdigest() == data["text_sha256"], "Passages do not match the saved index")
        return {"format_version": 1, "embedding_dimensions": data["embedding_dimensions"], "chunks": records}

    def load_dense_index(
        self,
        index_name: str,
        sources: dict[str, str] | None = None,
    ) -> tuple[np.ndarray | None, list | None, IndexMetadata | None]:
        """Load data-only dense artifacts, or return a miss for a rebuild."""
        from .chunking import Chunk

        try:
            data = decode_json(self._chunks_path(index_name).read_bytes())
            if isinstance(data, dict) and data.get("format_version") == 2 and sources is not None:
                data = self._records_from_spans(data, sources)
            records = validate_chunk_records(data)
            metadata = IndexMetadata.from_dict(
                decode_json(self._metadata_path(index_name).read_bytes())
            )
            require(len(records) == metadata.chunk_count, "Chunk count mismatch")
            # Mapped, not read, so the system can drop pages it does not need. Windows
            # cannot replace a mapped file, and saving replaces it.
            embeddings = np.load(str(self._embeddings_path(index_name)), allow_pickle=False,
                                 mmap_mode=None if os.name == "nt" else "r")
            if not isinstance(embeddings, np.ndarray):
                # np.load can return a live ZIP archive. This format expects .npy only.
                embeddings.close()
                raise ValueError("Expected a numeric NumPy array, not an archive")
            validate_dense_array(embeddings, len(records), data["embedding_dimensions"])
            chunks = [(record["doc_id"], Chunk(**record["chunk"])) for record in records]
            return embeddings, chunks, metadata
        except INVALID_DATA_ERRORS:
            return None, None, None

    def is_valid(
        self,
        index_name: str,
        expected_corpus_version: str | None,
        expected_config_hash: str,
    ) -> bool:
        """Check if saved index is valid for current corpus/config. Without a corpus version, only for the config."""
        metadata_path = self._metadata_path(index_name)
        if not metadata_path.exists():
            return False

        try:
            metadata = IndexMetadata.from_dict(decode_json(metadata_path.read_bytes()))

            return (
                expected_corpus_version in (None, metadata.corpus_version)
                and metadata.config_hash == expected_config_hash
            )
        except Exception:
            return False

    def delete_index(self, index_name: str, marked: bool = False) -> None:
        """Delete all files for an index. In a linked folder only the parts that this installation saved or loaded last."""
        parts = self._parts(index_name)
        parts[self._metadata_path(index_name)] += self._legacy_sparse_paths(index_name)
        if is_away(self._base_path):
            self._own.mark(path.name for metadata, files in parts.items() for path in (metadata, *files))
            return
        linked, first, stays = is_linked(self._base_path), None, []

        def delete(files: list[Path]) -> bool:
            nonlocal first
            failed = None
            for path in files:
                try:
                    if plain_file(path, strict=True):
                        path.unlink(missing_ok=True)
                    elif not is_gone(path):
                        stays.append(path)
                except OSError as exc:
                    failed = failed or exc
            first = first or failed
            return failed is None

        def ours(path: Path) -> bool:
            try:
                return not linked or self._own.holds(path, "-" if marked else "+-", strict=True)
            except OSError as exc:  # A later start tries again. This one goes on, because a new index takes the place of these files.
                nonlocal first
                try:
                    self._own.mark([path.name], type(exc).__name__)
                except OSError as unmarked:
                    first = first or unmarked
                return False

        noted = self._own.names()
        for metadata, files in parts.items():
            whole = ours(metadata)
            # An earlier version kept no list. Then only the metadata tells whose the other files are.
            mine = [path for path in files if whole and path.name not in noted or ours(path)]
            stays += [path for path in files if path not in mine and not is_gone(path)]
            if delete(mine) and whole or not linked:
                delete([metadata])
            elif not is_gone(metadata):
                stays.append(metadata)
        # A save that was killed leaves its half-written file.
        for path in self._base_path.glob(f".{index_name}_*.tmp"):
            if not half_written_index_file(index_name).fullmatch(path.name) or not ours(path):
                stays.append(path)
            else:
                delete([path])
        self._own.drop_gone()
        say_what_stays(self._base_path, (path.name for path in stays))
        if first is not None:
            raise first

    def _save_structured_index(
        self,
        index_name: str,
        kind: str,
        data: dict[str, Any],
        metadata: IndexMetadata,
    ) -> Path:
        validate_metadata(metadata.to_dict())
        # Validate JSON values before domain schemas, including unused nested fields.
        data_json = encode_json(data)
        if kind == "graph":
            validate_graph(data)
        else:
            validate_trees(data)
        metadata_json = encode_json(metadata.to_dict())
        path = self._base_path / f"{index_name}_{kind}.json"
        self._save(path, data_json)
        self._save(self._metadata_path(f"{index_name}_{kind}"), metadata_json)
        return path

    def _load_structured_index(
        self, index_name: str, kind: str
    ) -> tuple[dict[str, Any] | None, IndexMetadata | None]:
        try:
            data = decode_json((self._base_path / f"{index_name}_{kind}.json").read_bytes())
            metadata = IndexMetadata.from_dict(
                decode_json(self._metadata_path(f"{index_name}_{kind}").read_bytes())
            )
            if kind == "graph":
                validate_graph(data)
            else:
                validate_trees(data)
            return data, metadata
        except INVALID_DATA_ERRORS:
            return None, None

    def save_graph(
        self, index_name: str, graph_data: dict[str, Any], metadata: IndexMetadata
    ) -> Path:
        """Save GraphRAG JSON data without executable serialization."""
        return self._save_structured_index(index_name, "graph", graph_data, metadata)

    def load_graph(
        self, index_name: str
    ) -> tuple[dict[str, Any] | None, IndexMetadata | None]:
        """Return a graph miss for legacy, malformed or unreadable artifacts."""
        return self._load_structured_index(index_name, "graph")

    def save_trees(
        self, index_name: str, trees: dict[str, Any], metadata: IndexMetadata
    ) -> Path:
        """Save validated RAPTOR tree JSON data."""
        return self._save_structured_index(index_name, "trees", trees, metadata)

    def load_trees(
        self, index_name: str
    ) -> tuple[dict[str, Any] | None, IndexMetadata | None]:
        """Return a tree miss for legacy, malformed or cyclic artifacts."""
        return self._load_structured_index(index_name, "trees")

    def list_indexes(self) -> list[str]:
        """List all saved indexes."""
        indexes = set()
        for path in self._base_path.glob("*_metadata.json"):
            name = (
                path.stem.replace("_metadata", "")
                .replace("_sparse", "")
                .replace("_graph", "")
                .replace("_trees", "")
            )
            indexes.add(name)
        return sorted(indexes)


__all__ = [
    "CacheConfig",
    "CacheEvent",
    "DiskEmbeddingCache",
    "DiskQueryCache",
    "QueryCacheConfig",
    "IndexMetadata",
    "IndexPersistence",
    "get_disk_embedding_cache",
    "get_disk_query_cache",
    "close_disk_caches",
]
