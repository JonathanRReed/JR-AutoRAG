"""Document storage for ingestion and retrieval."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import secrets
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import RLock, Timer
from typing import Any

from .paths import data_path

logger = logging.getLogger(__name__)


@dataclass
class Document:
    id: str
    title: str
    text: str
    metadata: dict[str, str]


# Metadata keys that an earlier build of this branch used to hold trust and
# directive-scan state. Clients could write free-form metadata before, so
# these keys carry no authority. They are stripped once from existing rows and
# from legacy JSON imports. Trust and scans live in their own tables.
LEGACY_AUTHORITY_METADATA_KEYS = frozenset({
    "trust_level",
    "trust_content_sha256",
    "trust_updated_at",
    "directive_scan_version",
    "directive_detected",
    "directive_match_count",
    "directive_spans",
    "directive_scan_sha256",
})
_AUTHORITY_CLEANUP_MARKER = "authority_metadata_cleanup_v1"


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_title(title: str) -> str:
    return title.strip().casefold()


def _strip_authority_keys(metadata: Any) -> dict:
    if not isinstance(metadata, dict):
        return {}
    return {key: value for key, value in metadata.items() if key not in LEGACY_AUTHORITY_METADATA_KEYS}


@dataclass(frozen=True)
class TrustRecord:
    """An operator's trust decision, bound to the digest of the text it covers."""

    document_id: str
    trust_level: str
    content_sha256: str
    updated_at: str


class DocumentNotFoundError(KeyError):
    """The document does not exist in the store."""


class DocumentContentChangedError(RuntimeError):
    """The stored text no longer has the digest the caller expected."""


class DocumentStore:
    """SQLite-backed document registry with title index."""

    def __init__(self, path: Path | None = None, legacy_json_path: Path | None = None) -> None:
        self._path = Path(path or data_path("documents.db"))
        self._legacy_json_path = Path(legacy_json_path) if legacy_json_path else None
        self._lock = RLock()
        # A save must finish before the old files are removed. Keep this
        # separate from the read lock so questions can run during a save.
        self.index_files = RLock()
        self._checkpoint_timer: Timer | None = None
        self._saved_indexes: dict[str, Callable[[str], None]] = {}
        self._text_change = 0
        self._changed_id: str | None = None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._open_conn()
        self._ensure_schema()
        self._last_refresh = self._get_last_mutation()
        if self._is_empty():
            self._maybe_import_legacy()
        self._strip_legacy_authority_metadata()
        self._docs: dict[str, Document] = {}
        self._title_index: dict[str, str] = {}
        self._load_all()
        self._last_refresh = self._get_last_mutation()

    def _open_conn(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA secure_delete=ON")
        self._conn = conn
        return conn

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            return self._open_conn()
        return self._conn

    def _ensure_schema(self) -> None:
        self._ensure_conn()
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                title_normalized TEXT NOT NULL UNIQUE,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_documents_title_norm ON documents(title_normalized)"
        )
        # When the stored text was written, for retention. Server-owned: the
        # ``created_at`` in metadata is written by clients and never read for
        # age. Rows stored before this column existed take ``updated_at``,
        # which metadata-only writes also moved, so the backfill can only make
        # a document look newer than it is. That errs toward keeping data.
        columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(documents)")}
        if "text_stored_at" not in columns:
            try:
                self._conn.execute("ALTER TABLE documents ADD COLUMN text_stored_at REAL")
            except sqlite3.OperationalError as exc:
                # Another process opening the same store added it first.
                if "duplicate column" not in str(exc).lower():
                    raise
        self._conn.execute("UPDATE documents SET text_stored_at = updated_at WHERE text_stored_at IS NULL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('last_mutation', ?)",
            (time.time(),),
        )
        # Server-only state. Only the trust endpoint writes document_trust and
        # only the server's own detector writes document_scans; neither is
        # reachable through document metadata.
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_trust (
                doc_id TEXT PRIMARY KEY,
                trust_level TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # A counter that every change to how sources are screened advances: a
        # trust decision, a trust record dropped because the text changed, a
        # deletion, a new untrusted_directive_policy and a new detector version.
        # Requests read it at the start and skip writing answers to the query
        # cache and conversation memory if it moved while they ran.
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS screening_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_scans (
                doc_id TEXT PRIMARY KEY,
                detector_version TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                detected INTEGER NOT NULL,
                match_count INTEGER NOT NULL,
                spans_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS document_pdfs (
                doc_id TEXT PRIMARY KEY, text_sha256 TEXT NOT NULL,
                pdf_sha256 TEXT NOT NULL, content BLOB NOT NULL
            )"""
        )
        self._conn.commit()

    def _normalize_title(self, title: str) -> str:
        return normalize_title(title)

    def _is_empty(self) -> bool:
        cursor = self._conn.execute("SELECT COUNT(*) AS count FROM documents")
        row = cursor.fetchone()
        return row is None or row["count"] == 0

    def _get_last_mutation(self) -> float:
        conn = self._ensure_conn()
        cursor = conn.execute("SELECT value FROM meta WHERE key = 'last_mutation'")
        row = cursor.fetchone()
        if row is None:
            return 0.0
        return float(row["value"])

    def _touch_mutation(self) -> None:
        with self._ensure_conn():
            changed_at = self._mark_changed()
        self._last_refresh = changed_at

    def _mark_changed(self) -> float:
        """Tell other readers of the database that it changed. Runs inside the caller's transaction."""
        value = time.time()
        self._ensure_conn().execute(
            """
            INSERT INTO meta (key, value)
            VALUES ('last_mutation', ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value
            """,
            (value,),
        )
        return value

    def _refresh_if_needed(self) -> None:
        with self._lock:
            self._ensure_conn()
            current = self._get_last_mutation()
            if current > self._last_refresh:
                self._load_all()
                self._last_refresh = current

    def _maybe_import_legacy(self) -> None:
        if not self._legacy_json_path or not self._legacy_json_path.exists():
            return
        try:
            raw = json.loads(self._legacy_json_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            text = str(item.get("text", ""))
            # Legacy metadata came from clients: it carries no trust or scan state.
            metadata = _strip_authority_keys(item.get("metadata") or {})
            if not title:
                continue
            doc_id = str(item.get("id") or uuid.uuid4())
            normalized = self._normalize_title(title)
            metadata_json = json.dumps(metadata)
            updated_at = time.time()
            self._conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (id, title, title_normalized, text, metadata_json, updated_at, text_stored_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, title, normalized, text, metadata_json, updated_at, updated_at),
            )
        self._conn.commit()
        self._touch_mutation()
        with contextlib.suppress(Exception):
            self._legacy_json_path.unlink()

    def _strip_legacy_authority_metadata(self) -> None:
        """Remove trust and scan keys from every stored row, once per database."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (_AUTHORITY_CLEANUP_MARKER,)
            ).fetchone()
            if row is not None:
                return
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                changed = False
                for doc_row in self._conn.execute("SELECT id, metadata_json FROM documents").fetchall():
                    try:
                        metadata = json.loads(doc_row["metadata_json"]) if doc_row["metadata_json"] else {}
                    except Exception:
                        metadata = {}
                    cleaned = _strip_authority_keys(metadata)
                    if cleaned != metadata:
                        changed = True
                        self._conn.execute(
                            "UPDATE documents SET metadata_json = ? WHERE id = ?",
                            (json.dumps(cleaned), doc_row["id"]),
                        )
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    (_AUTHORITY_CLEANUP_MARKER, time.time()),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            if changed:
                self._touch_mutation()

    def _load_all(self) -> None:
        self._changed(None)
        self._docs = {}
        self._title_index = {}
        cursor = self._conn.execute(
            "SELECT id, title, text, metadata_json, title_normalized FROM documents"
        )
        for row in cursor.fetchall():
            metadata = {}
            try:
                metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            except Exception:
                metadata = {}
            doc = Document(
                id=row["id"],
                title=row["title"],
                text=row["text"],
                metadata=metadata,
            )
            self._docs[doc.id] = doc
            if row["title_normalized"]:
                self._title_index[row["title_normalized"]] = doc.id

    def _changed(self, doc_id: str | None) -> None:
        self._text_change += 1
        self._changed_id = doc_id

    def last_text_change(self) -> tuple[int, str | None]:
        """A local sequence number and the one document changed, or None after a reload or clear.

        Processing status updates don't move passages. A write by another process forces a reload.
        """
        with self._lock:
            self._refresh_if_needed()
            return self._text_change, self._changed_id

    def register_index(self, path: str, remove: Callable[[str], None]) -> None:
        with self.index_files:
            self._saved_indexes[path] = remove

    def _discard_indexes(self) -> None:
        """Remove old snapshots before committing a change, even if indexing never starts."""
        first = None
        for remove in self._saved_indexes.values():
            try:
                remove("default")
            except Exception as exc:
                first = first or exc
        if first is not None:
            raise first

    def _checkpoint(self) -> bool:
        """Try once without changing the writer's busy timeout or using its cursors."""
        if str(self._path) == ":memory:":
            return True
        uri = self._path.absolute().as_uri() + "?mode=rw"
        with contextlib.closing(sqlite3.connect(uri, timeout=0, uri=True)) as conn:
            busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            return not busy

    def _try_checkpoint(self, attempt: int = 0) -> None:
        """A committed write stands even if another reader is using the journal."""
        if attempt:
            with self._lock:
                if self._checkpoint_timer is None:
                    return
                self._checkpoint_timer = None
        try:
            if self._checkpoint():
                return
        except sqlite3.Error:
            logger.debug("Document checkpoint deferred", exc_info=True)
        if attempt >= 4:
            return
        with self._lock:
            if self._conn is None or self._checkpoint_timer is not None:
                return
            retry = Timer(0.1 * 2**attempt, self._try_checkpoint, (attempt + 1,))
            retry.daemon = True
            self._checkpoint_timer = retry
            try:
                retry.start()
            except RuntimeError:
                self._checkpoint_timer = None
                logger.warning("Could not schedule a document checkpoint")

    def _write_doc(self, doc: Document, *, replace_pdf: bool = False, original_pdf: bytes | None = None) -> bool:
        normalized = self._normalize_title(doc.title)
        metadata_json = json.dumps(doc.metadata)
        updated_at = time.time()
        replacing = doc.id in self._docs
        if replacing:
            self._discard_indexes()
        with self._conn:  # All of it or nothing: an open transaction would lock everyone else out.
            self._write_rows(doc, normalized, metadata_json, updated_at, replace_pdf, original_pdf)
            changed_at = self._mark_changed()
        self._last_refresh = changed_at
        self._changed(doc.id)
        return replacing

    def _write_rows(
        self, doc: Document, normalized: str, metadata_json: str, updated_at: float,
        replace_pdf: bool, original_pdf: bytes | None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO documents (id, title, title_normalized, text, metadata_json, updated_at, text_stored_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                title_normalized=excluded.title_normalized,
                text=excluded.text,
                metadata_json=excluded.metadata_json,
                updated_at=excluded.updated_at,
                text_stored_at=CASE WHEN documents.text = excluded.text
                    THEN documents.text_stored_at ELSE excluded.text_stored_at END
            """,
            (doc.id, doc.title, normalized, doc.text, metadata_json, updated_at, updated_at),
        )
        self._conn.execute(
            "DELETE FROM document_pdfs WHERE doc_id = ? AND (text_sha256 != ? OR ?)",
            (doc.id, content_sha256(doc.text), replace_pdf),
        )
        if original_pdf is not None:
            self._conn.execute(
                "INSERT OR REPLACE INTO document_pdfs VALUES (?, ?, ?, ?)",
                (doc.id, content_sha256(doc.text), hashlib.sha256(original_pdf).hexdigest(), original_pdf),
            )
        # A trust decision covers the text it was made for. When the text
        # changes the record is deleted in the same transaction, so restoring
        # the earlier text later does not restore the earlier decision.
        dropped = self._conn.execute(
            "DELETE FROM document_trust WHERE doc_id = ? AND content_sha256 != ?",
            (doc.id, content_sha256(doc.text)),
        ).rowcount
        if dropped:
            self._advance_screening_revision_in_transaction()

    def add(
        self,
        title: str,
        text: str,
        metadata: dict[str, str] | None = None,
        on_duplicate: str = "reject",
        original_pdf: bytes | None = None,
        before_store: Callable[[str], None] | None = None,
    ) -> Document:
        """Store a document.

        ``before_store`` gets the document's id before anyone can read it. The
        access rule is written there: a document without one can be read by all.
        If it raises, nothing is stored.
        """
        normalized = self._normalize_title(title)
        if not normalized:
            raise ValueError("Document title cannot be empty")
        with self.index_files if on_duplicate != "reject" else contextlib.nullcontext(), self._lock:
            self._refresh_if_needed()
            existing_id = self._title_index.get(normalized)
            if existing_id:
                if on_duplicate == "reject":
                    raise ValueError(f"Document title already exists: {title}")
                doc_id = existing_id
            else:
                doc_id = str(uuid.uuid4())
            meta = dict(metadata or {})
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            meta.setdefault("created_at", now)
            meta["updated_at"] = now
            doc = Document(id=doc_id, title=title, text=text, metadata=meta)
            if before_store is not None:
                before_store(doc.id)
            try:
                replacing = self._write_doc(doc, replace_pdf=True, original_pdf=original_pdf)
            except sqlite3.IntegrityError:
                if on_duplicate == "reject":
                    raise
                self._refresh_if_needed()
                existing_id = self._title_index.get(normalized)
                if not existing_id:
                    raise
                doc.id = existing_id
                if before_store is not None:
                    before_store(doc.id)
                replacing = self._write_doc(doc, replace_pdf=True, original_pdf=original_pdf)
            self._docs[doc.id] = doc
            self._title_index[normalized] = doc.id
        if replacing:
            self._try_checkpoint()
        return doc

    def list(self) -> list[Document]:
        self._refresh_if_needed()
        with self._lock:
            return list(self._docs.values())

    def index_id(self) -> str:
        """The name of this collection in citations. Made once and kept in the database, so a copy of the folder has the same."""
        with self._lock:
            query = "SELECT value FROM screening_state WHERE key = 'index_id'"
            row = self._ensure_conn().execute(query).fetchone()
            if row is None:
                # Made from the oldest id there is: a folder that can't be written to gets the same name every time.
                first = self._conn.execute("SELECT MIN(id) FROM documents").fetchone()[0] or str(uuid.uuid4())
                with self._conn:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO screening_state (key, value) VALUES ('index_id', ?)", (content_sha256(first),))
                row = self._conn.execute(query).fetchone()
            return str(row["value"])

    def get_revision(self) -> str:
        """Return the durable mutation marker for local cache invalidation."""
        with self._lock:
            return repr(self._get_last_mutation())

    def get(self, doc_id: str) -> Document | None:
        self._refresh_if_needed()
        with self._lock:
            return self._docs.get(doc_id)

    def get_by_title(self, title: str) -> Document | None:
        normalized = self._normalize_title(title)
        if not normalized:
            return None
        self._refresh_if_needed()
        with self._lock:
            doc_id = self._title_index.get(normalized)
            if not doc_id:
                return None
            return self._docs.get(doc_id)

    def upsert(self, doc: Document) -> None:
        normalized = self._normalize_title(doc.title)
        if not normalized:
            raise ValueError("Document title cannot be empty")
        with self.index_files, self._lock:
            self._refresh_if_needed()
            existing_id = self._title_index.get(normalized)
            if existing_id and existing_id != doc.id:
                raise ValueError(f"Document title already exists: {doc.title}")
            meta = dict(doc.metadata or {})
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            meta.setdefault("created_at", now)
            meta["updated_at"] = now
            doc.metadata = meta
            try:
                replacing = self._write_doc(doc)
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Document title already exists: {doc.title}") from exc
            self._docs[doc.id] = doc
            self._title_index[normalized] = doc.id
        if replacing:
            self._try_checkpoint()

    def delete(self, doc_id: str) -> None:
        with self.index_files, self._lock:
            self._refresh_if_needed()
            doc = self._docs.get(doc_id)
            if not doc:
                return
            normalized = self._normalize_title(doc.title)
            self._discard_indexes()
            with self._conn:
                self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                self._conn.execute("DELETE FROM document_trust WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM document_scans WHERE doc_id = ?", (doc_id,))
                self._conn.execute("DELETE FROM document_pdfs WHERE doc_id = ?", (doc_id,))
                self._advance_screening_revision_in_transaction()
            # The delete has committed: drop it here too, so the caller cleans up after it.
            try:
                self._touch_mutation()
            except Exception:
                logger.exception("Document %s deleted; the mutation marker was not updated", doc_id)
            del self._docs[doc_id]
            self._changed(doc_id)
            if normalized in self._title_index:
                del self._title_index[normalized]
        self._try_checkpoint()

    def get_original_pdf(self, doc_id: str, expected_text: str) -> bytes | None:
        """Read only bytes bound to the current stored text and their original digest."""
        with self._lock:
            row = self._conn.execute(
                "SELECT p.* FROM document_pdfs p JOIN documents d ON d.id = p.doc_id "
                "WHERE p.doc_id = ? AND d.text = ?", (doc_id, expected_text),
            ).fetchone()
            if row is None or row["text_sha256"] != content_sha256(expected_text):
                return None
            content = bytes(row["content"])
            if hashlib.sha256(content).hexdigest() != row["pdf_sha256"]:
                return None
            return content

    def stored_before(self, cutoff: float) -> list[tuple[str, str, float]]:
        """Documents whose text was stored before ``cutoff``: (id, title, text_stored_at), oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, text_stored_at FROM documents WHERE text_stored_at < ? ORDER BY text_stored_at",
                (cutoff,),
            ).fetchall()
        return [(row["id"], row["title"], float(row["text_stored_at"])) for row in rows]

    def delete_if_stored_before(
        self, doc_id: str, cutoff: float, before_commit: Callable[[], None] | None = None
    ) -> bool:
        """Delete a document only if its text is still older than ``cutoff``.

        The condition is checked by the DELETE itself, so text written under
        the same id since the caller looked is kept. Returns whether a row
        was deleted; trust and scan rows go with it in the same transaction.

        ``before_commit`` runs after the row is deleted and before the
        transaction commits. If it raises, the deletion is rolled back, so a
        caller that writes its audit entry there never deletes without one.
        """
        with self.index_files, self._lock:
            # As delete() does: pick up another process's changes before this
            # one moves the mutation marker past them.
            self._refresh_if_needed()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                deleted = self._conn.execute(
                    "DELETE FROM documents WHERE id = ? AND text_stored_at < ?", (doc_id, cutoff)
                ).rowcount
                if deleted:
                    self._discard_indexes()
                    self._conn.execute("DELETE FROM document_trust WHERE doc_id = ?", (doc_id,))
                    self._conn.execute("DELETE FROM document_scans WHERE doc_id = ?", (doc_id,))
                    self._conn.execute("DELETE FROM document_pdfs WHERE doc_id = ?", (doc_id,))
                    self._advance_screening_revision_in_transaction()
                    if before_commit is not None:
                        before_commit()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            if not deleted:
                return False
            # The delete has committed: report it, so the caller cleans up after it.
            try:
                self._touch_mutation()
            except Exception:
                logger.exception("Document %s deleted; the mutation marker was not updated", doc_id)
            doc = self._docs.pop(doc_id, None)
            self._changed(doc_id)
            if doc is not None and self._title_index.get(self._normalize_title(doc.title)) == doc_id:
                del self._title_index[self._normalize_title(doc.title)]
        self._try_checkpoint()
        return True

    def clear(self) -> list[str]:
        """Delete every document and return the ids that were deleted."""
        with self.index_files, self._lock:
            deleted = [str(row["id"]) for row in self._conn.execute("SELECT id FROM documents")]
            self._discard_indexes()
            with self._conn:
                self._conn.execute("DELETE FROM documents")
                self._conn.execute("DELETE FROM document_trust")
                self._conn.execute("DELETE FROM document_scans")
                self._conn.execute("DELETE FROM document_pdfs")
                self._advance_screening_revision_in_transaction()
            # As in delete(): the rows are gone, so the caller must get to clean up after them.
            try:
                self._touch_mutation()
            except Exception:
                logger.exception("All documents deleted; the mutation marker was not updated")
            self._docs = {}
            self._changed(None)
            self._title_index = {}
            if self._legacy_json_path and self._legacy_json_path.exists():
                with contextlib.suppress(Exception):
                    self._legacy_json_path.unlink()
        self._try_checkpoint()
        return deleted

    def _current_text(self, doc_id: str) -> str | None:
        row = self._conn.execute("SELECT text FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return None if row is None else str(row["text"])

    @staticmethod
    def _trust_from_row(row: sqlite3.Row) -> TrustRecord:
        return TrustRecord(
            document_id=row["doc_id"],
            trust_level=row["trust_level"],
            content_sha256=row["content_sha256"],
            updated_at=row["updated_at"],
        )

    def get_trust(self, doc_id: str) -> TrustRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id, trust_level, content_sha256, updated_at FROM document_trust WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return None if row is None else self._trust_from_row(row)

    def trust_records(self) -> dict[str, TrustRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, trust_level, content_sha256, updated_at FROM document_trust"
            ).fetchall()
        return {row["doc_id"]: self._trust_from_row(row) for row in rows}

    def set_trust(self, doc_id: str, trust_level: str, expected_content_sha256: str) -> TrustRecord:
        """Record an operator trust decision for the text as currently stored.

        The decision is bound to ``expected_content_sha256``. If the stored
        text has a different digest (it was replaced after the caller read
        it), nothing is written and DocumentContentChangedError is raised.
        The document row itself is not touched.
        """
        updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                text = self._current_text(doc_id)
                if text is None:
                    raise DocumentNotFoundError(doc_id)
                digest = content_sha256(text)
                if digest != expected_content_sha256:
                    raise DocumentContentChangedError(doc_id)
                self._conn.execute(
                    """
                    INSERT INTO document_trust (doc_id, trust_level, content_sha256, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        trust_level=excluded.trust_level,
                        content_sha256=excluded.content_sha256,
                        updated_at=excluded.updated_at
                    """,
                    (doc_id, trust_level, digest, updated_at),
                )
                self._advance_screening_revision_in_transaction()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return TrustRecord(doc_id, trust_level, digest, updated_at)

    def _advance_screening_revision_in_transaction(self) -> None:
        """Advance the screening revision inside the caller's open transaction."""
        self._conn.execute(
            """
            INSERT INTO screening_state (key, value) VALUES ('revision', '1')
            ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT)
            """
        )
        # The key that signs answers for chat history changes with the
        # revision, so no answer signed under the earlier screening verifies.
        self._conn.execute(
            "INSERT OR REPLACE INTO screening_state (key, value) VALUES ('history_key', ?)",
            (secrets.token_hex(32),),
        )

    def get_screening_revision(self) -> int:
        """The current screening revision, read from the database (not a cache)."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM screening_state WHERE key = 'revision'").fetchone()
        return 0 if row is None else int(row["value"])

    def get_screening_state(self) -> tuple[int, str]:
        """The screening revision and the history key, from one read.

        The key never leaves the server. A store that has none yet (new, or
        written by an earlier version) gets one here; INSERT OR IGNORE means
        two processes doing this at once end up with the same key.
        """
        query = "SELECT key, value FROM screening_state WHERE key IN ('revision', 'history_key')"
        with self._lock:
            values = {row["key"]: row["value"] for row in self._conn.execute(query)}
            if "history_key" not in values:
                try:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO screening_state (key, value) VALUES ('history_key', ?)",
                        (secrets.token_hex(32),),
                    )
                    self._conn.commit()
                except Exception:
                    self._conn.rollback()
                    raise
                values = {row["key"]: row["value"] for row in self._conn.execute(query)}
        return int(values.get("revision", 0)), values["history_key"]

    def note_screening_inputs(self, **inputs: str) -> int:
        """Record the policy and detector version screening runs under.

        Any value that differs from the one recorded advances the screening
        revision, so answers produced under the earlier value are neither
        served from the query cache nor written by requests still running.
        Returns the revision after the update.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                changed = False
                for key, value in sorted(inputs.items()):
                    row = self._conn.execute(
                        "SELECT value FROM screening_state WHERE key = ?", (f"input:{key}",)
                    ).fetchone()
                    if row is not None and row["value"] == value:
                        continue
                    changed = True
                    self._conn.execute(
                        "INSERT OR REPLACE INTO screening_state (key, value) VALUES (?, ?)",
                        (f"input:{key}", value),
                    )
                if changed:
                    self._advance_screening_revision_in_transaction()
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_screening_revision()

    def get_directive_scan(self, doc_id: str) -> dict[str, Any] | None:
        """Return the stored detector row for a document, unvalidated."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT detector_version, content_sha256, detected, match_count, spans_json
                FROM document_scans WHERE doc_id = ?
                """,
                (doc_id,),
            ).fetchone()
        return None if row is None else dict(row)

    def set_directive_scan(
        self,
        doc_id: str,
        *,
        detector_version: str,
        content_sha256_value: str,
        detected: bool,
        match_count: int,
        spans: list[str],
    ) -> bool:
        """Store a detector result if it was computed on the text now stored."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                text = self._current_text(doc_id)
                if text is None or content_sha256(text) != content_sha256_value:
                    self._conn.rollback()
                    return False
                self._conn.execute(
                    """
                    INSERT INTO document_scans
                        (doc_id, detector_version, content_sha256, detected, match_count, spans_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        detector_version=excluded.detector_version,
                        content_sha256=excluded.content_sha256,
                        detected=excluded.detected,
                        match_count=excluded.match_count,
                        spans_json=excluded.spans_json,
                        updated_at=excluded.updated_at
                    """,
                    (
                        doc_id,
                        detector_version,
                        content_sha256_value,
                        1 if detected else 0,
                        int(match_count),
                        json.dumps(list(spans)),
                        time.time(),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return True

    def update_metadata_fields(
        self, doc_id: str, updates: dict[str, str], *, expected_text: str | None = None,
    ) -> bool:
        """Merge ``updates`` into the current stored row's metadata.

        Reads and writes inside one transaction, so text and other metadata
        written since the caller's snapshot are kept. Returns False if the
        document no longer exists or the stored text has since changed.
        """
        with self._lock:
            # Pick up rows other workers wrote before this write marks the
            # snapshot current. Without it, a document another worker added
            # stays invisible here: the mutation marker moves past it and no
            # later read reloads.
            self._refresh_if_needed()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT title, text, metadata_json FROM documents WHERE id = ?", (doc_id,)
                ).fetchone()
                if row is None or (expected_text is not None and row["text"] != expected_text):
                    self._conn.rollback()
                    return False
                try:
                    metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
                except Exception:
                    metadata = {}
                metadata.update(updates)
                metadata["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                self._conn.execute(
                    "UPDATE documents SET metadata_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(metadata), time.time(), doc_id),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            self._touch_mutation()
            self._docs[doc_id] = Document(id=doc_id, title=row["title"], text=row["text"], metadata=metadata)
        return True

    def close(self) -> None:
        """Checkpoint WAL and close the SQLite connection cleanly."""
        with self._lock:
            if self._checkpoint_timer is not None:
                self._checkpoint_timer.cancel()
                self._checkpoint_timer = None
            conn, self._conn = self._conn, None
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                self._checkpoint()
            conn.close()
