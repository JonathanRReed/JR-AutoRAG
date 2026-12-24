"""The exam on disk: questions, the exact text spans that answer them, and past results.

Quotes, questions and answers come from the user's documents, so they live and
die with them: deleting a document deletes every question written from it, and
text that is replaced takes its quotes along. Runs hold ids, positions and
numbers, never text.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .spans import nearest

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY, content_sha256 TEXT NOT NULL, side TEXT
);
CREATE TABLE IF NOT EXISTS passages (
    document_id TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    position INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (document_id, start, end)
);
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY, fact_id TEXT NOT NULL, text TEXT NOT NULL, style TEXT NOT NULL, answer TEXT NOT NULL,
    answerable INTEGER NOT NULL, source TEXT NOT NULL, split TEXT NOT NULL, status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '', overlap REAL NOT NULL DEFAULT 0, origin_document_id TEXT NOT NULL DEFAULT '',
    held_out INTEGER NOT NULL DEFAULT 0, writer TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS questions_by_fact ON questions(fact_id);
CREATE TABLE IF NOT EXISTS gold (
    fact_id TEXT NOT NULL, part INTEGER NOT NULL, document_id TEXT NOT NULL, content_sha256 TEXT NOT NULL,
    start INTEGER NOT NULL, end INTEGER NOT NULL, quote TEXT NOT NULL, found_by TEXT NOT NULL,
    PRIMARY KEY (fact_id, part, document_id, start, end)
);
CREATE TABLE IF NOT EXISTS ruled_out (
    fact_id TEXT NOT NULL, document_id TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    found_by TEXT NOT NULL, PRIMARY KEY (fact_id, document_id, start, end)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL, setup_id TEXT NOT NULL, question_id TEXT NOT NULL, hits TEXT, answer TEXT,
    PRIMARY KEY (run_id, setup_id, question_id)
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class Gold:
    """One place in the documents that answers a question, or one part of it."""

    part: int
    document_id: str
    content_sha256: str
    start: int
    end: int
    quote: str
    found_by: str = "writer"


@dataclass
class Question:
    text: str
    style: str  # keyword, natural, reworded, two_passage, unanswerable
    answer: str
    fact_id: str
    split: str  # practice, sealed
    answerable: bool = True
    source: str = "machine"  # machine, approved, user
    status: str = "active"  # active, unchecked, dropped, retired
    reason: str = ""
    overlap: float = 0.0
    # The document the wording came from. Empty only for a question the user typed without one.
    origin_document_id: str = ""
    # The origin is hidden while this question is asked, which is what makes it unanswerable.
    held_out: bool = False
    writer: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    gold: list[Gold] = field(default_factory=list)

    @property
    def documents(self) -> set[str]:
        return {g.document_id for g in self.gold} | ({self.origin_document_id} - {""})

    @property
    def written_from(self) -> set[str]:
        """The documents the question was written from, without those where the answer also turned up."""
        return {g.document_id for g in self.gold if g.found_by in ("writer", "user")} | ({self.origin_document_id} - {""})

    @property
    def parts(self) -> list[list[Gold]]:
        """The gold spans, grouped by the piece of the answer they give."""
        return [[g for g in self.gold if g.part == part] for part in sorted({g.part for g in self.gold})]


_COLUMNS = (
    "id", "fact_id", "text", "style", "answer", "answerable", "source", "split", "status", "reason", "overlap",
    "origin_document_id", "held_out", "writer", "created_at",
)


@dataclass
class Changes:
    """What moving the exam to the current documents did."""

    added: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    retired: int = 0
    kept: int = 0

    def __bool__(self) -> bool:
        return bool(self.added or self.replaced or self.removed)


class ExamStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        # As in the document store: deleted text is overwritten, not just unlinked.
        self._conn.execute("PRAGMA secure_delete=ON")
        self._conn.executescript(_SCHEMA)
        # A run that was going when the app stopped is not going any more.
        self._conn.execute("UPDATE runs SET status = 'stopped' WHERE status = 'running'")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def writing(self) -> Iterator[sqlite3.Connection]:
        """One transaction. Nested use joins the outer one."""
        with self._lock:
            if self._conn.in_transaction:
                yield self._conn
                return
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def _rows(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(args)).fetchall()

    # --- settings and counters ---

    def get(self, key: str, default: Any = None) -> Any:
        rows = self._rows("SELECT value FROM state WHERE key = ?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def set(self, key: str, value: Any) -> None:
        with self.writing() as conn:
            conn.execute("INSERT OR REPLACE INTO state VALUES (?, ?)", (key, json.dumps(value)))

    def add(self, key: str, amount: float) -> None:
        with self.writing():
            self.set(key, self.get(key, 0) + amount)

    # --- questions ---

    def questions(self, *, status: str | None = "active", ids: Iterable[str] | None = None) -> list[Question]:
        with self._lock:
            sql, args = "SELECT * FROM questions", []
            if ids is not None:
                wanted = set(ids)
                rows = [row for row in self._rows(sql) if row["id"] in wanted]
            else:
                if status is not None:
                    sql, args = f"{sql} WHERE status = ?", [status]
                rows = self._rows(f"{sql} ORDER BY created_at, id", args)
            gold: dict[str, list[Gold]] = {}
            for g in self._rows("SELECT * FROM gold ORDER BY part, rowid"):
                gold.setdefault(g["fact_id"], []).append(
                    Gold(g["part"], g["document_id"], g["content_sha256"], g["start"], g["end"], g["quote"], g["found_by"])
                )
        return [
            Question(**{
                **{key: row[key] for key in _COLUMNS},
                "answerable": bool(row["answerable"]),
                "held_out": bool(row["held_out"]),
                "gold": gold.get(row["fact_id"], []),
            })
            for row in rows
        ]

    def question(self, question_id: str) -> Question | None:
        return next(iter(self.questions(ids=[question_id])), None)

    def save(self, questions: Iterable[Question]) -> int:
        """Insert or replace questions, and add their gold spans to what is known.

        A question whose document was deleted or replaced while it was being
        written is not saved: a delete must not be undone by work in progress.
        """
        saved = 0
        with self.writing() as conn:
            stored = {r["document_id"]: r["content_sha256"] for r in conn.execute("SELECT * FROM documents")}
            for q in questions:
                if not q.documents <= set(stored) or any(g.content_sha256 != stored[g.document_id] for g in q.gold):
                    continue
                saved += 1
                conn.execute(
                    f"INSERT OR REPLACE INTO questions ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                    [getattr(q, key) for key in _COLUMNS],
                )
                self.add_gold(q.fact_id, q.gold)
        return saved

    def add_gold(self, fact_id: str, gold: Iterable[Gold]) -> None:
        with self.writing() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO gold SELECT ?, ?, ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM documents "
                "WHERE document_id = ? AND content_sha256 = ?) AND EXISTS (SELECT 1 FROM questions WHERE fact_id = ?)",
                [(fact_id, g.part, g.document_id, g.content_sha256, g.start, g.end, g.quote, g.found_by,
                  g.document_id, g.content_sha256, fact_id) for g in gold],
            )

    def mark(self, question_id: str, status: str, reason: str) -> None:
        with self.writing() as conn:
            conn.execute("UPDATE questions SET status = ?, reason = ? WHERE id = ?", (status, reason, question_id))

    def delete_question(self, question_id: str) -> bool:
        with self.writing() as conn:
            found = conn.execute("DELETE FROM questions WHERE id = ?", (question_id,)).rowcount > 0
            self._sweep(conn)
        self._flush()
        return found

    # --- what has been judged ---

    def rule_out(self, fact_id: str, places: Iterable[tuple[str, int, int, str]]) -> None:
        with self.writing() as conn:
            conn.executemany("INSERT OR IGNORE INTO ruled_out VALUES (?, ?, ?, ?, ?)", [(fact_id, *p) for p in places])

    def ruled_out(self, fact_id: str) -> list[tuple[str, int, int]]:
        return [tuple(r) for r in self._rows(
            "SELECT document_id, start, end FROM ruled_out WHERE fact_id = ?", (fact_id,))]

    # --- passages waiting to be written about ---

    def plan_passages(self, places: Iterable[tuple[str, int, int]]) -> int:
        with self.writing() as conn:
            first = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM passages").fetchone()[0]
            return sum(
                conn.execute(
                    "INSERT OR IGNORE INTO passages VALUES (?, ?, ?, ?, 'waiting', '')", (*place, first + i)
                ).rowcount
                for i, place in enumerate(places)
            )

    def waiting_passages(self) -> list[tuple[str, int, int]]:
        return [tuple(r) for r in self._rows(
            "SELECT document_id, start, end FROM passages WHERE status = 'waiting' ORDER BY position")]

    def all_passages(self) -> list[tuple[str, int, int]]:
        return [tuple(r) for r in self._rows("SELECT document_id, start, end FROM passages")]

    def finish_passage(self, place: tuple[str, int, int], status: str, reason: str = "") -> None:
        with self.writing() as conn:
            conn.execute(
                "UPDATE passages SET status = ?, reason = ? WHERE document_id = ? AND start = ? AND end = ?",
                (status, reason, *place),
            )

    def skipped_passages(self) -> dict[str, int]:
        """Why passages gave no question, and how many each reason cost."""
        return {r["reason"]: r["n"] for r in self._rows(
            "SELECT reason, COUNT(*) AS n FROM passages WHERE status = 'dropped' GROUP BY reason ORDER BY n DESC")}

    # --- which half a document belongs to ---

    def side(self, document_ids: Iterable[str], sealed_share: float = 0.6) -> str | None:
        """The half these documents belong to, choosing one if they are new.

        None when they already sit in different halves: a question that uses
        both would leak one half into the other.
        """
        document_ids = list(dict.fromkeys(document_ids))
        with self.writing() as conn:
            sides = {r["document_id"]: r["side"] for r in conn.execute("SELECT document_id, side FROM documents")}
            known = {sides[d] for d in document_ids if sides.get(d)}
            if len(known) > 1:
                return None
            if known:
                side = known.pop()
            else:
                used = [s for s in sides.values() if s]
                side = "sealed" if used.count("sealed") < sealed_share * (len(used) + 1) else "practice"
            conn.executemany("UPDATE documents SET side = ? WHERE document_id = ?", [(side, d) for d in document_ids])
            return side

    def retire_sealed(self) -> int:
        """The sealed questions have been used up. They become practice, and documents are split afresh."""
        with self.writing() as conn:
            moved = conn.execute("UPDATE questions SET split = 'practice' WHERE split = 'sealed'").rowcount
            conn.execute("UPDATE documents SET side = NULL")
            self.set("sealed_uses", [])
            return moved

    # --- following the documents ---

    def document_ids(self) -> set[str]:
        return {r["document_id"] for r in self._rows("SELECT document_id FROM documents")}

    def follow(self, texts: dict[str, tuple[str, str]], busy: Iterable[str] = ()) -> Changes:
        """Move the exam to the documents as they are now.

        ``texts`` maps each usable document id to its hash and text. A document
        that is not in it was deleted, or is withheld, and goes the same way.
        ``busy`` documents are still being processed and are left for later.
        """
        changes = Changes()
        with self.writing() as conn:
            known = {r["document_id"]: r["content_sha256"] for r in conn.execute("SELECT * FROM documents")}
            changes.removed = [d for d in known if d not in texts and d not in set(busy)]
            if changes.removed:
                before = self._count(conn)
                self.forget(changes.removed)
                changes.retired += before - self._count(conn)
            for document_id, (digest, text) in texts.items():
                if document_id not in known:
                    changes.added.append(document_id)
                    conn.execute("INSERT INTO documents VALUES (?, ?, NULL)", (document_id, digest))
                elif known[document_id] != digest:
                    changes.replaced.append(document_id)
                    kept, retired = self._replace(conn, document_id, digest, text)
                    changes.kept += kept
                    changes.retired += retired
        if changes.removed or changes.replaced:
            self._flush()
        return changes

    @staticmethod
    def _count(conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT COUNT(*) FROM questions WHERE status = 'active'").fetchone()[0]

    def _replace(self, conn: sqlite3.Connection, document_id: str, digest: str, text: str) -> tuple[int, int]:
        conn.execute("UPDATE documents SET content_sha256 = ? WHERE document_id = ?", (digest, document_id))
        conn.execute("DELETE FROM passages WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM ruled_out WHERE document_id = ?", (document_id,))
        touched = set()
        for g in conn.execute("SELECT rowid, * FROM gold WHERE document_id = ?", (document_id,)).fetchall():
            touched.add(g["fact_id"])
            conn.execute("DELETE FROM gold WHERE rowid = ?", (g["rowid"],))
            place = nearest(text, g["quote"], g["start"])
            if place is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO gold VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (g["fact_id"], g["part"], document_id, digest, *place, g["quote"], g["found_by"]),
                )
        kept = retired = 0
        rows = conn.execute(
            "SELECT id, fact_id, style, answerable, held_out FROM questions WHERE status IN ('active', 'unchecked') "
            "AND (origin_document_id = ? OR fact_id IN (SELECT value FROM json_each(?)))",
            (document_id, json.dumps(sorted(touched))),
        ).fetchall()
        for q in rows:
            if not q["answerable"] and not q["held_out"]:
                # The new text may answer it. It sits out until that is checked.
                conn.execute("UPDATE questions SET status = 'unchecked' WHERE id = ?", (q["id"],))
                continue
            parts = conn.execute("SELECT COUNT(DISTINCT part) FROM gold WHERE fact_id = ?", (q["fact_id"],)).fetchone()[0]
            needed = 2 if q["style"] == "two_passage" else 1
            if parts >= needed:
                kept += 1
                continue
            retired += 1
            conn.execute(
                "UPDATE questions SET status = 'retired', answer = '', "
                "reason = 'The text it was written from changed.' WHERE id = ?", (q["id"],))
            conn.execute("DELETE FROM gold WHERE fact_id = ?", (q["fact_id"],))
        return kept, retired

    def forget(self, document_ids: Iterable[str] | None = None) -> int:
        """Delete every question, quote and passage that came from these documents. None means all of them."""
        with self.writing() as conn:
            before = conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            if document_ids is None:
                for table in ("questions", "gold", "ruled_out", "passages", "documents", "results"):
                    conn.execute(f"DELETE FROM {table}")
            else:
                for document_id in document_ids:
                    conn.execute("DELETE FROM questions WHERE origin_document_id = ?", (document_id,))
                    for table in ("gold", "ruled_out", "passages", "documents"):
                        conn.execute(f"DELETE FROM {table} WHERE document_id = ?", (document_id,))
                # A question survives only while every part of its answer still has a source.
                conn.execute(
                    "DELETE FROM questions WHERE answerable = 1 AND status IN ('active', 'unchecked') AND "
                    "(SELECT COUNT(DISTINCT part) FROM gold WHERE gold.fact_id = questions.fact_id) "
                    "< CASE style WHEN 'two_passage' THEN 2 ELSE 1 END"
                )
                self._sweep(conn)
            removed = before - conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
        self._flush()
        return removed

    @staticmethod
    def _sweep(conn: sqlite3.Connection) -> None:
        for table in ("gold", "ruled_out"):
            conn.execute(f"DELETE FROM {table} WHERE fact_id NOT IN (SELECT fact_id FROM questions)")
        conn.execute("DELETE FROM results WHERE question_id NOT IN (SELECT id FROM questions)")

    def _flush(self) -> None:
        """Empty the write-ahead log, which can still hold text that was just deleted."""
        with self._lock:
            if not self._conn.in_transaction:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # --- runs ---

    def save_run(self, run: dict[str, Any]) -> None:
        with self.writing() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?)",
                (run["id"], run["kind"], run["status"], run["created_at"], json.dumps(run)),
            )

    def update_run(self, run_id: str, change: Callable[[dict[str, Any]], None]) -> dict[str, Any] | None:
        with self.writing():
            run = self.run(run_id)
            if run is not None:
                change(run)
                self.save_run(run)
            return run

    def run(self, run_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT status, payload FROM runs WHERE id = ?", (run_id,))
        return {**json.loads(rows[0]["payload"]), "status": rows[0]["status"]} if rows else None

    def runs(self, limit: int = 50) -> list[dict[str, Any]]:
        return [{**json.loads(r["payload"]), "status": r["status"]} for r in self._rows(
            "SELECT status, payload FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))]

    def save_result(self, run_id: str, setup_id: str, question_id: str, *, hits: Any = None, answer: str | None = None) -> None:
        with self.writing() as conn:
            conn.execute("INSERT OR IGNORE INTO results (run_id, setup_id, question_id) VALUES (?, ?, ?)",
                         (run_id, setup_id, question_id))
            if hits is not None:
                conn.execute("UPDATE results SET hits = ? WHERE run_id = ? AND setup_id = ? AND question_id = ?",
                             (json.dumps(hits), run_id, setup_id, question_id))
            if answer is not None:
                conn.execute("UPDATE results SET answer = ? WHERE run_id = ? AND setup_id = ? AND question_id = ?",
                             (answer, run_id, setup_id, question_id))

    def results(self, run_id: str, setup_id: str) -> dict[str, tuple[Any, str | None]]:
        """Question id to (positions found, how the answer came out)."""
        return {
            r["question_id"]: (json.loads(r["hits"]) if r["hits"] is not None else None, r["answer"])
            for r in self._rows(
                "SELECT question_id, hits, answer FROM results WHERE run_id = ? AND setup_id = ?", (run_id, setup_id))
        }
