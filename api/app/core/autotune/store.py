"""The exam on disk: questions, the exact words that answer them, and past results.

A question is tied to a document id and quoted words, never to a chunk or a
position: those change whenever the text is cut or stored another way.

Quotes, questions and answers come from the user's documents, so they live and
die with them: deleting a document deletes every question written from it.
Runs hold ids, positions and numbers, never text.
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

from .spans import Span

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY, content_sha256 TEXT NOT NULL, trust TEXT NOT NULL, side TEXT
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
    fact_id TEXT NOT NULL, part INTEGER NOT NULL, document_id TEXT NOT NULL, quote TEXT NOT NULL,
    found_by TEXT NOT NULL, PRIMARY KEY (fact_id, part, document_id, quote)
);
CREATE TABLE IF NOT EXISTS ruled_out (
    fact_id TEXT NOT NULL, document_id TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    found_by TEXT NOT NULL, PRIMARY KEY (fact_id, document_id, start, end)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL, setup_id TEXT NOT NULL, question_id TEXT NOT NULL, hits TEXT NOT NULL,
    PRIMARY KEY (run_id, setup_id, question_id)
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class Gold:
    """Words in a document that answer a question, or one part of it."""

    part: int
    document_id: str
    quote: str
    found_by: str = "writer"
    # Where the words stand in the text as it is now. Looked up for each run and never stored.
    spans: tuple[Span, ...] = field(default=(), compare=False)


@dataclass
class Question:
    text: str
    style: str  # keyword, natural, reworded, two_passage, unanswerable
    answer: str
    fact_id: str
    split: str  # practice, sealed
    answerable: bool = True
    source: str = "machine"  # machine, approved, user
    status: str = "active"  # active, needs_checking, dropped, retired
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
    # Questions deleted with their document, and set aside because their words are gone.
    deleted: int = 0
    set_aside: int = 0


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

    @staticmethod
    def saved_count(path: Path) -> int:
        """Read only the count, without starting or updating the other exam."""
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            return conn.execute("SELECT count(*) FROM questions WHERE status IN ('active', 'needs_checking')").fetchone()[0]
        finally:
            conn.close()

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
                    Gold(g["part"], g["document_id"], g["quote"], g["found_by"])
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

    def save(self, questions: Iterable[Question], written_from: dict[str, Any] | None = None) -> int:
        """Insert or replace questions, and add their gold spans to what is known.

        A question whose document was deleted while it was being written is
        not saved: a delete must not be undone by work in progress. Nor is one
        whose document has other text by now than the ``written_from`` source.
        """
        saved, sources = 0, written_from or {}
        with self.writing() as conn:
            stored = {r["document_id"]: r["content_sha256"] for r in conn.execute("SELECT * FROM documents")}
            for q in questions:
                if any(d not in stored or (d in sources and stored[d] != sources[d].digest) for d in q.documents):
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
                "INSERT OR IGNORE INTO gold SELECT ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM documents "
                "WHERE document_id = ?) AND EXISTS (SELECT 1 FROM questions WHERE fact_id = ?)",
                [(fact_id, g.part, g.document_id, g.quote, g.found_by, g.document_id, fact_id) for g in gold],
            )

    def drop_gold(self, fact_id: str, gold: Gold) -> None:
        with self.writing() as conn:
            conn.execute("DELETE FROM gold WHERE fact_id = ? AND part = ? AND document_id = ? AND quote = ?",
                         (fact_id, gold.part, gold.document_id, gold.quote))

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

    def unheard_passages(self) -> dict[tuple[str, int, int], str]:
        """Waiting passages that have gone without a usable reply, and why."""
        return {tuple(r[:3]): r[3] for r in self._rows(
            "SELECT document_id, start, end, reason FROM passages WHERE status = 'waiting' AND reason != ''")}

    def heard_passages(self, no_reply: str) -> list[tuple[str, int, int]]:
        """Passages the model has replied about, those that gave a question first."""
        return [tuple(r) for r in self._rows(
            "SELECT document_id, start, end FROM passages WHERE status = 'written' "
            "OR (status = 'dropped' AND reason != ?) ORDER BY status DESC, position", (no_reply,))]

    def forget_plans(self) -> None:
        """Drop the passages nobody has tried yet, so that the next plan is drawn from every document."""
        with self.writing() as conn:
            conn.execute("DELETE FROM passages WHERE status = 'waiting' AND reason = ''")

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

    def sides(self) -> dict[str, str | None]:
        return {r["document_id"]: r["side"] for r in self._rows("SELECT document_id, side FROM documents")}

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

    def follow(
        self, digests: dict[str, str], busy: Iterable[str] = (), trust: dict[str, str] | None = None
    ) -> Changes:
        """Move the exam to the documents as they are now.

        ``digests`` maps each usable document id to the hash of its text. A
        document that is not in it was deleted, or is withheld, and goes the
        same way. ``busy`` documents are still being processed and wait.
        When a document's trust was taken away, everything written from it goes
        too, and it starts again as a new one.
        """
        trust = trust or {}

        def withdrawn(row: sqlite3.Row) -> bool:
            # New text always loses its trust. That is a replacement, not a decision about the document.
            same_text = row["content_sha256"] == digests[row["document_id"]]
            return same_text and row["trust"] == "verified" != trust.get(row["document_id"], "")

        changes = Changes()
        with self.writing() as conn:
            waiting = set(busy)
            known = {r["document_id"]: r for r in conn.execute("SELECT * FROM documents")}
            changes.removed = [d for d, r in known.items() if d not in waiting and (d not in digests or withdrawn(r))]
            if changes.removed:
                changes.deleted = self.forget(changes.removed)
            for document_id, digest in digests.items():
                now = (digest, trust.get(document_id, ""))
                if document_id not in known or document_id in changes.removed:
                    changes.added.append(document_id)
                    conn.execute("INSERT INTO documents VALUES (?, ?, ?, NULL)", (document_id, *now))
                    continue
                conn.execute("UPDATE documents SET content_sha256 = ?, trust = ? WHERE document_id = ?",
                             (*now, document_id))
                if known[document_id]["content_sha256"] != digest:
                    changes.replaced.append(document_id)
                    for table in ("passages", "ruled_out"):  # Both go by position in the old text.
                        conn.execute(f"DELETE FROM {table} WHERE document_id = ?", (document_id,))
            if changes.added or changes.replaced:
                # New text may answer what had no answer before.
                conn.execute(
                    "UPDATE questions SET status = 'needs_checking', reason = 'Your documents changed and may answer it. "
                    "It is checked at the next build or comparison.' WHERE status = 'active' AND answerable = 0")
        if changes.removed:
            self._flush()
        return changes

    def forget(self, document_ids: Iterable[str]) -> int:
        """Delete every question, quote and passage that came from these documents."""
        with self.writing() as conn:
            before = conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
            for document_id in document_ids:
                conn.execute("DELETE FROM questions WHERE origin_document_id = ?", (document_id,))
                for table in ("gold", "ruled_out", "passages", "documents"):
                    conn.execute(f"DELETE FROM {table} WHERE document_id = ?", (document_id,))
            # A question survives only while every part of its answer still has a source.
            conn.execute(
                "DELETE FROM questions WHERE answerable = 1 AND "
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

    def save_result(self, run_id: str, setup_id: str, question_id: str, hits: Any) -> None:
        with self.writing() as conn:
            conn.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?)",
                         (run_id, setup_id, question_id, json.dumps(hits)))

    def results(self, run_id: str, setup_id: str) -> dict[str, Any]:
        """Question id to the positions found."""
        return {r["question_id"]: json.loads(r["hits"]) for r in self._rows(
            "SELECT question_id, hits FROM results WHERE run_id = ? AND setup_id = ?", (run_id, setup_id))}
