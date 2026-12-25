"""What people saved survives a damaged file, a save that is cut off, and a write that fails half-way."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from app.core.config_snapshot import ConfigSnapshotStore
from app.core.documents import DocumentStore
from app.core.golden_eval import EvalRunStore, GoldenSetStore, GoldenTestCase

STORES = [
    (GoldenSetStore, lambda store: store.create_set("new", [GoldenTestCase("When is payday?")]), lambda store: store._sets),
    (EvalRunStore, lambda store: store._runs.update(new={"run_id": "new"}) or store._save(), lambda store: store._runs),
    (ConfigSnapshotStore, lambda store: store._snapshots.update(new={}) or store._save(), lambda store: store._snapshots),
]
stores = pytest.mark.parametrize(("kind", "save", "held"), STORES, ids=["golden sets", "runs", "snapshots"])


@stores
@pytest.mark.parametrize("damaged", ['{"mine": [{"question": "Who pays?"', "", "[1, 2]", '{"mine": 7}', "\ufeff{}", "null"])
def test_a_damaged_file_is_moved_aside_and_not_written_over(tmp_path, kind, save, held, damaged):
    path = tmp_path / "saved.json"
    path.write_text(damaged, encoding="utf-8")
    store = kind(path)
    save(store)
    assert set(held(store)) == {"new"}
    assert set(json.loads(path.read_text())) == {"new"}
    aside, = tmp_path.glob("saved.corrupt.*.json")
    assert aside.read_text(encoding="utf-8") == damaged


@stores
def test_a_save_that_is_cut_off_leaves_the_old_file(tmp_path, monkeypatch, kind, save, held):
    path = tmp_path / "saved.json"
    save(kind(path))
    before = path.read_text()

    def cut_off(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", cut_off)
    with pytest.raises(OSError, match="disk full"):
        save(kind(path))
    assert path.read_text() == before
    assert [file.name for file in tmp_path.iterdir() if file.is_file()] == ["saved.json"]


@pytest.fixture
def store(tmp_path):
    store = DocumentStore(tmp_path / "documents.db")
    yield store
    store.close()


def fail_on(store: DocumentStore, table: str) -> None:
    store._conn.execute(
        f"CREATE TEMP TRIGGER fails BEFORE DELETE ON {table} BEGIN SELECT RAISE(ABORT, 'the disk says no'); END"
    )
    store._conn.commit()


@pytest.mark.parametrize(("action", "table"), [
    (lambda store, doc: store.delete(doc.id), "document_pdfs"),
    (lambda store, doc: store.clear(), "document_pdfs"),
    (lambda store, doc: store.add("Rules", "New text.", on_duplicate="replace"), "document_pdfs"),
], ids=["delete", "clear", "replace"])
def test_a_write_that_fails_half_way_changes_nothing_and_locks_nobody_out(tmp_path: Path, store, action, table):
    doc = store.add("Rules", "Old text.", original_pdf=b"%PDF-1.4 old")
    fail_on(store, table)
    with pytest.raises(sqlite3.DatabaseError, match="the disk says no"):
        action(store, doc)
    assert store._conn.in_transaction is False
    assert store.get(doc.id).text == "Old text."
    assert store.get_original_pdf(doc.id, "Old text.") == b"%PDF-1.4 old"

    # Someone else can write at once, and this store sees it.
    other = DocumentStore(tmp_path / "documents.db")
    try:
        other._conn.execute("PRAGMA busy_timeout = 0")
        other.add("Second", "Another text.")
    finally:
        other.close()
    assert {row["text"] for row in store._conn.execute("SELECT text FROM documents")} == {"Old text.", "Another text."}
