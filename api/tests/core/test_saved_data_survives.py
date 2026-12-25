"""What people saved survives a damaged file, a save that is cut off, and a write that fails half-way."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config_snapshot import ConfigSnapshotStore
from app.core.documents import DocumentStore
from app.core.golden_eval import EvalRunStore, GoldenSetStore, GoldenTestCase
from app.core.persistence import SavedFileUnreachableError
from app.main import app
from app.routers import evaluation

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


@stores
def test_a_file_that_cannot_be_reached_is_not_taken_for_a_missing_one(tmp_path, kind, save, held):
    folder = tmp_path / "data"
    path = folder / "saved.json"
    save(kind(path))
    before = path.read_text()
    folder.chmod(0)
    try:
        with pytest.raises(SavedFileUnreachableError, match="nothing was changed"):
            kind(path)
    finally:
        folder.chmod(0o755)
    assert path.read_text() == before
    link = tmp_path / "link.json"
    link.symlink_to(tmp_path / "unplugged" / "saved.json")
    with pytest.raises(SavedFileUnreachableError):
        kind(link)


def test_the_app_says_that_it_could_not_save_over_an_unreadable_file(tmp_path, monkeypatch):
    path = tmp_path / "golden_sets.json"
    GoldenSetStore(path).create_set("mine", [GoldenTestCase("When is payday?")])
    before = path.read_bytes()
    monkeypatch.setattr(evaluation, "_golden_store", None)
    monkeypatch.setattr(evaluation, "GoldenSetStore", lambda: GoldenSetStore(path))
    client = TestClient(app)
    path.chmod(0)
    try:
        refused = client.post("/evaluation/golden-sets", json={"name": "new", "cases": [{"question": "Who pays?"}]})
    finally:
        path.chmod(0o600)
    assert refused.status_code == 503
    assert "golden_sets.json can't be read right now, so nothing was changed or saved" in refused.json()["detail"]
    assert path.read_bytes() == before
    # Once it can be read again, the save works and the old set is still there.
    assert client.post("/evaluation/golden-sets", json={"name": "new", "cases": [{"question": "Who pays?"}]}).status_code == 200
    assert set(GoldenSetStore(path)._sets) == {"mine", "new"}


@pytest.mark.parametrize("saves", [True, False])
def test_a_file_that_someone_else_moves_aside_meanwhile(tmp_path, monkeypatch, saves):
    path = tmp_path / "saved.json"
    path.write_text("{bad")
    real, done = json.loads, []

    def loads(text):
        if not done:
            done.append(1)
            other = GoldenSetStore(path)
            if saves:
                other.create_set("fresh", [GoldenTestCase("When is payday?")])
        return real(text)

    monkeypatch.setattr(json, "loads", loads)
    assert set(GoldenSetStore(path)._sets) == ({"fresh"} if saves else set())
    assert len(list(tmp_path.glob("saved.corrupt.*"))) == 1


@pytest.fixture
def store(tmp_path):
    store = DocumentStore(tmp_path / "documents.db")
    yield store
    store.close()


def fail_on(store: DocumentStore, table: str) -> None:
    event = "UPDATE" if table == "meta" else "DELETE"
    store._conn.execute(
        f"CREATE TEMP TRIGGER fails BEFORE {event} ON {table} BEGIN SELECT RAISE(ABORT, 'the disk says no'); END"
    )
    store._conn.commit()


@pytest.mark.parametrize(("action", "table"), [
    (lambda store, doc: store.delete(doc.id), "document_pdfs"),
    (lambda store, doc: store.clear(), "document_pdfs"),
    (lambda store, doc: store.add("Rules", "New text.", on_duplicate="replace"), "document_pdfs"),
    (lambda store, doc: store.add("Rules", "New text.", on_duplicate="replace"), "meta"),
    (lambda store, doc: store.add("Third", "New text."), "meta"),
], ids=["delete", "clear", "replace", "replace, the note for other readers", "add, the note for other readers"])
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
