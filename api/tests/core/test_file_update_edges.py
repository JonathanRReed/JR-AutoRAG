"""Queries, document status and SQLite maintenance during single-file edits."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_adding_files import found, make, one_moment, own_cache  # noqa: F401

from app.core.documents import Document, DocumentStore
from app.core.ingest import IngestPipeline

BINARY = {"retrieval_mode": "binary"}


def binary_index(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    docs = [store.add(title=f"Quay {i}", text=f"Crane {i} stands here.") for i in range(4)]
    engine = make(store)
    engine._bq_enabled = True
    engine._bq_config.fallback_enabled = False
    engine._embedder.encode = lambda texts, **_: -np.ones((len(texts), 16), dtype=np.float32)
    engine.build()
    return engine, docs


@pytest.mark.asyncio
async def test_binary_waits_for_every_row_and_recovers(tmp_path):
    engine, docs = binary_index(tmp_path)
    broken = True

    def encode(texts, **_):
        if "The crane moved." in texts[0] and broken:
            raise RuntimeError("reading interrupted")
        return np.ones((len(texts), 16), dtype=np.float32)

    engine._embedder.encode = encode
    pipeline = IngestPipeline(engine._docs, engine, data_dir=tmp_path)
    pipeline.ingest_text(docs[0].title, "The crane moved.", sync=True, on_duplicate="replace")
    assert engine._missing() == [0] and not engine._embeddings[0].any()
    assert not engine._bq_ready and not engine._bq_store.count()

    # No passage contains this word. Only the three unchanged files have vectors.
    hits = await engine.query("zebra", routing_params=BINARY)
    assert {hit.source_document_id for hit in hits} == {doc.id for doc in docs[1:]}
    assert all(hit.retrieval_method == "dense" for hit in hits)
    debug = engine.get_last_bq_debug()
    assert debug["fallback_triggered"] and debug["mode"] == "binary->float32"
    assert not await engine.query("zebra", document_ids=[docs[0].id], routing_params=BINARY)

    weights = {"dense_weight": 0.75, "sparse_weight": 0.25}
    ordinary = await engine.query("moved", routing_params=weights)
    fallback = await engine.query("moved", routing_params={**BINARY, **weights})
    assert fallback[0].chunk_text == "The crane moved."
    assert [(h.chunk_id, h.score) for h in fallback] == [(h.chunk_id, h.score) for h in ordinary]

    broken = False
    engine.finish_vectors()
    assert engine._bq_ready and not engine._missing()
    hit = (await engine.query("zebra", top_k=1, routing_params=BINARY))[0]
    assert hit.retrieval_method == "binary" and hit.chunk_text == "The crane moved."


@pytest.mark.asyncio
async def test_binary_fallback_reports_keyword_search_without_a_model(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add(title="Tram", text="The tram stops here.")
    engine = make(store, vectors=False)
    engine._bq_enabled = True
    engine.build()
    hits = await engine.query("tram", routing_params=BINARY)
    assert hits[0].source_document_id == doc.id
    assert engine.get_last_bq_debug()["mode"] == "binary->keywords"


@pytest.mark.parametrize("action", ["disable", "default", "delete", "replace"])
def test_binary_store_is_empty_while_disabled(tmp_path, action):
    engine, docs = binary_index(tmp_path)
    store = engine._bq_store
    if action in ("disable", "default"):
        if action == "default":
            from app.core.bq_retrieval import RetrievalModeV2

            engine._bq_config.default_mode = RetrievalModeV2.BINARY
        engine.set_bq_config(engine._bq_config, enabled=False)
    else:
        engine._bq_enabled = False
        if action == "delete":
            engine._docs.delete(docs[0].id)
            engine.build(vectors=False)
        else:
            new = Document(docs[0].id, "Quay 0", "The tram arrived.", {})
            engine._docs.upsert(new)
            engine.index_documents([new], vectors=False)
    assert not store.count() and not engine._bq_ready
    engine.set_bq_config(engine._bq_config, enabled=True)
    if engine._missing():
        assert not engine._bq_ready
        engine.finish_vectors()
    assert engine._bq_ready and engine._bq_store.count() == len(engine._chunks)


def test_binary_fills_the_requested_places_after_a_change(tmp_path):
    engine, _ = binary_index(tmp_path)

    def ask():
        return asyncio.run(engine.query("crane", top_k=2, routing_params=BINARY))

    first = ask()[0]
    engine._docs.upsert(Document(first.source_document_id, first.document.title, "Updated.", {}))
    hits = ask()
    assert len(hits) == 2 and all(hit.source_document_id != first.source_document_id for hit in hits)


def test_async_replacement_allows_other_questions_during_encoding(tmp_path):
    engine, docs = binary_index(tmp_path)
    pipeline = IngestPipeline(engine._docs, engine, data_dir=tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = engine._embedder.encode

    def encode(texts, **kwargs):
        if "moved" in texts[0]:
            entered.set()
            assert release.wait(10)
        return original(texts, **kwargs)

    engine._embedder.encode = encode
    with ThreadPoolExecutor(max_workers=2) as workers:
        upload = workers.submit(pipeline.ingest_text, docs[0].title, "The crane moved.", on_duplicate="replace")
        try:
            assert entered.wait(5)
            query = workers.submit(found, engine, "crane", document_ids=[docs[1].id], routing_params=BINARY)
            assert query.result(timeout=2)[0][2] == docs[1].text
            assert upload.result(timeout=2).document_id == docs[0].id
        finally:
            release.set()
    from app.core.ingest import _INDEX_EXECUTOR

    _INDEX_EXECUTOR.submit(int).result(5)
    assert engine.has_vectors(docs[0].id)


@pytest.mark.parametrize("edit", ["status", "replace", "delete"])
def test_recency_uses_the_current_metadata(tmp_path, edit):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, vectors=False, recency_weight=1.0)
    for i in range(2):
        newer = store.add(title=f"North {i}", text="North harbour.")
        store.update_metadata_fields(newer.id, {"published_at": "2000-01-01"})
    other = store.add(title="Other", text="A distant place.")
    engine.build()
    store.update_metadata_fields(newer.id, {"published_at": "2099-01-01"})
    if edit == "delete":
        store.delete(other.id)
        engine.build(vectors=False)
    elif edit == "replace":
        store.add(title=other.title, text="A second place.", on_duplicate="replace")
        engine.index_documents([store.get(other.id)], vectors=False)
    fresh = make(store, vectors=False, recency_weight=1.0)
    fresh.build()
    assert found(engine, "north") == found(fresh, "north")


@pytest.mark.parametrize("operation", ["replace", "upsert", "delete", "retention", "clear"])
def test_committed_changes_are_visible_with_an_open_cursor(tmp_path, operation):
    store = DocumentStore(tmp_path / "docs.db")
    old = store.add(title="Old", text="Crane")
    store.add(title="Next", text="Tram")
    cursor = store._conn.execute("SELECT id FROM documents")
    cursor.fetchone()
    try:
        if operation == "replace":
            store.add(title=old.title, text="Boat", on_duplicate="replace")
        elif operation == "upsert":
            store.upsert(Document(old.id, old.title, "Boat", {}))
        elif operation == "delete":
            store.delete(old.id)
        elif operation == "retention":
            assert store.delete_if_stored_before(old.id, time.time() + 60)
        else:
            store.clear()
        assert store.get(old.id).text == "Boat" if operation in ("upsert", "replace") else store.get(old.id) is None
    finally:
        cursor.close()
        store.close()


def test_a_busy_checkpoint_retries_after_the_reader_finishes(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    old = store.add(title="Old", text="Crane")
    with sqlite3.connect(store._path) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM documents").fetchall()
        store._conn.execute("PRAGMA busy_timeout=2000")
        start = time.monotonic()
        store.delete(old.id)
        assert time.monotonic() - start < 1
        assert store.get(old.id) is None
    wal = tmp_path / "docs.db-wal"
    until = time.monotonic() + 5
    while wal.exists() and wal.stat().st_size:
        assert time.monotonic() < until
        time.sleep(0.02)
    reader.close()
    store.close()


def test_a_failed_removal_still_visits_the_other_snapshots(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add(title="Old", text="Crane")
    visits = []

    def fail(_):
        raise OSError("busy")

    store.register_index("first", fail)
    store.register_index("second", visits.append)
    with pytest.raises(OSError):
        store.delete(doc.id)
    assert visits == ["default"]
    assert store.get(doc.id) == doc and not store._conn.in_transaction


def test_a_blank_file_can_gain_and_lose_passages(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    other = store.add(title="Boat", text="A boat sails.")
    doc = store.add(title="Tram", text=" ")
    engine = make(store)
    engine.build()
    for text in ("The tram stops.", " "):
        new = store.add(title=doc.title, text=text, on_duplicate="replace")
        engine.index_documents([new], vectors=False)
        assert engine.has_document(doc.id) and engine.has_document(other.id)
        assert engine.has_vectors(doc.id) == (not text.strip())
    store.delete(doc.id)
    engine.build(vectors=False)
    assert engine.has_vectors(other.id) and not engine.has_document(doc.id)


def test_one_failed_unlink_does_not_leave_a_loadable_partial_snapshot(tmp_path, monkeypatch):
    from pathlib import Path

    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add(title="Old", text="The crane stands on the quay.")
    folder = tmp_path / "indexes"
    engine = make(store, folder)
    engine.build()
    original = Path.unlink

    def remove(path, **options):
        if path.name == "default_embeddings.npy":
            raise OSError("unavailable")
        original(path, **options)

    monkeypatch.setattr(Path, "unlink", remove)
    with pytest.raises(OSError):
        store.delete(doc.id)
    assert store.get(doc.id) == doc
    assert {p.name for p in folder.iterdir()} == {"default_embeddings.npy"}


def test_word_publication_does_not_pause_an_unrelated_question(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path / "docs.db")
    keep = store.add(title="Market", text="The tram stops at the market.")
    store.add(title="Quay", text="The crane stands on the quay.")
    engine = make(store, vectors=False)
    engine.build()
    pipeline = IngestPipeline(store, engine, data_dir=tmp_path)
    entered, release = threading.Event(), threading.Event()

    def pause(*args):
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(pipeline, "_persist_langextract_artifact", pause)
    with ThreadPoolExecutor(max_workers=2) as workers:
        upload = workers.submit(pipeline.ingest_text, "Quay", "The crane moved.", on_duplicate="replace", sync=True)
        try:
            assert entered.wait(5)
            query = workers.submit(found, engine, "market", document_ids=[keep.id])
            assert query.result(timeout=2)[0][2] == keep.text
        finally:
            release.set()
        upload.result(5)
