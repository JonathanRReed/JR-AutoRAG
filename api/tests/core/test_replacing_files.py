"""A changed file updates its own postings and leaves every other passage in order."""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_adding_files import assert_like_a_full_build, found, make, one_moment, own_cache, write  # noqa: F401

from app.core.documents import Document, DocumentStore
from app.core.passages import searched_text
from app.core.postings import WordIndex


@pytest.mark.parametrize("delete", [False, True])
@pytest.mark.parametrize("vectors", [False, True])
def test_one_change_keeps_the_other_passages(tmp_path, monkeypatch, delete, vectors):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, tmp_path / "indexes", vectors, raptor=True)
    old = store.add(title="Quay", text="## Zebracode\n\nThe crane stands on the quay.")
    other = store.add(title="Market", text="The other crane stands beside the market.")
    engine.build()
    index, tree = engine._bm25, engine._trees[other.id]
    if vectors:
        engine._embedder.read.clear()
    monkeypatch.setattr(engine, "save_index", lambda *args: pytest.fail("saved every passage"))
    if delete:
        store.delete(old.id)
        engine.build(vectors=False)
    else:
        new = Document(old.id, "Bridge", "Storm on the river. " * 30, {})
        store.upsert(new)
        engine.index_documents([new], vectors=False)
        engine.finish_vectors()
    assert engine._bm25 is index and engine._trees[other.id] is tree
    assert index.get("zebracode") is None
    assert "zebracode" not in engine._heading_term_chunk_indices
    assert "Zebracode" not in repr(engine._digests)
    assert all(b"Zebracode" not in path.read_bytes() for path in (tmp_path / "indexes").iterdir())
    if vectors:
        assert all("market" not in text for text in engine._embedder.read)
    assert_like_a_full_build(engine, store, raptor=True)


def test_postings_follow_passages_through_changes():
    rng = random.Random(42)
    passages = [write(rng).split() for _ in range(20)]
    index = WordIndex(passages)
    for _ in range(80):
        start = rng.randrange(len(passages) + 1)
        end = min(len(passages), start + rng.randrange(5))
        new = [write(rng).split() for _ in range(rng.randrange(5))]
        index.replace(start, passages[start:end], new)
        passages[start:end] = new
        fresh = WordIndex(passages)
        assert index.terms() == fresh.terms()
        assert index.average_length == fresh.average_length
        assert np.array_equal(index.lengths, fresh.lengths)
        for term in fresh.terms():
            assert index.weight(term) == fresh.weight(term)
            assert np.array_equal(index.get(term), fresh.get(term))


def test_changes_from_several_threads_match_a_restart(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, tmp_path / "indexes", raptor=True)
    store.add(title="Anchor", text="The harbour crane stands on the quay.")
    engine.build()

    def change(seed):
        rng = random.Random(seed)
        for i in range(8):
            name = f"File {seed} {i}"
            doc = store.add(title=name, text=write(rng))
            engine.index_documents([doc], vectors=False)
            if rng.randrange(2):
                store.delete(doc.id)
                engine.build(vectors=False)
            else:
                new = Document(doc.id, name, write(rng), {})
                store.upsert(new)
                engine.index_documents([new], vectors=False)
            assert found(engine, "harbour crane quay")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(change, range(3)))
    engine.finish_vectors()
    assert_like_a_full_build(engine, store, raptor=True)
    assert np.array_equal(engine._embeddings, engine._embedder.encode([searched_text(c) for _, c in engine._chunks]))
    engine.close()
    again = make(store, tmp_path / "indexes", raptor=True)
    assert again.load_index()
    assert_like_a_full_build(again, store, raptor=True)


@pytest.mark.parametrize("delete", [False, True])
def test_stop_between_storing_and_indexing(tmp_path, delete):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, tmp_path / "indexes")
    old = store.add(title="Old", text="## Zebracode\n\nThe crane stands on the quay.")
    store.add(title="Keep", text="The market opens at noon.")
    engine.build()
    if delete:
        store.delete(old.id)
    else:
        store.add(title=old.title, text="The tram stops here.", on_duplicate="replace")
    # Stop before the next call to build or index_documents.
    assert not [p.name for p in tmp_path.rglob("*") if p.is_file() and b"Zebracode" in p.read_bytes()]
    again = make(store, tmp_path / "indexes")
    assert not again.load_index()
    again.build()
    assert all("market" not in text for text in again._embedder.read)
    assert_like_a_full_build(again, store)


def test_binary_ties_follow_file_order(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store)
    engine._bq_enabled = True
    engine._embedder.encode = lambda texts, **_: np.ones((len(texts), 16), dtype=np.float32)
    docs = [store.add(title=f"File {i}", text=f"Quay crane {i}.") for i in range(6)]
    engine.build()
    new = Document(docs[0].id, "File 0", "Quay crane moved.", {})
    store.upsert(new)
    engine.index_documents([new])
    store.delete(docs[2].id)
    engine.build(vectors=False)
    fresh = make(store)
    fresh._bq_enabled = True
    fresh._embedder = engine._embedder
    fresh.build()
    for mode in ("binary", "binary_hybrid"):
        options = {"retrieval_mode": mode}
        assert found(engine, "quay crane", routing_params=options) == found(fresh, "quay crane", routing_params=options)


def test_async_replacement_retires_old_text_before_returning(tmp_path, monkeypatch):
    from app.core import ingest

    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store)
    pipeline = ingest.IngestPipeline(store, engine, data_dir=tmp_path)
    old = pipeline.ingest_text("File", "The market opens at noon.", sync=True)
    monkeypatch.setattr(ingest._INDEX_EXECUTOR, "submit", lambda *_: None)
    monkeypatch.setattr(pipeline, "read_soon", lambda: None)
    pipeline.ingest_text("File", "The quay opens at noon.", on_duplicate="replace")
    assert [chunk.text for _, chunk in engine.get_chunk_records()] == ["The quay opens at noon."]
    assert pipeline.unread() == [old.document_id]
    store.delete(old.document_id)
    pipeline.remove_document_artifacts(old.document_id)
    assert not pipeline.unread()


def test_an_outdated_hit_does_not_hide_another_file(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, vectors=False)
    old = store.add(title="Old", text="The harbour crane stands on the quay.")
    keep = store.add(title="Keep", text="The harbour crane is being repaired.")
    engine.build()
    store.upsert(Document(old.id, old.title, "The ship sails tomorrow.", {}))
    assert [hit[2] for hit in found(engine, "harbour crane")] == [keep.text]


def test_a_question_keeps_its_vector_snapshot_while_the_reader_finishes(tmp_path, monkeypatch):
    from app.core import hybrid_retrieval

    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_QUESTIONS", 0)
    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_SECOND_TRY", 0)
    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store)
    engine.index_documents([store.add(title="First", text="The harbour crane stands on the quay.")])
    engine.index_documents([store.add(title="Second", text="The market opens at noon.")], vectors=False)
    before = engine._embeddings
    assert not before[-1].any()
    engine._questions += 1
    try:
        engine.finish_vectors()
    finally:
        engine._questions -= 1
    assert engine._embeddings[-1].any() and not before[-1].any()


def test_filling_vectors_only_refreshes_passages_if_they_changed(tmp_path, monkeypatch):
    from app.core.ingest import IngestPipeline

    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store)
    calls = []
    pipeline = IngestPipeline(store, engine, data_dir=tmp_path, on_index_updated=lambda: calls.append(len(engine._missing())))
    result = pipeline.ingest_text("Tram", "The tram stops at noon.", sync=True)
    assert engine.has_vectors(result.document_id)
    assert calls == [1]

    # A newly loaded model may need to cut the passages again.
    monkeypatch.setattr(engine, "finish_vectors", lambda on_read: engine.build() or True)
    pipeline.ingest_text("Boat", "The boat sails at dawn.", sync=True)
    assert calls == [1, 1, 0]


@pytest.mark.parametrize("mode", ["words", "vectors", "binary"])
@pytest.mark.parametrize("delete", [False, True])
def test_trial_started_during_edit_keeps_its_passage_numbers(tmp_path, monkeypatch, mode, delete):
    import threading

    from app.core.autotune.setups import live_view

    store = DocumentStore(tmp_path / "docs.db")
    engine = make(store, vectors=mode != "words", raptor=True)
    engine._bq_enabled = mode == "binary"
    old = store.add(title="First", text="Mango grows near water.")
    pear = store.add(title="Second", text="Pear stands alone.")
    for i in range(3):
        store.add(title=f"File {i}", text=f"The tram stops at station {i}.")
    engine.build()
    if engine._embedder:
        engine._embedder.read.clear()
    entered, release = threading.Event(), threading.Event()
    original = engine._no_questions

    def pause(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    def edit():
        if delete:
            store.delete(old.id)
            engine.build(vectors=False)
        else:
            new = store.add(title=old.title, text="Mango grows near water. " * 50, on_duplicate="replace")
            engine.index_documents([new])

    monkeypatch.setattr(engine, "_no_questions", pause)
    options = {"document_ids": [pear.id]}
    with ThreadPoolExecutor(max_workers=1) as pool:
        editing = pool.submit(edit)
        try:
            assert entered.wait(5)
            trial = live_view(engine, engine._config, None)
            before = found(trial, "pear", **options)
            assert before[0][2] == pear.text
            if engine._embedder:
                engine._embedder.read.clear()
        finally:
            release.set()
        editing.result(10)

    if engine._embedder:
        assert not engine._embedder.read
    assert trial._bm25.get("pear")[0].tolist() == [1]
    assert found(trial, "pear", **options) == before
    assert found(engine, "pear", **options)[0][2] == pear.text
    assert len(trial.get_chunk_records()) == 5
    if mode == "binary":
        assert trial._bq_store.count() == 5
        for index in (trial, engine):
            assert found(index, "pear", routing_params={"retrieval_mode": "binary"}, **options)[0][2] == pear.text
    assert_like_a_full_build(engine, store, raptor=True)


@pytest.mark.parametrize("mode", ["words", "vectors", "binary"])
def test_random_edits_with_trials_match_a_reopened_library(tmp_path, mode):
    from app.core.autotune.setups import live_view

    def build(store):
        index = make(store, vectors=mode != "words", raptor=True)
        index._bq_enabled = mode == "binary"
        index.build()
        return index

    rng = random.Random(834991)
    store = DocumentStore(tmp_path / "docs.db")
    for i in range(6):
        store.add(title=f"File {i}", text=write(rng))
    engine = build(store)
    edits = ["add", "replace", "replace", "delete"] * 5
    rng.shuffle(edits)
    for i, edit in enumerate(edits):
        trial = live_view(engine, engine._config, None)
        previous = trial._bm25.terms()
        if engine._embedder:
            engine._embedder.read.clear()
        old = rng.choice(store.list())
        changed_id = None
        if edit == "delete":
            store.delete(old.id)
            engine.build(vectors=False)
        else:
            title = old.title if edit == "replace" else f"Added {i}"
            doc = store.add(title=title, text=write(rng), on_duplicate="replace")
            changed_id = doc.id
            engine.index_documents([doc], vectors=False)
        engine.finish_vectors()
        if engine._embedder:
            expected = {searched_text(c) for key, c in engine._chunks if key == changed_id}
            assert set(engine._embedder.read) <= expected
        assert trial._bm25.terms() == previous

        reopened = DocumentStore(store._path)
        try:
            fresh = build(reopened)
            assert engine.get_chunk_records() == fresh.get_chunk_records()
            assert engine._bm25.terms() == fresh._bm25.terms()
            assert np.array_equal(engine._embeddings, fresh._embeddings)
            scope = [d.id for d in reopened.list()[::2]] if i % 2 else None
            modes = ("binary", "binary_hybrid") if mode == "binary" else ("float32",)
            for search in modes:
                options = {"routing_params": {"retrieval_mode": search}, "document_ids": scope}
                assert found(engine, "harbour crane", **options) == found(fresh, "harbour crane", **options)
        finally:
            reopened.close()
