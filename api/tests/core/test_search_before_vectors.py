"""A new document is found by keywords at once. The search model reads it afterwards, while search goes on."""
from __future__ import annotations

import asyncio
import random
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_answer_confidence import FakeProvider, answer_pipeline
from test_adding_files import WORDS, Vectors, assert_like_a_full_build, found, make, one_moment, own_cache, write  # noqa: F401

from app.core import hybrid_retrieval, ingest
from app.core.autotune.setups import ExamError, live_view
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import HybridRetrievalEngine
from app.core.ingest import IngestPipeline


class Model(Vectors):
    """Counts what it reads, and can be held up or broken."""

    dimensions = 16

    def __init__(self) -> None:
        super().__init__()
        self.go, self.started, self.broken = threading.Event(), threading.Event(), False
        self.go.set()

    def encode(self, texts, **options):
        if len(texts) > 1 or "?" not in texts[0]:  # Not for questions.
            self.started.set()
            assert self.go.wait(20)
            if self.broken:
                raise RuntimeError("no memory left")
        return super().encode(texts, **options)


@pytest.fixture(autouse=True)
def own_model(tmp_path, monkeypatch):
    monkeypatch.setattr(Model, "model_id", str(tmp_path))  # Vectors that another test saved are not found.


@pytest.fixture()
def store(tmp_path):
    return DocumentStore(tmp_path / "docs.db")


def engine_for(store, folder=None, cls=HybridRetrievalEngine, **config):
    engine = make(store, folder, cls=cls, **config)
    engine._embedder = Model()
    return engine


def titles(engine, question):
    return [hit.document.title for hit in asyncio.run(engine.query(question, top_k=5))]


def methods(engine, question):
    return {hit.retrieval_method for hit in asyncio.run(engine.query(question, top_k=5))}


@pytest.mark.parametrize("seed", range(6))
def test_any_mix_of_changes_ends_as_a_full_build(tmp_path, monkeypatch, store, seed):
    monkeypatch.setattr(hybrid_retrieval, "FEWEST_PASSAGES", 1)
    monkeypatch.setattr(hybrid_retrieval, "MOST_PASSAGES", 3)
    rng, engine, number = random.Random(seed), engine_for(store, tmp_path / "indexes"), 0
    for step in range(40):
        kind, docs = rng.choice(["add", "add", "row", "replace", "delete", "read", "some", "with"]), store.list()
        if kind in ("add", "row", "with") or not docs:
            added = []
            for _ in range(3 if kind == "row" else 1):
                added.append(store.add(title=f"File {number} {rng.choice(WORDS)}", text=write(rng) if rng.random() < 0.9 else " "))
                number += 1
            for doc in rng.sample(added, len(added)):
                engine.index_documents([doc], vectors=kind == "with")
        elif kind == "replace":
            old = rng.choice(docs)
            store.upsert(Document(old.id, old.title, write(rng), dict(old.metadata)))
            engine.index_documents([store.get(old.id)], vectors=False)
        elif kind == "delete":
            store.delete(rng.choice(docs).id)
            engine.build(vectors=False)
        elif kind == "read":
            engine.finish_vectors()
            assert_like_a_full_build(engine, store)
        elif engine._missing():  # Stopped after the first few.
            with pytest.raises(StopIteration):
                engine.finish_vectors(lambda: next(iter(())))
        with engine._index_lock:  # A row is either marked or holds a vector.
            if engine._embeddings is not None:
                empty = np.flatnonzero(~engine._embeddings.any(axis=1)).tolist()
                assert empty == list(engine._missing())
    engine.finish_vectors()
    assert_like_a_full_build(engine, store)
    engine.close()
    again = engine_for(store, tmp_path / "indexes")
    assert again.load_index() and not again._missing() and not again._embedder.read


def test_while_the_model_reads_others_go_in_and_everything_is_found(tmp_path, store):
    engine = engine_for(store, tmp_path / "indexes")
    old = store.add(title="Old", text="The crane stands on the quay.")
    engine.index_documents([old])
    assert engine._model_state("embedding_model") == "ready" and engine.has_vectors(old.id)
    engine._embedder.go.clear()
    engine._embedder.started.clear()

    tram = store.add(title="Tram", text="The tram stops beside the market.")
    engine.index_documents([tram], vectors=False)
    assert titles(engine, "Where does the tram stop?")[0] == "Tram" and not engine.has_vectors(tram.id)
    told = []
    reading = threading.Thread(target=engine.finish_vectors, args=(lambda: told.append(engine.has_vectors(tram.id)),))
    reading.start()
    assert engine._embedder.started.wait(10)

    started = time.monotonic()
    boat = store.add(title="Boat", text="The boat sails at noon.")
    engine.index_documents([boat], vectors=False)
    assert titles(engine, "When does the boat sail?")[0] == "Boat"
    assert titles(engine, "Where is the crane on the quay?")[0] == "Old"
    assert time.monotonic() - started < 5 and reading.is_alive()
    assert engine._model_state("embedding_model") == "catching_up"
    snapshot = engine.get_readiness_snapshot()
    assert (snapshot["chunk_count"], snapshot["embedding_count"]) == (3, 1)

    engine._embedder.go.set()
    reading.join(20)
    assert told[0] and engine.has_vectors(boat.id) and not engine._missing()
    assert engine._model_state("embedding_model") == "ready"
    assert_like_a_full_build(engine, store)


def test_an_unread_passage_stands_where_keywords_put_it():
    put = HybridRetrievalEngine._with_unread
    assert put([(1, 0.9), (2, 0.5)], [(7, 3.0), (1, 2.0), (8, 1.0)], {7, 8}) == [(7, 0.9), (1, 0.9), (8, 0.5)]
    assert put([(1, 0.9)], [(1, 3.0), (7, 2.0), (2, 1.0)], {7}) == [(1, 0.9), (7, 0.9)]
    assert put([(1, 0.9)], [(1, 3.0)], {7}) == [(1, 0.9)]


def test_the_first_document_is_found_without_waiting_for_the_model(store):
    engine = engine_for(store)
    engine._embedder.go.clear()
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")], vectors=False)
    assert titles(engine, "Where does the tram stop?") == ["Tram"]
    assert engine._model_state("embedding_model") == "indexing"


def test_a_document_deleted_or_replaced_while_it_waits_is_not_read(tmp_path, monkeypatch, store):
    monkeypatch.setattr(hybrid_retrieval, "FEWEST_PASSAGES", 1)
    engine = engine_for(store, tmp_path / "indexes")
    docs = [store.add(title=f"File {n}", text=f"Quay {n} has a crane.") for n in range(3)]
    for doc in docs:
        engine.index_documents([doc], vectors=False)
    store.delete(docs[0].id)
    store.upsert(Document(docs[1].id, "File 1", "Quay 1 has a tram.", {}))
    engine.build(vectors=False)
    assert not engine._embedder.read
    engine.finish_vectors()
    read = " ".join(engine._embedder.read)
    assert "Quay 0" not in read and "Quay 1 has a crane" not in read and "Quay 1 has a tram" in read
    assert_like_a_full_build(engine, store)


def test_a_document_deleted_while_it_is_being_read_leaves_nothing(tmp_path, store):
    engine = engine_for(store, tmp_path / "indexes")
    keep, gone = (store.add(title=t, text=x) for t, x in (("Keep", "The crane stands."), ("Gone", "The tram stops.")))
    engine.index_documents([keep], vectors=False)
    engine.index_documents([gone], vectors=False)
    engine._embedder.go.clear()
    reading = threading.Thread(target=engine.finish_vectors)
    reading.start()
    assert engine._embedder.started.wait(10)
    store.delete(gone.id)
    engine.build(vectors=False)
    engine._embedder.go.set()
    reading.join(20)
    engine.finish_vectors()
    assert [doc_id for doc_id, _ in engine._chunks] == [keep.id] and engine.has_vectors(keep.id) and not engine.has_vectors(gone.id)
    assert_like_a_full_build(engine, store)


def test_a_delete_while_much_waits_does_not_stop_search(tmp_path, store):
    engine = engine_for(store, tmp_path / "indexes")
    old = [store.add(title=f"Old {n}", text=f"Quay {n} has a crane.") for n in range(3)]
    engine.build()
    engine._embedder.read.clear()
    engine._embedder.go.clear()  # From here on, reading would take for ever.
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")], vectors=False)
    store.delete(old[0].id)
    engine.build(vectors=False)
    assert titles(engine, "Where does the tram stop?")[0] == "Tram"
    assert "hybrid" in methods(engine, "Which quay has a crane?")
    assert engine.has_vectors(old[1].id) and engine._model_state("embedding_model") == "catching_up"


def test_a_model_that_fails_is_reported_and_asked_again_for_the_next_document(tmp_path, store):
    engine = engine_for(store, tmp_path / "indexes")
    engine._embedder.broken = True
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")], vectors=False)
    with pytest.raises(RuntimeError):
        engine.finish_vectors()
    assert engine._model_state("embedding_model") == "no_vectors" and titles(engine, "Where does the tram stop?") == ["Tram"]
    engine._embedder.broken = False
    engine.index_documents([store.add(title="Boat", text="The boat sails at noon.")], vectors=False)
    engine.finish_vectors()
    assert engine._model_state("embedding_model") == "ready"
    assert_like_a_full_build(engine, store)


def test_an_answer_found_by_keywords_only_is_not_reused_after_the_model_has_read(store):
    engine = engine_for(store)
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")], vectors=False)
    before = engine.get_corpus_version()
    engine.finish_vectors()
    assert engine.get_corpus_version() != before


def test_closing_ends_the_reading(tmp_path, monkeypatch, store):
    monkeypatch.setattr(hybrid_retrieval, "MOST_PASSAGES", 1)
    engine = engine_for(store, tmp_path / "indexes")
    for n in range(80):
        engine.index_documents([store.add(title=f"File {n}", text=f"Quay {n} has a crane.")], vectors=False)
    reading = threading.Thread(target=engine.finish_vectors, args=(engine._closed.set,))
    reading.start()
    reading.join(20)
    assert not reading.is_alive() and engine._missing()


def test_a_trial_waits_until_every_document_is_read(store):
    engine = engine_for(store)
    engine.index_documents([store.add(title="Old", text="The crane stands on the quay.")])
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")], vectors=False)
    with pytest.raises(ExamError):
        live_view(engine, engine._config, None)
    engine.finish_vectors()
    view = live_view(engine, engine._config, None)
    rows, before = view._embeddings, view._embeddings.copy()
    engine.index_documents([store.add(title="Boat", text="The boat sails at noon.")], vectors=False)
    engine.finish_vectors()
    assert (rows == before).all() and len(view._embeddings) == 2


def test_binary_search_keeps_its_own_way(store):
    from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine

    engine = engine_for(store, cls=BQHybridRetrievalEngine)
    engine._bq_enabled = True
    doc = store.add(title="Tram", text="The tram stops beside the market.")
    engine.index_documents([doc], vectors=False)
    assert engine.has_vectors(doc.id)


# ---- Uploads ---------------------------------------------------------------------------------------------------------

@pytest.fixture()
def upload(tmp_path, store):
    engine = engine_for(store, tmp_path / "indexes")
    pipeline = IngestPipeline(store, engine)

    def status(result) -> str:
        return store.get(result.document_id).metadata["processing_status"]

    return SimpleNamespace(engine=engine, pipeline=pipeline, status=status)


def wait(condition):
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_an_upload_is_searchable_first_and_ready_later(store, upload):
    upload.engine._embedder.go.clear()
    first = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.")
    second = upload.pipeline.ingest_text("Boat", "The boat sails at noon.")
    wait(lambda: upload.status(first) == upload.status(second) == "searchable")
    assert titles(upload.engine, "When does the boat sail?")[0] == "Boat"
    upload.engine._embedder.go.set()
    wait(lambda: upload.status(first) == upload.status(second) == "ready")
    assert store.get(first.document_id).metadata["processed_at"] and not upload.engine._missing()


def test_an_upload_that_is_waited_for_comes_back_ready(upload):
    result = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.", sync=True)
    assert upload.status(result) == "ready" and upload.engine.has_vectors(result.document_id)


def test_an_upload_is_ready_when_the_model_fails(upload):
    upload.engine._embedder.broken = True
    result = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.", sync=True)
    assert upload.status(result) == "ready" and upload.engine._model_state("embedding_model") == "no_vectors"


@pytest.mark.parametrize("left", ["processing", "searchable"])
def test_an_upload_that_a_stop_cut_off_is_finished_after_the_next_start(tmp_path, store, upload, left):
    result = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.", sync=True)
    store.update_metadata_fields(result.document_id, {"processing_status": left})
    engine = engine_for(store, tmp_path / "other")
    engine.start_loading(build=True)
    IngestPipeline(store, engine).resume()
    wait(lambda: upload.status(result) == "ready")
    assert engine.has_vectors(result.document_id)


def test_a_client_cannot_set_the_state(store, upload):
    result = upload.pipeline.ingest_text("Tram", "The tram stops.", metadata={"processing_status": "searchable"}, sync=True)
    assert upload.status(result) == "ready" and ingest.SEARCHABLE == "searchable"


def test_an_answer_says_when_new_documents_were_found_by_their_words_only(tmp_path, monkeypatch):
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    pipeline._provider = FakeProvider("The tram stops beside the market [1].")
    engine = pipeline._retrieval

    def note(question, **scope):
        return asyncio.run(pipeline.answer(question, **scope))["metrics"].get("new_documents_by_words")

    tram = engine._docs.add(title="Tram", text="The tram stops beside the market.")
    engine.index_documents([tram], vectors=False)
    assert note("Where does the tram stop?") is None  # Without a search model it is so for every document.
    engine._embedder = Model()
    engine.build(vectors=False)
    engine.finish_vectors()
    assert note("Where does the tram stop?") is None
    boat = engine._docs.add(title="Boat", text="The boat sails at noon.")
    engine.index_documents([boat], vectors=False)
    assert engine.unread_documents() == {boat.id}
    assert note("Where does the tram stop?") is True
    assert note("Where does the tram stop?", document_ids=[tram.id]) is None
    assert note("What about zebras?", document_ids=[boat.id]) is True  # Also when nothing is found.


def test_the_list_of_unread_documents_holds_only_what_the_reader_may_see(monkeypatch, upload):
    from app.routers import documents as routes

    upload.engine._embedder.go.clear()
    ids = {title: upload.pipeline.ingest_text(title, f"The {title} stops beside the market.").document_id for title in ("tram", "boat")}
    wait(lambda: len(upload.pipeline.unread()) == 2)
    container = SimpleNamespace(ingest=upload.pipeline)
    assert sorted(routes.list_unread_documents(None, container)) == sorted(ids.values())
    monkeypatch.setattr(routes, "_may_read", lambda doc_id, request: doc_id == ids["boat"])
    assert routes.list_unread_documents(None, container) == [ids["boat"]]
    upload.engine._embedder.go.set()
    wait(lambda: not upload.pipeline.unread())
