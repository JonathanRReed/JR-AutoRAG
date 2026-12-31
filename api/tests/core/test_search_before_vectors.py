"""A new document is found by keywords at once. The search model reads it afterwards, while search goes on."""
from __future__ import annotations

import asyncio
import random
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from test_answer_confidence import FakeProvider, answer_pipeline
from test_adding_files import WORDS, Vectors, assert_like_a_full_build, found, make, one_moment, own_cache, write  # noqa: F401

from app.core import hybrid_retrieval, ingest
from app.core.autotune.setups import ExamError, live_view
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import HybridRetrievalEngine
from app.core.ingest import IngestPipeline
from app.core.persistence import close_disk_caches, get_disk_embedding_cache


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
    assert put([(1, 0.9), (2, 0.5)], [(7, 3.0), (1, 2.0), (8, 1.0)], {7, 8}, 3) == [(7, 0.9), (1, 0.9), (8, 0.5)]
    assert put([(1, 0.9)], [(1, 3.0), (7, 2.0), (2, 1.0)], {7}, 5) == [(1, 0.9), (7, 0.9)]
    assert put([(1, 0.9)], [(1, 3.0)], {7}, 5) == [(1, 0.9)]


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


@pytest.mark.parametrize("small", [False, True])
def test_a_reader_finishing_after_shutdown_leaves_the_databases_closed(tmp_path, store, monkeypatch, small):
    monkeypatch.setattr(hybrid_retrieval, "stored_as_int8", lambda _: small)
    engine = engine_for(store, tmp_path / "indexes")
    cache = get_disk_embedding_cache()
    engine.index_documents([store.add(title="Quay", text="The crane stands on the quay.")], vectors=False)
    model = engine._embedder
    model.go.clear()
    reading = ingest._READING_EXECUTOR.submit(engine.finish_vectors)
    try:
        assert model.started.wait(10)
        close_disk_caches()
        engine.close()
        store.close()
    finally:
        model.go.set()
        reading.result(10)
    assert (store._conn, cache._conn) == (None, None)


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


def test_a_trial_waits_for_a_library_nobody_has_read(store):
    store.add(title="Quay", text="The crane stands on the quay.")
    engine = engine_for(store)
    engine.build(vectors=False)
    assert engine._embeddings is None and not engine._no_vector
    with pytest.raises(ExamError):
        live_view(engine, engine._config, None)
    engine._embedder = None  # An install that searches by words only has nothing to wait for.
    assert live_view(engine, engine._config, None)._chunks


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


def test_a_file_added_without_a_key_is_read_once_the_key_is_back(tmp_path, monkeypatch, store):
    engine = engine_for(store, tmp_path / "indexes")
    engine._config.embedding_model = "text-embedding-3-large"
    model, key = engine._embedder, [True]

    def load():
        if engine._embedder is None and not engine._embedder_failed:
            engine._embedder, engine._embedder_failed = (model, False) if key[0] else (None, True)

    monkeypatch.setattr(engine, "_load_embedder", load)
    monkeypatch.setattr(engine, "_load_reranker", lambda: None)
    model.api_key = "x"
    pipeline = IngestPipeline(store, engine)
    pipeline.ingest_text("Boat", "The boat sails at noon.", sync=True)
    key[0] = False
    engine.reconfigure(replace(engine._config))
    pipeline.ingest_text("Tram", "The tram stops beside the market.", sync=True)
    key[0] = True
    engine.reconfigure(replace(engine._config))
    assert engine._embedder is model and not engine._missing()


def test_an_upload_read_in_the_moment_its_state_is_written_ends_ready(store, upload, monkeypatch):
    write_state = upload.pipeline._update_stored_metadata

    def slow_write(doc, fields):
        if fields.get("processing_status") == "searchable":
            upload.engine.finish_vectors(upload.pipeline._settle)  # Another thread reads it just now.
        write_state(doc, fields)

    monkeypatch.setattr(upload.pipeline, "_update_stored_metadata", slow_write)
    result = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.", sync=True)
    assert upload.status(result) == "ready" and not upload.pipeline.unread()


def test_a_document_is_not_called_ready_when_the_reading_ends_early(store, upload, monkeypatch):
    upload.engine._embedder.go.clear()
    waits, gone = (upload.pipeline.ingest_text(title, f"The {title} stops beside the market.") for title in ("tram", "boat"))
    wait(lambda: upload.status(waits) == upload.status(gone) == "searchable")
    finish = upload.engine.finish_vectors
    monkeypatch.setattr(upload.engine, "finish_vectors", lambda on_read=None: True)  # As when a text is deleted meanwhile.
    store.delete(gone.document_id)
    upload.pipeline._read()
    assert upload.status(waits) == "searchable" and waits.document_id in upload.pipeline.unread()
    monkeypatch.setattr(upload.engine, "finish_vectors", finish)
    upload.engine._embedder.go.set()
    upload.engine.build(vectors=False)
    wait(lambda: upload.status(waits) == "ready")  # Nobody has to ask for it.
    assert upload.engine.has_vectors(waits.document_id) and not upload.pipeline.unread()


def test_only_a_document_that_was_read_is_ready_when_the_app_stops_during_the_reading(store, upload):
    upload.engine._embedder.go.clear()
    result = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.")
    wait(lambda: upload.status(result) == "searchable" and upload.engine._embedder.started.is_set())
    upload.engine._closed.set()
    late = upload.pipeline.ingest_text("Boat", "The boat sails at noon.")
    wait(lambda: upload.status(late) == "searchable")
    upload.engine._embedder.go.set()
    ingest._READING_EXECUTOR.submit(int).result(20)
    assert upload.status(late) == "searchable" and not upload.engine.has_vectors(late.document_id)


def test_rows_wait_for_the_question_under_way(store):
    engine = engine_for(store)
    engine.index_documents([store.add(title="Tram", text="The tram stops beside the market.")], vectors=False)

    async def ask():
        async with engine._question():
            reading = threading.Thread(target=engine.finish_vectors)
            reading.start()
            await asyncio.sleep(0.3)
            assert engine._missing()
        return reading

    asyncio.run(ask()).join(20)
    assert not engine._missing()


def test_a_rejected_question_keeps_keyword_results_and_tells_the_reader(tmp_path, monkeypatch):
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    pipeline._provider = FakeProvider("The finance team approves refunds [1].")
    engine = pipeline._retrieval
    engine._embedder = Model()
    engine.build()
    remote = hybrid_retrieval.RemoteEmbeddingClient("test", "test")
    engine._embedder = remote
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(401))) as remote._client:
        answer = asyncio.run(pipeline.answer("Who approves refunds?", allow_keyword_fallback=True))
        assert answer["sources"][0]["title"] == "Refund policy"
        assert answer["metrics"]["keywords_only"] is True
        assert asyncio.run(pipeline.answer("What about zebras?", allow_keyword_fallback=True))["metrics"]["keywords_only"] is True
    engine._embedder = Model()
    assert "keywords_only" not in asyncio.run(pipeline.answer("Who handles refunds?"))["metrics"]


def test_a_query_encode_error_is_logged_and_an_index_change_still_retries(store, monkeypatch, caplog):
    engine = engine_for(store)
    engine.index_documents([store.add(title="A", text="Orchids bloom in March.")])
    failures = iter([hybrid_retrieval._IndexChangedDuringQuery(), AssertionError("unexpected encoder error")])

    def fail(*args, **kwargs):
        raise next(failures)

    monkeypatch.setattr(engine._embedder, "encode", fail)

    async def ask():
        assert (await engine.query("orchids"))[0].document.title == "A"
        assert engine.get_last_cache_info()["index_changed"] == "retrieval_retried"

    token = hybrid_retrieval.question_search.set(hybrid_retrieval.QuestionSearch(allow_keyword_fallback=True))
    try:
        asyncio.run(ask())
    finally:
        hybrid_retrieval.question_search.reset(token)
    assert "unexpected encoder error" in caplog.text


@pytest.mark.parametrize(("text", "question"), [
    ("火车站在公园旁边。", "火车站"), ("火车站在公园旁边。", "公园在哪里？"),
    ("The tram stops beside the market.", "tram schedule"),
])
def test_unread_words_when_bm25_gives_them_zero_weight(store, text, question):
    engine = engine_for(store, recency_weight=0)
    old = store.add(title="A", text="Orchids bloom in March.")
    engine.index_documents([old])
    new = store.add(title="B", text=text)
    engine.index_documents([new], vectors=False)
    assert not engine._sparse_search(question, 5)
    hits = asyncio.run(engine.query(question, routing_params={"dense_weight": 0.9, "sparse_weight": 0.1}))
    assert hits[0].document.title == "B"
    assert [h.document.title for h in asyncio.run(engine.query(question, document_ids=[old.id]))] == ["A"]


def test_complete_index_matches_main_scores_and_order(store):
    engine = engine_for(store, recency_weight=0)
    for title, text in (("A", "Orchids bloom in March."), ("B", "火车站在公园旁边。"), ("C", "The tram stops beside the market.")):
        engine.index_documents([store.add(title=title, text=text)], vectors=False)
    engine.finish_vectors()
    # Float representations from a full build on 4682768 with the same deterministic model and no clock boost.
    for question, order, scores in [
        ("火车站", "BCA", ["0x1.0aa4062c5990fp-6", "0x1.e37658f872269p-8", "0x1.d41d41d41d41cp-8"]),
        ("Where is the tram?", "CBA", ["0x1.57cb9ffaa0d18p-6", "0x1.7c8817c8817c8p-7", "0x1.767dce434a9b1p-7"]),
    ]:
        hits = asyncio.run(engine.query(question))
        assert [hit.document.title for hit in hits] == list(order)
        assert [float(hit.score).hex() for hit in hits] == scores


@pytest.mark.parametrize("force", [False, True])
def test_no_settlement_during_a_rebuild_or_with_a_missing_passage_map(store, upload, force):
    engine, pipeline = upload.engine, upload.pipeline
    doc = store.add(title="Boat", text="The boat sails at noon.", metadata={"processing_status": "searchable"})
    pipeline._reading[doc.id] = doc

    def check():
        pipeline._settle({doc.id: doc} if force else None)
        assert pipeline.unread() == [doc.id]
        assert store.get(doc.id).metadata["processing_status"] == "searchable"
        assert not engine.has_vectors(doc.id)

    def progress(stage, current, *args):
        if stage == "building_sparse_index" and current == 0:
            check()

    engine.build(vectors=False, on_progress=progress)
    engine.finish_vectors()
    with engine._mutating_index():
        check()
    rows = engine._doc_slots.pop(doc.id)
    check()
    engine._doc_slots[doc.id] = rows
    pipeline._settle()
    assert not pipeline.unread()


def test_blank_documents_do_not_make_the_passage_map_incomplete(store):
    engine = engine_for(store)
    blank = store.add(title="Blank", text=" ")
    engine.build()
    assert engine.has_vectors(blank.id)
    boat = store.add(title="Boat", text="The boat sails at noon.")
    engine.index_documents([boat])
    assert engine.has_vectors(boat.id) and engine.has_vectors(blank.id)
    engine._doc_slots.clear()
    assert not engine.has_vectors(blank.id)


def test_deleted_ids_leave_unread_while_the_model_is_busy(store, upload):
    model = upload.engine._embedder
    model.go.clear()
    try:
        gone = upload.pipeline.ingest_text("Tram", "The tram stops beside the market.")
        assert model.started.wait(5)
        store.delete(gone.document_id)
        upload.engine.build(vectors=False)
        assert not upload.pipeline.unread()
        assert gone.document_id not in upload.pipeline._reading
    finally:
        model.go.set()
        ingest._READING_EXECUTOR.submit(int).result(5)


def test_an_encode_error_after_close_leaves_the_upload_for_next_start(upload):
    model = upload.engine._embedder
    model.go.clear()
    model.broken = True
    try:
        waiting = upload.pipeline.ingest_text("Boat", "The boat sails at noon.")
        assert model.started.wait(5)
        upload.engine.close()
    finally:
        model.go.set()
        ingest._READING_EXECUTOR.submit(int).result(5)
    assert upload.status(waiting) == "searchable"
    assert upload.pipeline.unread() == [waiting.document_id]


@pytest.fixture
def refunds(tmp_path, monkeypatch):
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    pipeline._provider = FakeProvider("The finance team approves refunds [1].")
    engine = pipeline._retrieval
    engine._embedder = Model()
    engine.build()
    encode = engine._embedder.encode
    case = SimpleNamespace(orchestrator=pipeline, retrieval_engine=engine, document_store=engine._docs,
                           data_dir=tmp_path, calls=0, failures=100, question="Who approves refunds?")

    def read(texts, **options):
        if texts[0] != engine._docs.list()[0].text:
            case.calls += 1
            if case.calls <= case.failures:
                raise RuntimeError("question failed")
        return encode(texts, **options)

    monkeypatch.setattr(engine._embedder, "encode", read)
    return case


@pytest.mark.parametrize("setup_id", ["current", "meaning_lean", "larger_chunks"])
def test_a_failed_question_is_not_a_finished_trial(refunds, setup_id):
    from app.core.autotune.exam import Exam
    from app.core.autotune.job import Job
    from app.core.autotune.setups import Bench, candidates
    from app.core.autotune.store import Question

    config = refunds.orchestrator._planner._config
    setup = next(s for s in candidates(config, dense=True) if s.id == setup_id)
    question = Question(refunds.question, "natural", "finance team", "refunds", "practice")
    exam, bench = Exam(refunds), Bench(refunds, config)

    def run():
        return asyncio.run(exam._hits(Job("tune", 30), "run", setup, bench, [question], "Searching"))

    try:
        with pytest.raises(RuntimeError, match="question failed"):
            run()
        assert not exam.store.results("run", setup.id)
        refunds.failures = 0
        assert run()[question.id][0].title == "Refund policy"
        assert refunds.calls == 2
    finally:
        exam.close()


def test_golden_evaluation_stops_before_scoring_a_failed_question(refunds, tmp_path):
    from app.core.golden_eval import EvalRunStore, GoldenSetEvaluator, GoldenSetStore, GoldenTestCase

    evaluator = GoldenSetEvaluator(GoldenSetStore(tmp_path / "cases.json"), EvalRunStore(tmp_path / "runs.json"))
    doc = refunds.document_store.list()[0]
    evaluator.golden_store.create_set("policy", [GoldenTestCase(refunds.question, [doc.id])])
    with pytest.raises(RuntimeError, match="question failed"):
        asyncio.run(evaluator.run_batch(refunds.orchestrator, "policy"))
    assert not evaluator.run_store.list_runs()
    refunds.failures = 0
    result = asyncio.run(evaluator.run_batch(refunds.orchestrator, "policy"))
    assert result.retrieval_metrics.recall_at_k == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("recover", [False, True])
def test_ask_counts_retries_and_never_caches_a_failed_search(refunds, monkeypatch, stream, recover):
    import json

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.routers import query

    app = FastAPI()
    app.include_router(query.router)
    app.dependency_overrides[query.get_container] = lambda: refunds
    monkeypatch.setattr(query, "record_query", lambda *args: None)
    monkeypatch.setattr(query, "_resolve_query_access", lambda *args: (None, None, None))
    question = refunds.question
    if recover:
        refunds.failures = 1
        question = "What about zebras?"

    def ask():
        response = client.post("/query/stream" if stream else "/query", json={"question": question})
        response.raise_for_status()
        if not stream:
            return response.json()
        event = json.loads(response.text.strip().splitlines()[-1].removeprefix("data: "))
        assert event["type"] == "result"
        return event["data"]

    with TestClient(app) as client:
        first = ask()
        assert first["sources"][0]["title"] == "Refund policy"
        assert first["metrics"].get("keywords_only", False) is not recover
        assert first["metrics"]["cache_write_skipped"] == "embedding_failed"
        if not recover:
            key = refunds.retrieval_engine._embedding_cache_key(question)
            assert refunds.retrieval_engine._cache_manager.embeddings.get(key) is None
        refunds.failures = 0
        second = ask()
        assert second["trace_id"] != first["trace_id"] and "keywords_only" not in second["metrics"]
        assert ask()["trace_id"] == second["trace_id"]


@pytest.fixture
def stations(store):
    from app.schemas.config import AppConfig, RetrievalDefaults
    from app.services import _build_retrieval_config

    config = AppConfig(retrieval=RetrievalDefaults(
        embedding_model="", use_reranking=False, dense_weight=0, sparse_weight=1, recency_weight=0))
    station = store.add(title="A", text="The railway station has two platforms.")
    orchids = store.add(title="B", text="Orchids bloom in March.")
    store.add(title="C", text="A tram stops here.")
    engine = make(store)
    engine._config = _build_retrieval_config(config)
    engine._embedder.encode = lambda texts, **kw: np.array([
        [1, 0, 0] if "station" in text or text in {"火车站", "Train depot"} else
        [0, 1, 0] if "Orchids" in text or "blossom" in text else [0, 0, 1]
        for text in texts], dtype=np.float32)
    engine.build()
    return config, engine, station, orchids


def test_optimize_saves_dense_trial_ranks_with_zero_live_dense_weight(tmp_path, store, stations):
    from app.core.experiments import ExperimentRunStore
    from app.core.gatherer import Gatherer
    from app.routers.experiments import run_experiment
    from app.schemas.experiments import SearchExample, SearchExperiment

    config, engine, station, orchids = stations
    container = SimpleNamespace(config_store=SimpleNamespace(read=lambda: config), document_store=store,
                                retrieval_engine=engine, gatherer=Gatherer(engine))
    runs = ExperimentRunStore(tmp_path / "runs.json")
    cases = SearchExperiment(examples=[
        SearchExample(question="火车站", document_id=station.id),
        SearchExample(question="When do plants blossom?", document_id=orchids.id),
        SearchExample(question="Train depot", document_id=station.id, validation=True),
        SearchExample(question="When does it blossom?", document_id=orchids.id, validation=True),
    ])
    run = asyncio.run(run_experiment(cases, SimpleNamespace(state=SimpleNamespace()), container, runs))
    trials = runs.get(run["id"])["trials"]
    assert {(t["ranking"]["fusion_mode"], t["ranking"]["dense_weight"]) for t in trials} == {
        (fusion, weight) for fusion in ("rrf", "cc_dbsf") for weight in (0, 0.25, 0.75)}
    assert all(t["tuning_ranks"] == [1, 1] for t in trials)


def test_hybrid_off_finds_a_match_without_shared_words(stations):
    from app.services import _build_retrieval_config

    config, engine, station, _ = stations
    config.retrieval.hybrid = False
    engine._config = _build_retrieval_config(config)
    assert titles(engine, "Train depot")[:1] == [station.title]


def test_unread_literal_match_leaves_room_for_the_older_dense_match(store):
    engine = engine_for(store, recency_weight=0)
    engine._embedder.encode = lambda texts, **kw: np.array(
        [[0.8, 0.6, 0] if "公园" in t else [1, 0, 0] for t in texts], dtype=np.float32)
    engine.index_documents([store.add(title="A", text="The railway station has two platforms.")])
    engine.index_documents([store.add(title="B", text="火车站在公园旁边。")], vectors=False)
    assert titles(engine, "火车站") == ["B", "A"]
    engine.finish_vectors()
    assert titles(engine, "火车站") == ["A", "B"]


@pytest.mark.parametrize("mode", ["binary_hybrid", "binary"])
def test_only_the_interactive_question_can_fall_back_during_a_parallel_search(store, mode, monkeypatch):
    engine = make(store)
    engine._bq_enabled = True
    engine.index_documents([store.add(title="A", text="Orchids bloom in March.")])
    assert engine._bq_ready
    params = {"retrieval_mode": mode}
    asyncio.run(engine.query("March", routing_params=params))

    def fail(*args, **kwargs):
        raise RuntimeError("question failed")

    monkeypatch.setattr(engine._embedder, "encode", fail)

    async def interactive():
        search = hybrid_retrieval.QuestionSearch(allow_keyword_fallback=True)
        token = hybrid_retrieval.question_search.set(search)
        try:
            assert await engine.query("orchids", routing_params=params)
            assert search.error and not search.used_model
            assert await engine.query("March", routing_params=params)
            assert search.used_model  # A cached question vector also counts.
        finally:
            hybrid_retrieval.question_search.reset(token)

    async def compare():
        with pytest.raises(RuntimeError, match="question failed"):
            await engine.query("orchids", routing_params=params)

    async def together():
        await asyncio.gather(interactive(), compare())

    asyncio.run(together())


@pytest.mark.parametrize("next_change", ["replace", "delete", "file"])
def test_an_earlier_upload_finishes_after_the_next_change(store, tmp_path, monkeypatch, next_change):
    from concurrent.futures import ThreadPoolExecutor

    from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine

    # Keep the search deadline well inside the pause in encode.
    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_FILE", 0.15)
    monkeypatch.setattr("app.core.bq_hybrid_retrieval.WAIT_FOR_FILE", 0.15)
    engine = engine_for(store, cls=BQHybridRetrievalEngine)
    engine._bq_enabled = True
    docs = [store.add(title=f"Quay {i}", text=f"Crane {i} stands here.") for i in range(4)]
    engine.build()
    first, second = threading.Event(), threading.Event()
    resume_first, resume_second = threading.Event(), threading.Event()
    encode = engine._embedder.encode

    def read(texts, **options):
        if "again" in texts[0]:
            second.set()
            assert resume_second.wait(10)
        return encode(texts, **options)

    def callback():
        if not first.is_set():
            first.set()
            assert resume_first.wait(10)

    monkeypatch.setattr(engine._embedder, "encode", read)
    pipeline = IngestPipeline(store, engine, data_dir=tmp_path, on_index_updated=callback)
    old, keep = docs[:2]

    def check_queries(expected):
        for mode in ("binary", "float32"):
            async def search(doc):
                hits = await engine.query("crane", top_k=1, document_ids=[doc.id], routing_params={"retrieval_mode": mode})
                aborted = engine.get_last_cache_info().get("index_changed") == "retrieval_aborted"
                assert aborted == (doc is old and not expected and next_change != "delete")
                return [hit.chunk_text for hit in hits]

            assert asyncio.run(search(keep)) == [keep.text]
            assert asyncio.run(search(old)) == expected

    with ThreadPoolExecutor(max_workers=1) as files:
        try:
            pipeline.ingest_text(old.title, "Crane moved.", on_duplicate="replace")
            assert first.wait(5)
            if next_change == "delete":
                monkeypatch.setattr(pipeline, "read_soon", lambda: None)
                store.delete(old.id)
                engine.build(vectors=False)
                pipeline.remove_document_artifacts(old.id)
                resume_first.set()
                ingest._INDEX_EXECUTOR.submit(int).result(5)
                assert old.id not in pipeline._reading
            else:
                if next_change == "file":  # A caller explicitly waiting for the file.
                    upload = files.submit(pipeline.ingest_file, old.title, b"Crane moved again.",
                                          metadata={"filename": "quay.txt"}, sync=True, on_duplicate="replace")
                    assert second.wait(5)
                else:
                    pipeline.ingest_text(old.title, "Crane moved again.", on_duplicate="replace")
                resume_first.set()
                assert second.wait(5)
                if next_change == "file":
                    ingest._INDEX_EXECUTOR.submit(int).result(5)
                assert store.get(old.id).metadata["processing_status"] == "processing"
            assert not engine.has_vectors(old.id)
            assert old.id not in pipeline.unread()
            check_queries([])
        finally:
            resume_first.set()
            resume_second.set()
            ingest._INDEX_EXECUTOR.submit(int).result(5)
        if next_change != "delete":
            if next_change == "file":
                upload.result(5)
            assert store.get(old.id).metadata["processing_status"] == "ready"
            check_queries(["Crane moved again."])


def test_an_earlier_reader_cannot_settle_the_next_upload(store, upload, monkeypatch):
    old = store.add(title="Boat", text="Boat on the river.")
    upload.engine.index_documents([old], vectors=False)
    upload.pipeline._reading[old.id] = old

    def interrupted(on_read):
        new = store.add(title="Boat", text="Boat at sea.", on_duplicate="replace",
                        metadata={"processing_status": "searchable"})
        upload.engine.index_documents([new], vectors=False)
        upload.pipeline._reading[new.id] = new
        raise RuntimeError("interrupted")

    monkeypatch.setattr(upload.engine, "finish_vectors", interrupted)
    upload.pipeline._read(tries=60)
    assert upload.pipeline.unread() == [old.id]
    assert store.get(old.id).metadata["processing_status"] == "searchable"


def test_status_checks_the_text_inside_the_store_write(store, upload, monkeypatch):
    old = store.add(title="Boat", text="Boat on the river.")
    write_fields = store.update_metadata_fields

    def replace_before_write(*args, **kwargs):
        store.add(title=old.title, text="Boat at sea.", on_duplicate="replace",
                  metadata={"processing_status": "processing"})
        return write_fields(*args, **kwargs)

    monkeypatch.setattr(store, "update_metadata_fields", replace_before_write)
    upload.pipeline._update_stored_metadata(old, {"processing_status": "ready"})
    assert store.get(old.id).metadata["processing_status"] == "processing"
