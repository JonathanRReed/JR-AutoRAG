"""A question can wait for the changed file even after the upload has returned."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from test_adding_files import make, own_cache  # noqa: F401
from uploads_ready import wait_until_ready

from app.core import bq_hybrid_retrieval, hybrid_retrieval, ingest
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridRetrievalEngine, QuestionSearch, question_search
from app.core.source_screening import SourceScreener


@pytest.fixture()
def library(tmp_path, request):
    mode = getattr(request, "param", "words")
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add(title="Harbour", text="The lighthouse is white.")
    keep = store.add(title="Town", text="The market is open.")
    if mode == "binary":
        engine = make(store)
        engine._bq_enabled = True
        engine._bq_config.fallback_enabled = False
    else:
        engine = make(store, cls=HybridRetrievalEngine, vectors=mode == "semantic")
        if mode == "semantic":
            engine._embedder.supports_semantic_chunking = True
            engine._config.chunking_strategy = ChunkingStrategy.SEMANTIC
    engine.build()
    assert engine.can_publish_words == (mode == "words")
    pipeline = ingest.IngestPipeline(store, engine, data_dir=tmp_path)
    yield SimpleNamespace(engine=engine, ingest=pipeline, document_store=store, doc=doc, keep=keep, mode=mode)
    engine.close()
    store.close()


def replace(library, colour="purple"):
    return library.ingest.ingest_text(library.doc.title, f"The lighthouse is {colour}.", on_duplicate="replace")


@pytest.mark.asyncio
@pytest.mark.parametrize("library", ["words", "binary", "semantic"], indirect=True)
@pytest.mark.parametrize("in_time", [True, False])
async def test_questions_during_a_deferred_replacement(library, in_time, monkeypatch):
    engine, doc = library.engine, library.doc
    for module in (hybrid_retrieval, bq_hybrid_retrieval):
        monkeypatch.setattr(module, "WAIT_FOR_FILE", 3 if in_time else 0.15)
    first_pass = set()
    tried = asyncio.Event()
    step = "_query_in_mode" if library.mode == "binary" else "_query_once"
    query_once = getattr(engine, step)

    async def record(text, *args):
        results = await query_once(text, *args)
        if text in ("purple", "lighthouse"):
            first_pass.add(text)
            if len(first_pass) == 2:
                tried.set()
        return results

    monkeypatch.setattr(engine, step, record)

    async def ask(word):
        search = QuestionSearch(allow_keyword_fallback=True)
        token = question_search.set(search)
        try:
            hits = await engine.query(word, document_ids=[doc.id], routing_params={"retrieval_mode": library.mode})
            return hits, search.interrupted, engine.get_last_cache_info()
        finally:
            question_search.reset(token)

    with ingest._INDEX_LOCK:
        replace(library)
        assert (await engine.query("market", document_ids=[library.keep.id]))[0].chunk_text == library.keep.text
        if library.mode == "words":
            assert not await engine.query("absent", document_ids=[library.keep.id])
            assert engine.get_last_cache_info().get("index_changed") != "retrieval_aborted"
        tasks = [asyncio.create_task(ask(word)) for word in ("purple", "lighthouse")]
        await asyncio.wait_for(tried.wait(), 3)
        if not in_time:
            await asyncio.wait_for(asyncio.gather(*tasks), 2)
    results = await asyncio.gather(*tasks)
    wait_until_ready(library, doc.id)
    for hits, interrupted, cache in results:
        if in_time:
            assert [hit.chunk_text for hit in hits] == ["The lighthouse is purple."]
            assert not interrupted
            if library.mode == "binary":
                assert hits[0].retrieval_method == "binary"
        else:
            assert not hits and interrupted and cache["index_changed"] == "retrieval_aborted"
    assert engine._replacements == 0


@pytest.mark.parametrize("next_step", ["done", "replace", "delete", "error", "close"])
def test_a_deferred_replacement_ends_once(library, next_step, monkeypatch):
    engine, doc = library.engine, library.doc
    store = library.document_store
    with ingest._INDEX_LOCK:
        replace(library)
        assert engine._replacements == 1
        if next_step == "replace":
            replace(library, "blue")
            assert engine._replacements == 1
        elif next_step == "delete":
            store.delete(doc.id)
            engine.build(vectors=False)
            library.ingest.remove_document_artifacts(doc.id)
            assert engine._replacements == 0
        elif next_step == "error":
            def fail(*args, **kwargs):
                raise RuntimeError("indexing failed")
            monkeypatch.setattr(engine, "index_documents", fail)
        elif next_step == "close":
            engine.close()
            assert engine._replacements == 0
    ingest._INDEX_EXECUTOR.submit(int).result(10)
    assert engine._replacements == 0
    if next_step == "error":
        assert store.get(doc.id).metadata["processing_status"] == "error"
    elif next_step in {"done", "replace"}:
        wait_until_ready(library, doc.id)
        assert engine.has_document(doc.id)


def test_refused_index_job_releases_the_replacement(library, monkeypatch):
    def refuse(*args):
        assert library.engine._replacements == 1
        raise RuntimeError("worker stopped")

    monkeypatch.setattr(ingest._INDEX_EXECUTOR, "submit", refuse)
    with ingest._INDEX_LOCK, pytest.raises(RuntimeError, match="worker stopped"):
        replace(library)
    assert library.engine._replacements == 0


def test_a_cancelled_job_does_not_end_the_next_replacement(library, monkeypatch):
    jobs = [Future(), Future()]
    pending = iter(jobs)
    monkeypatch.setattr(ingest._INDEX_EXECUTOR, "submit", lambda fn: next(pending))
    with ingest._INDEX_LOCK:
        replace(library)
        replace(library, "blue")
    assert jobs[0].cancel()
    assert library.engine._replacements == 1
    assert jobs[1].cancel()
    assert library.engine._replacements == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("library", ["words", "binary"], indirect=True)
@pytest.mark.parametrize("missing", [False, True])
async def test_all_hits_changed_without_a_pending_job(library, missing):
    store, engine = library.document_store, library.engine
    if missing:
        store.delete(library.doc.id)
    else:
        store.add(library.doc.title, "The lighthouse is purple.", on_duplicate="replace")
    search = QuestionSearch(allow_keyword_fallback=True)
    token = question_search.set(search)
    try:
        hits = await engine.query("lighthouse", document_ids=[library.doc.id], routing_params={"retrieval_mode": library.mode})
        assert not hits and engine.get_last_cache_info()["source_changed"] == "retrieval_aborted"
        assert search.interrupted
    finally:
        question_search.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("library", ["words", "binary"], indirect=True)
async def test_screening_checks_the_text_that_produced_the_passage(library):
    store = library.document_store
    screener = SourceScreener(store)
    hits = await library.engine.query("lighthouse", document_ids=[library.doc.id], routing_params={"retrieval_mode": library.mode})
    chunks = Gatherer._to_chunks(hits)
    assert chunks and screener.screen_chunks(chunks) == chunks
    store.add(library.doc.title, "The lighthouse is purple.", on_duplicate="replace")
    assert not screener.screen_chunks(chunks)
