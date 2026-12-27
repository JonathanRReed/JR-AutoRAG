"""A grounded answer still needs its passages after a second search."""

from contextlib import asynccontextmanager

import pytest
from test_adding_files import Vectors
from test_answer_confidence import FakeProvider, _pipeline_with_contract, answer_pipeline

from app.core import hybrid_retrieval, orchestrator
from app.core.orchestrator import INDEX_REBUILDING

QUESTION = "How are refunds approved?"


def make_pipeline(tmp_path, monkeypatch):
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    app._config.retrieval.enable_local_span_bridge = False
    app._provider = FakeProvider("Finance approves refunds [1].")
    return app


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    return make_pipeline(tmp_path, monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize("swap", [False, True])
async def test_replacement_between_ranking_and_reading_the_source(pipeline, monkeypatch, swap):
    engine = pipeline._retrieval
    fetch = engine._fetch_documents_by_id
    replacement = "Refunds are approved by the manager."

    def replace_then_read(ids):
        monkeypatch.setattr(engine, "_fetch_documents_by_id", fetch)
        engine._docs.add("Refund policy", replacement, on_duplicate="replace")
        if swap:
            engine.build()
        return fetch(ids)

    monkeypatch.setattr(engine, "_fetch_documents_by_id", replace_then_read)
    result = await pipeline.answer(QUESTION)
    if swap:
        assert result["sources"] and replacement in str(result["chunks"])
    else:
        assert result["answer"] == INDEX_REBUILDING
        engine.build()
        assert replacement in str((await pipeline.answer(QUESTION))["chunks"])


@pytest.mark.asyncio
async def test_stopped_build_before_the_retry_takes_its_index_snapshot(pipeline, monkeypatch):
    engine = pipeline._retrieval
    store = engine._docs
    office = store.add("office.txt", "The harbour office opens at noon.")
    engine._embedder = Vectors()
    engine.build()
    question = engine._question
    stages = []

    def delete_another_file(stage, *_):
        if stage == "loading_documents":
            store.delete(store.get_by_title("Refund policy").id)

    @asynccontextmanager
    async def stop_build(*args):
        # A concurrent delete stops the build after query checked that it had passages.
        monkeypatch.setattr(engine, "_question", question)
        engine.build(on_progress=delete_another_file)
        assert not engine._chunks
        async with question(*args):
            yield

    def stage(name):
        stages.append(name)
        if name == "retrieval_retry":
            monkeypatch.setattr(engine, "_question", stop_build)

    pipeline._provider = FakeProvider("The harbour office opens at noon [1].")
    result = await pipeline.answer("When does the harbour office open? Request 7", document_ids=[office.id], on_stage=stage)
    assert "retrieval_retry" in stages
    assert result["sources"] and result["sources"][0]["title"] == office.title
    assert office.text in str(result["chunks"])


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["cohort", "compression", "compression_retry", "compression_contract_retry_1"])
async def test_a_missing_source_at_a_late_screening_step(tmp_path, monkeypatch, when):
    if when == "compression_contract_retry_1":
        pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
        verify = pipeline._evidence_contract.verify_answer

        def suggest(*args):
            result = verify(*args)
            result.suggested_retrievals = ["refunds"]
            return result

        monkeypatch.setattr(pipeline._evidence_contract, "verify_answer", suggest)
    else:
        pipeline = make_pipeline(tmp_path, monkeypatch)

    store = pipeline._document_store
    get = store.get
    missed = []

    def unavailable(doc_id):
        monkeypatch.setattr(store, "get", get)
        missed.append(doc_id)
        raise OSError("busy")

    def stage(name):
        if name == when:
            monkeypatch.setattr(store, "get", unavailable)

    if when == "cohort":
        merge = orchestrator.merge_adjacent_evidence_chunks

        def before_cohort(*args, **kwargs):
            result = merge(*args, **kwargs)
            stage("cohort")
            return result

        monkeypatch.setattr(orchestrator, "merge_adjacent_evidence_chunks", before_cohort)

    result = await pipeline.answer(QUESTION, on_stage=stage)
    assert missed
    if when == "compression_retry":  # The file can be read again, so the first passage still counts.
        assert result["answered"] and result["sources"] and not result["withheld_sources"]
        return
    assert result["answer"].startswith(INDEX_REBUILDING)
    assert not result["answered"] and result["screening_proof"] is None
    assert result["withheld_sources"][0]["reason"] == "unresolved_source"


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["compression", "retrieval_retry"])
async def test_a_replaced_source_cannot_support_the_previous_text(pipeline, when):
    stages = []

    def stage(name):
        stages.append(name)
        if name == when:
            pipeline._document_store.add("Refund policy", "Refunds now need two signatures.", on_duplicate="replace")

    result = await pipeline.answer(QUESTION, on_stage=stage)
    assert when in stages
    assert result["answer"] == INDEX_REBUILDING
    assert ("generation" if when == "compression" else "generation_retry") not in stages


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["still building", "no hits"])
async def test_a_second_search_that_finds_nothing_keeps_the_first_passages(pipeline, monkeypatch, why):
    engine = pipeline._retrieval
    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_FILE", 0.03)
    stages = []

    def stage(name):
        stages.append(name)
        if name == "retrieval_retry" and why == "still building":
            monkeypatch.setattr(engine, "_index_building", True)
        elif name == "retrieval_retry":
            monkeypatch.setattr(engine, "_query_once", nothing)

    async def nothing(*_):
        return []

    result = await pipeline.answer(QUESTION, on_stage=stage)
    assert "retrieval_retry" in stages
    assert result["answer"].startswith("Finance approves refunds [1]")
    assert result["sources"] and result["chunks"]
    assert "generation_retry" not in stages


@pytest.mark.asyncio
async def test_every_attempt_to_build_the_index_is_stopped(pipeline, monkeypatch):
    engine = pipeline._retrieval
    store = engine._docs
    build = engine.build

    def interrupted_build():
        extra = store.add("Temporary", "A temporary document.")

        def remove(stage, *_):
            if stage == "loading_documents":
                store.delete(extra.id)

        build(on_progress=remove)
        assert not engine._chunks

    interrupted_build()
    monkeypatch.setattr(engine, "build", interrupted_build)
    result = await pipeline.answer(QUESTION)
    assert result["answer"] == INDEX_REBUILDING


@pytest.mark.asyncio
async def test_an_old_cached_answer_without_passages_is_searched_again(pipeline, monkeypatch):
    cache = orchestrator.get_disk_query_cache()
    save = cache.set

    def save_without_sources(*args, **kwargs):
        kwargs["result"] = {**kwargs["result"], "chunks": [], "sources": []}
        return save(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cache, "set", save_without_sources)
        assert (await pipeline.answer(QUESTION))["sources"]
    again = await pipeline.answer(QUESTION)
    assert again["sources"] and again["chunks"] and not again.get("from_cache")
    assert (await pipeline.answer(QUESTION))["from_cache"]
