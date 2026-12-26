"""A question that comes during a long build of the index is told so. It never reads that nothing was found."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from uploads_ready import wait_until_ready

from app.core import ingest
from app.core.gatherer import EvidenceChunk
from app.core.orchestrator import INDEX_REBUILDING
from app.main import app
from app.services import ServiceContainer, get_container


@pytest.fixture()
def container(tmp_path, monkeypatch):
    for engine in ("hybrid_retrieval", "bq_hybrid_retrieval"):
        monkeypatch.setattr(f"app.core.{engine}.WAIT_FOR_FILE", 0.3)
    world = ServiceContainer(base_path=tmp_path)
    ids = [world.ingest.ingest_text(f"Memo {n}", f"The crane number {n} stands on the quay.").document_id for n in range(4)]
    wait_until_ready(world, *ids)
    app.dependency_overrides[get_container] = lambda: world
    yield world
    app.dependency_overrides.pop(get_container, None)


def ask(question: str = "Where does the crane stand?") -> dict:
    reply = TestClient(app).post("/query", json={"question": question})
    assert reply.status_code == 200, reply.text
    return reply.json()


@pytest.mark.parametrize("binary", [False, True])
def test_the_answer_says_that_the_index_is_being_rebuilt(container, binary):
    engine = container.retrieval_engine
    if binary:
        engine._bq_enabled = True
        engine.build()
    with engine._mutating_index():
        started = time.monotonic()
        result = ask()
        took = time.monotonic() - started
    assert result["answer"] == INDEX_REBUILDING
    assert result["metrics"]["mode"] == "index_rebuilding" and result["sources"] == []
    assert result["screening_proof"] is None  # So the page does not send it to the model with the next question.
    assert took < 1.5  # Only the first of its searches waits.
    assert ask("When?")["screening_proof"]
    again = ask()  # The same question. The reply above was not saved as its answer.
    assert again["answer"] != INDEX_REBUILDING and "quay" in str(again["chunks"])


def test_what_the_graph_finds_is_used_during_a_rebuild(container, monkeypatch):
    orchestrator = container.orchestrator
    found = EvidenceChunk(id="g", title="Memo 1", snippet="The crane number 1 stands on the quay.", score=1.0,
                          doc_id=container.document_store.list()[1].id)

    async def from_the_graph(*args, **kwargs):
        return [found]

    monkeypatch.setattr(orchestrator, "_retrieve_with_graph", from_the_graph)
    monkeypatch.setattr(orchestrator, "_graph_rag", object())
    orchestrator._config.retrieval.graph = True
    with container.retrieval_engine._mutating_index():
        result = ask()
    assert result["answer"] != INDEX_REBUILDING and "quay" in str(result["chunks"])


def test_a_question_that_finds_nothing_is_not_told_of_a_rebuild(container):
    assert ask("zzqx")["answer"] != INDEX_REBUILDING


def test_a_question_about_a_replacement_waits_only_once(container):
    # A reader from setup can notice the changed source and trigger a rebuild of its own.
    ingest._INDEX_EXECUTOR.submit(int).result(10)
    ingest._READING_EXECUTOR.submit(int).result(10)
    with ingest._INDEX_LOCK:
        updated = container.ingest.ingest_text("Memo 0", "The lighthouse is purple.", on_duplicate="replace")
        started = time.monotonic()
        reply = ask("What colour is the lighthouse?")
        elapsed = time.monotonic() - started
    wait_until_ready(container, updated.document_id)
    assert reply["answer"] == INDEX_REBUILDING and reply["metrics"]["mode"] == "index_rebuilding"
    assert elapsed < 1.5
    assert "purple" in str(ask("What colour is the lighthouse?")["chunks"])
