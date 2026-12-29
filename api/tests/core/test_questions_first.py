"""Closed-port providers and barriers for local background work."""

import asyncio
import threading

import httpx
import pytest
from test_graph_build_on_query import EXTRACTION, QUESTION, FakeProvider, build_orchestrator

from app.core.artifact_builder import ArtifactBuilder
from app.core.gatherer import EvidenceChunk
from app.core.graph_rag import Community, GraphRAG
from app.core.providers import CloudProvider, OllamaProvider, ProviderError, ProviderFactory


def passages(n=4):
    return [EvidenceChunk(id=f"p{i}", doc_id="doc", title="", snippet=f"sample {i}", score=1) for i in range(n)]


@pytest.mark.asyncio
@pytest.mark.parametrize("cloud", [False, True])
async def test_multiple_builds_share_one_local_slot_but_cloud_stays_parallel(cloud):
    provider = CloudProvider("https://example.org") if cloud else OllamaProvider("http://127.0.0.1:9")
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def chat(messages, **kwargs):
        calls.append(messages)
        started.set()
        await release.wait()
        return EXTRACTION

    provider.chat = chat
    graph = GraphRAG()
    graph.communities = [Community(1, ["a", "b"]), Community(2, ["c", "d"])]
    work = asyncio.gather(graph.summarize_communities(provider), GraphRAG().build_from_chunks(passages(), provider))
    try:
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.sleep(0.03)
        assert len(calls) == (5 if cloud else 1)
    finally:
        release.set()
        await asyncio.wait_for(work, 3)
    assert len(calls) == 6


@pytest.mark.asyncio
async def test_question_has_priority_even_between_model_calls(tmp_path, monkeypatch):
    orch = build_orchestrator(tmp_path, monkeypatch)
    provider = OllamaProvider("http://127.0.0.1:9")
    calls = []
    started, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, **kwargs):
        calls.append(messages)
        started.set()
        await release.wait()
        return EXTRACTION

    async def answer(*args, **kwargs):
        release.set()
        await asyncio.sleep(0.1)
        assert len(calls) == 1
        raise asyncio.CancelledError

    monkeypatch.setattr(orch, "_answer_screened", answer)
    provider.chat = chat
    work = asyncio.create_task(GraphRAG().build_from_chunks(passages(), provider))
    await asyncio.wait_for(started.wait(), 2)
    with pytest.raises(asyncio.CancelledError):
        await orch.answer(QUESTION)
    await asyncio.wait_for(work, 2)
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_no_thinking_fallback_and_limits():
    provider = OllamaProvider("http://127.0.0.1:9")
    payloads = []

    async def post(path, payload):
        payloads.append(dict(payload))
        if payload.get("think") is False:
            response = httpx.Response(400, text="model does not support thinking", request=httpx.Request("POST", provider.base_url))
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ProviderError("Ollama error") from exc
        return {"message": {"content": EXTRACTION}}

    provider._post = post
    graph = GraphRAG()
    await graph.build_from_chunks(passages(2), provider)
    graph.communities = [Community(1, ["a", "b"])]
    await graph.summarize_communities(provider)
    assert [p.get("think") for p in payloads] == [False, None, None, None]
    assert all(0 < p["options"]["num_predict"] <= 1024 for p in payloads)
    assert payloads[-1]["options"]["num_predict"] <= 256


@pytest.mark.asyncio
async def test_failed_passage_retried_once_after_others_and_reported(tmp_path):
    builder = ArtifactBuilder(tmp_path)
    provider = OllamaProvider("http://127.0.0.1:9")
    calls = []

    async def chat(messages, **kwargs):
        first = "sample 0" in messages[-1]["content"]
        calls.append(first)
        if first:
            raise TimeoutError
        return '{"entities": [], "relationships": []}'

    provider.chat = chat
    await builder._build_graph_async(passages(), provider, "v1")
    assert calls == [True, False, False, False, True]
    assert builder.progress.graph_rag.status.value == "failed"
    assert builder.progress.graph_rag.error


@pytest.mark.asyncio
async def test_answer_never_waits_for_graph_and_stop_survives_next_question(tmp_path, monkeypatch):
    orch = build_orchestrator(tmp_path, monkeypatch, graph=True)
    orch._artifact_builder = ArtifactBuilder(tmp_path / "artifacts")
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    class SlowGraph(FakeProvider):
        base_url = "http://127.0.0.1:9"

        async def chat(self, messages, **kwargs):
            if "knowledge graph" in messages[0]["content"]:
                calls.append(messages)
                started.set()
                await release.wait()
            return self._reply(messages)

    orch._provider = SlowGraph()
    try:
        result = await asyncio.wait_for(orch.answer(QUESTION), 2)
        assert result["answer"]
        await asyncio.wait_for(started.wait(), 2)
        orch.stop_graph()
    finally:
        release.set()
    await orch.answer("Who handles book renewal requests?")
    await asyncio.sleep(0.1)
    assert len(calls) == 1


def test_index_releases_writer_and_switch_off_stops_remaining_calls(tmp_path, monkeypatch):
    orch = build_orchestrator(tmp_path, monkeypatch)
    engine = orch._retrieval
    started, release = threading.Event(), threading.Event()
    calls = []
    provider = OllamaProvider("http://127.0.0.1:9")

    async def chat(messages, **kwargs):
        calls.append(messages)
        started.set()
        await asyncio.to_thread(release.wait, 3)
        return EXTRACTION

    provider.chat = chat
    monkeypatch.setattr(ProviderFactory, "get_default_provider", lambda self: provider)
    engine._config.graph = True
    worker = threading.Thread(target=engine.build)
    worker.start()
    try:
        assert started.wait(2)
        worker.join(0.3)
        assert not worker.is_alive()
        engine._config.graph = False
    finally:
        release.set()
        worker.join(3)
    engine._graph_thread.join(2)
    assert len(calls) == 1
    assert not engine._graph_ready


@pytest.mark.asyncio
async def test_same_run_reuses_completed_passages_and_restart_sends_them_again(tmp_path):
    provider = OllamaProvider("http://127.0.0.1:9")
    calls = []

    async def chat(messages, **kwargs):
        calls.append(messages)
        if len(calls) <= 5 and "sample 0" in messages[-1]["content"]:
            raise TimeoutError
        return '{"entities": [], "relationships": []}'

    provider.chat = chat
    builder = ArtifactBuilder(tmp_path)
    await builder._build_graph_async(passages(), provider, "v1")
    assert not list(tmp_path.iterdir())
    await builder._build_graph_async(passages(), provider, "v1")
    assert len(calls) == 6
    assert builder.is_graph_ready()
    assert not list(tmp_path.iterdir())
    await ArtifactBuilder(tmp_path)._build_graph_async(passages(), provider, "v1")
    assert len(calls) == 10
    builder.reset()
    assert not list(tmp_path.glob("*.json"))


def test_progress_estimates_time_after_three_passages(monkeypatch):
    from app.core.artifact_builder import ArtifactState

    state = ArtifactState(started_at=10)
    monkeypatch.setattr("time.time", lambda: 40)
    state.advance("extracting_graph", 2, 10)
    assert state.remaining_seconds is None
    state.advance("extracting_graph", 3, 10)
    assert state.to_dict()["remaining_seconds"] == 100  # Seven passages and three estimated summaries.
    assert state.passages_done == 3 and state.passages_total == 10


@pytest.mark.asyncio
async def test_community_retry_and_switch_off_while_waiting(tmp_path, monkeypatch):
    orch = build_orchestrator(tmp_path, monkeypatch, graph=True)
    orch._artifact_builder = ArtifactBuilder(tmp_path / "artifacts")
    provider = OllamaProvider("http://127.0.0.1:9")
    calls = []

    async def chat(messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            raise TimeoutError
        return "Related concepts"

    provider.chat = chat
    graph = GraphRAG()
    graph.communities = [Community(1, ["a", "b"])]
    await graph.summarize_communities(provider)
    assert len(calls) == 2 and graph.communities[0].summary == "Related concepts"
    orch._provider = provider
    from app.core.model_queue import background

    async with background():
        orch._queue_graph()
        await asyncio.sleep(0.05)
        cfg = orch._config.model_copy(deep=True)
        cfg.retrieval.graph = False
        orch.rebuild(cfg)
    await asyncio.wait_for(orch._graph_task, 2)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_a_local_exam_and_a_question_share_the_same_priority_rule(tmp_path, monkeypatch):
    from app.core.autotune.job import Job
    from app.core.autotune.model import LocalModel

    orch = build_orchestrator(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def answer(*args, **kwargs):
        entered.set()
        await release.wait()
        raise asyncio.CancelledError

    async def chat(messages, **kwargs):
        calls.append(messages)
        return '{"ok": true}'

    monkeypatch.setattr(orch, "_answer_screened", answer)
    task = asyncio.create_task(orch.answer(QUESTION))
    await entered.wait()
    provider = OllamaProvider("http://127.0.0.1:9")
    provider.chat = chat
    exam = LocalModel(provider, "local")
    work = asyncio.create_task(exam.ask(Job("exam", 5), "test", [], "ask", {}))
    try:
        await asyncio.sleep(0.1)
        assert not calls
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.wait_for(work, 2) == {"ok": True}


@pytest.mark.asyncio
async def test_managed_build_starts_after_settings_commit_and_off_stops_it(tmp_path, monkeypatch):
    orch = build_orchestrator(tmp_path, monkeypatch)
    orch._artifact_builder = ArtifactBuilder(tmp_path / "artifacts")
    orch._retrieval.managed_graph = True
    provider = OllamaProvider("http://127.0.0.1:9")
    calls = []
    started, release = asyncio.Event(), asyncio.Event()

    async def chat(messages, **kwargs):
        calls.append(messages)
        started.set()
        await release.wait()
        return EXTRACTION

    provider.chat = chat
    cfg = orch._config.model_copy(deep=True)
    cfg.retrieval.graph = True
    orch.rebuild(cfg, provider=provider, update_screening=False)
    await asyncio.sleep(0)
    assert not calls
    orch.apply_screening_inputs(orch.screening_policy())
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert orch.get_artifact_build_status()["graph_rag"]["passages_total"] == 2
        disabled = cfg.model_copy(deep=True)
        disabled.retrieval.graph = False
        orch.rebuild(disabled)
    finally:
        release.set()
    await orch._graph_task
    assert len(calls) == 1
    assert not orch._graph_ready
