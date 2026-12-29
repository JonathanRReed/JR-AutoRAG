"""Regression cases for graph lifetime, provider scope and local scheduling."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from test_graph_build_on_query import EXTRACTION, QUESTION, FakeProvider, build_orchestrator
from test_questions_first import passages

from app.core import model_queue
from app.core.artifact_builder import ArtifactBuilder, ArtifactState
from app.core.documents import Document, content_sha256
from app.core.graph_rag import Entity, EntityType, GraphRAG
from app.core.model_roles import RoleHealthChecker
from app.core.ocr import VisionModelOCRProvider
from app.core.providers import CloudProvider, OllamaProvider
from app.schemas.config import ProviderConfig

LOCAL = "http://127.0.0.1:9"


def graph_app(tmp_path, monkeypatch):
    orch = build_orchestrator(tmp_path, monkeypatch, graph=True)
    orch._artifact_builder = ArtifactBuilder(tmp_path / "artifacts")
    orch._artifact_builder.set_source_screener(orch._source_screener)
    orch._provider.base_url = LOCAL
    return orch


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replace", "delete", "trust", "screening", "redaction", "off"])
async def test_passages_live_only_until_inputs_change(tmp_path, monkeypatch, change):
    orch = graph_app(tmp_path, monkeypatch)
    orch._queue_graph()
    await orch._graph_task
    builder = orch._artifact_builder
    assert orch._graph_ready and len(builder.passages) == 2
    memory = builder.passages
    store = orch._document_store
    if change == "replace":
        store.upsert(Document("desk", "Desk hours", "The desk is closed.", {}))
    elif change == "delete":
        store.delete("desk")
    elif change == "trust":
        store.set_trust("desk", "verified", content_sha256(store.get("desk").text))
    else:
        cfg = orch._config.model_copy(deep=True)
        if change == "screening":
            cfg.retrieval.untrusted_directive_policy = "flag"
        elif change == "redaction":
            monkeypatch.delenv("AUTORAG_PII_REDACT", raising=False)
            cfg.data_policy.pii_redaction_required = False
        else:
            cfg.retrieval.graph = False
        orch.rebuild(cfg)
    assert not memory and not builder.passages
    assert not orch._graph_ready and orch._graph_rag is None
    assert not list(builder._persist_path.iterdir())


@pytest.mark.asyncio
async def test_graph_view_rechecks_withheld_sources(tmp_path, monkeypatch):
    orch = graph_app(tmp_path, monkeypatch)
    graph = GraphRAG()
    graph.entities["desk"] = Entity("desk", EntityType.CONCEPT, mentions=["desk-0"])
    graph.chunk_documents["desk-0"] = "desk"
    orch._graph_rag = graph
    assert orch.get_graph_data()["entities"]
    monkeypatch.setattr(orch._source_screener, "is_withheld", lambda doc_id: True)
    assert not orch.get_graph_data()["entities"]


@pytest.mark.asyncio
async def test_replacement_without_a_trust_record_ends_inflight_work(tmp_path, monkeypatch):
    orch = graph_app(tmp_path, monkeypatch)
    calls = []

    async def replace(messages, **kwargs):
        calls.append(messages)
        orch._document_store.upsert(Document("desk", "Desk hours", "The desk is closed.", {}))
        return EXTRACTION

    orch._provider.chat = replace
    orch._queue_graph()
    await asyncio.wait_for(orch._graph_task, 2)
    assert len(calls) == 1
    assert not orch._graph_ready


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [CloudProvider("https://example.org"), OllamaProvider(LOCAL, "remote:cloud")])
async def test_cloud_only_receives_requested_documents_on_demand(tmp_path, monkeypatch, provider):
    orch = graph_app(tmp_path, monkeypatch)
    orch._retrieval.managed_graph = True
    calls = []

    async def chat(messages, **kwargs):
        if "knowledge graph" in messages[0]["content"]:
            calls.append((str(messages), kwargs))
        return FakeProvider()._reply(messages)

    monkeypatch.setattr(provider, "chat", chat)
    orch.rebuild(orch._config, provider=provider)
    orch.sync_derived_from_retriever()
    await asyncio.sleep(0.05)
    assert calls == []
    result = await orch.answer(QUESTION, document_ids=["lending"])
    assert next(s for s in result["steps"] if s["name"] == "graph_build")["status"] == "completed"
    assert calls and all("opens at nine" not in prompt and not kwargs for prompt, kwargs in calls)
    assert any("twice per loan" in prompt for prompt, _ in calls)


@pytest.mark.asyncio
async def test_graph_completion_changes_answer_cache_and_upload_retires_graph(tmp_path, monkeypatch):
    orch = graph_app(tmp_path, monkeypatch)
    first = await orch.answer(QUESTION)
    await orch._graph_task
    assert orch._graph_ready
    second = await orch.answer(QUESTION)
    assert second["trace_id"] != first["trace_id"]
    assert next(s for s in second["steps"] if s["name"] == "cache")["details"]["cache_hit"] is False
    orch._document_store.add("New page", "Renewals are no longer available.")
    orch.stop_graph()
    assert not orch._graph_ready
    assert await orch._retrieve_with_graph("lending desk", None) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ['{"error":"incomplete"}', '{"entities":[]}', '{"relationships":[]}', '{"entities":{},"relationships":[]}'])
async def test_incomplete_extraction_never_counts_as_an_empty_passage(reply):
    calls = []
    provider = OllamaProvider(LOCAL)

    async def chat(messages, **kwargs):
        calls.append(messages)
        return reply

    provider.chat = chat
    graph = GraphRAG()
    progress = ArtifactState()
    await graph.build_from_chunks(passages(1), provider, on_progress=progress.advance)
    assert graph.failures == 1 and len(calls) == 2 and progress.passages_done == 0


@pytest.mark.asyncio
async def test_role_check_waits_and_asks_ollama_to_skip_thinking():
    provider = OllamaProvider(LOCAL)
    calls = []

    async def chat(messages, **kwargs):
        calls.append(kwargs)
        return "{}"

    provider.chat = chat
    async with model_queue.background():
        task = asyncio.create_task(RoleHealthChecker().check_json_adherence(provider))
        await asyncio.sleep(0.08)
        assert not calls
    await asyncio.wait_for(task, 2)
    assert calls[0]["think"] is False


def test_vision_turn_asks_ollama_to_skip_thinking_and_falls_back(monkeypatch):
    calls = []

    def post(url, json):
        calls.append((url, json))
        req = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(400, request=req, text="model does not support thinking")
        return httpx.Response(200, request=req, json={"message": {"content": "Sample page"}})

    vision = VisionModelOCRProvider(ProviderConfig(name="ollama", base_url=LOCAL, generator_model="local"))
    monkeypatch.setattr(vision, "_image_to_data_url", lambda image: "data:image/png;base64,AA==")
    monkeypatch.setattr(httpx, "Client", lambda **kw: SimpleNamespace(post=post, close=lambda: None))
    assert vision.read_page(None).text == "Sample page"
    assert calls[0][0].endswith("/api/chat") and calls[0][1]["think"] is False
    assert "think" not in calls[1][1]


def test_only_fresh_passages_time_the_rest_and_include_summaries(monkeypatch):
    state = ArtifactState(started_at=10)
    monkeypatch.setattr("time.time", lambda: 40)
    for done in range(1, 91):
        state.advance("extracting_graph", done, 100, "reused")
    assert state.remaining_seconds is None
    state.advance("extracting_graph", 93, 100)
    assert state.remaining_seconds == (7 + 25) * 10
    state.advance("summarizing_communities", 0, 5)
    assert state.remaining_seconds > 0
    monkeypatch.setattr("time.time", lambda: 46)
    state.advance("summarizing_communities", 2, 5)
    assert state.remaining_seconds == 9


@pytest.mark.asyncio
async def test_overdue_turn_runs_once_between_questions(monkeypatch):
    events = []
    release = asyncio.Event()
    entered = asyncio.Event()

    @model_queue.question
    async def ask(n):
        events.append(n)
        if n == 1:
            entered.set()
            await release.wait()

    async def job(n):
        async with model_queue.background():
            events.append(n)

    first = asyncio.create_task(ask(1))
    await entered.wait()
    jobs = [asyncio.create_task(job(i)) for i in ("A", "B")]
    await asyncio.sleep(0.06)
    monkeypatch.setattr(model_queue, "MAX_WAIT", 0, raising=False)
    second = asyncio.create_task(ask(2))
    await asyncio.sleep(0.06)
    before = list(events)
    release.set()
    await asyncio.wait_for(asyncio.gather(first, second, *jobs), 3)
    assert before == [1]
    assert events == [1, "A", 2, "B"]


@pytest.mark.asyncio
async def test_local_diagnostic_waits_for_a_background_turn(monkeypatch):
    from app.routers import providers

    calls = []
    provider = CloudProvider(LOCAL, api_key="test")

    async def chat(**kwargs):
        calls.append(kwargs)
        return "hello"

    provider.chat = chat
    monkeypatch.setattr(providers, "OpenRouterProvider", lambda **kwargs: provider)
    async with model_queue.background():
        task = asyncio.create_task(providers.test_openrouter(providers.OpenRouterTestRequest(), None, None))
        await asyncio.sleep(0.07)
        waiting = not calls
    assert (await task).success and waiting


@pytest.mark.asyncio
async def test_audit_answer_uses_evaluation_priority(monkeypatch):
    from app.routers import ragfuzz_audit

    seen = []

    async def answer(*args, **kwargs):
        seen.append(model_queue._evaluation.get())
        return {"answer": "hello"}

    container = SimpleNamespace(
        orchestrator=SimpleNamespace(answer=answer, redact_for_policy=lambda text: text),
        document_store=SimpleNamespace(list=lambda: []),
    )
    monkeypatch.setattr(ragfuzz_audit, "_check_ragfuzz_enabled", lambda: None)
    await ragfuzz_audit.trace_pipeline(ragfuzz_audit.TraceRequest(query="hello"), container)
    assert seen == [True] and not model_queue._evaluation.get()


def test_langextract_yields_after_each_local_prompt(tmp_path, monkeypatch):
    lx = pytest.importorskip("langextract")
    from langextract import factory

    from app.core.langextract_enricher import LangExtractEnricher

    prompts = []

    def infer(batch, **kwargs):
        prompts.append((batch, model_queue._busy))
        return ["answer"] * len(batch)

    model = SimpleNamespace(infer=infer)
    monkeypatch.setattr(factory, "create_model", lambda **kwargs: model)

    def extract(**kwargs):
        list(kwargs.get("model", model).infer(["one", "two"]))
        return SimpleNamespace(extractions=[])

    monkeypatch.setattr(lx, "extract", extract)
    provider = ProviderConfig(name="Ollama", base_url=LOCAL, generator_model="local")
    LangExtractEnricher(data_dir=tmp_path).extract("text", provider, "generic_entities_v1", None, 10, "generator", 1000, 1)
    assert prompts == [(["one"], True), (["two"], True)]
