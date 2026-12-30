"""Graph and hierarchy builds triggered by a query (issue #185).

`GraphRAG.build_from_chunks` reports progress with four arguments
(stage, done, total, detail). The query path used to pass a three-argument
lambda, so the first chunk that finished extraction raised TypeError and the
on-demand graph build failed.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import Document, DocumentStore
from app.core.gatherer import Gatherer
from app.core.graph_rag import Community, GraphRAG
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.planner import Planner
from app.core.providers import LMStudioProvider, OllamaCloudProvider, OllamaProvider, ProviderFactory
from app.core.telemetry import TelemetryStore
from app.schemas.config import AppConfig, RetrievalDefaults
from app.schemas.query import QueryResponse

DOCS = [
    ("lending", "Lending rules",
     "Book renewal is allowed twice per loan. The lending desk handles book renewal requests."),
    ("desk", "Desk hours",
     "The lending desk opens at nine. Book renewal slips are collected by the lending desk."),
]
QUESTION = "How does book renewal work?"
EXTRACTION = (
    '{"entities": ['
    '{"name": "Lending desk", "type": "ORGANIZATION", "description": "Handles renewals"},'
    '{"name": "Book renewal", "type": "CONCEPT", "description": "Extends a loan"}],'
    ' "relationships": [{"source": "Lending desk", "target": "Book renewal", "relation": "handles"}]}'
)


class FakeProvider:
    def _reply(self, messages: list[dict]) -> str:
        system = str(messages[0].get("content", "")) if messages else ""
        if "knowledge graph extractor" in system:
            return EXTRACTION
        if "knowledge graph summarizer" in system:
            return "The lending desk handles book renewals."
        if "query analyzer" in system:
            return "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: needs documents"
        if "retrieval quality evaluator" in system:
            return "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: relevant\nRELEVANT_PARTS: none\nSUGGESTED_QUERY: none"
        if "answer outline" in system:
            return "- renewals"
        return "Book renewal is allowed twice per loan [1]."

    async def chat(self, messages, **kwargs):
        return self._reply(list(messages))

    async def chat_stream(self, messages, **kwargs):
        for word in self._reply(list(messages)).split(" "):
            yield word + " "


def build_orchestrator(tmp_path, monkeypatch, **retrieval_overrides) -> Orchestrator:
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)
    store = DocumentStore(tmp_path / "documents.db")
    for doc_id, title, text in DOCS:
        store.upsert(Document(id=doc_id, title=title, text=text, metadata={}))
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, chunk_size=40, chunk_overlap=0, rerank_top_k=10,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    settings = dict(
        embedding_model="", use_reranking=False, dense_k=6, sparse_k=6,
        rerank_pool=10, top_n=6, planner_mode="simple", multi_resolution=False,
        enforce_evidence_contract=False, flare_generation=False,
    )
    settings.update(retrieval_overrides)
    config = AppConfig(retrieval=RetrievalDefaults(**settings))
    orchestrator = Orchestrator(Planner(config), engine, Gatherer(engine),
                                ProviderFactory(), TelemetryStore(tmp_path / "traces.json"))
    orchestrator.rebuild(config)
    orchestrator._provider = FakeProvider()
    return orchestrator


def _step(result: dict, name: str) -> dict:
    return next(step for step in result["steps"] if step["name"] == name)


@pytest.mark.asyncio
async def test_query_builds_the_graph_on_demand_and_reports_extraction_progress(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch, graph=True)
    assert not orchestrator._graph_ready
    events: list[dict] = []

    result = await orchestrator.answer(QUESTION, on_progress=events.append)
    QueryResponse(**result)

    step = _step(result, "graph_build")
    assert step["status"] == "completed", step
    assert step["details"]["graph_ready"] is True
    assert step["details"]["entity_count"] >= 2
    assert orchestrator._graph_ready
    assert {"lending desk", "book renewal"} <= set(orchestrator._graph_rag.entities)

    extraction = [e for e in events if e["stage"] == "extracting_graph"]
    assert extraction, "extraction progress reached the caller"
    assert any(e.get("detail", "").startswith("Found 2 entities") for e in extraction)
    assert any(e["stage"] == "summarizing_communities" for e in events)


@pytest.mark.asyncio
async def test_query_builds_the_hierarchy_on_demand(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch, raptor=True)
    orchestrator._hierarchy_ready = False
    orchestrator._document_trees = {}
    events: list[dict] = []

    await orchestrator.answer(QUESTION, on_progress=events.append)

    assert orchestrator._hierarchy_ready
    assert set(orchestrator._document_trees) == {"lending", "desk"}
    assert any(e["stage"] == "building_hierarchy" for e in events)


LOCAL = "http://127.0.0.1:9"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider,limits", [
    (OllamaProvider(LOCAL), (1, 1)),
    (OllamaProvider("http://localhost:9"), (1, 1)),
    (OllamaProvider("http://[::1]:9"), (1, 1)),
    (OllamaProvider("http://192.168.1.20:9"), (3, 5)),
    (OllamaProvider("http://0.0.0.0:9"), (3, 5)),
    (OllamaProvider(LOCAL, "model:cloud"), (3, 5)),
    (OllamaCloudProvider(base_url=LOCAL, api_key="test"), (3, 5)),
    (LMStudioProvider(LOCAL), (3, 5)),
])
async def test_graph_request_limits_and_options(provider, limits, monkeypatch):
    active = peak = 0
    options = []

    async def chat(messages, **kwargs):
        nonlocal active, peak
        options.append(kwargs)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return EXTRACTION

    monkeypatch.setattr(provider, "chat", chat)
    graph = GraphRAG()
    await graph.build_from_chunks([SimpleNamespace(id=str(i), text="book") for i in range(5)], provider)
    assert peak == limits[0]
    peak = 0
    graph.communities = [Community(i, ["book", "desk"]) for i in range(5)]
    await graph.summarize_communities(provider)
    assert peak == limits[1]
    assert options == ([{"think": False}] if limits == (1, 1) else [{}]) * 10


@pytest.mark.asyncio
async def test_graph_retries_without_think_only_when_unsupported(monkeypatch):
    payloads, lookups = [], []

    async def post(self, url, *, json, **kwargs):
        request = httpx.Request("POST", url)
        if not url.endswith("/api/chat"):  # Sizing the context window reads the model's data.
            lookups.append(url.rsplit("/", 1)[1])
            return httpx.Response(200, request=request, json={})
        payloads.append(json)
        if "think" in json:
            return httpx.Response(400, request=request, json={"error": "model does not support thinking"})
        return httpx.Response(200, request=request, json={"message": {"content": EXTRACTION}})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    graph = GraphRAG()
    await graph.build_from_chunks([SimpleNamespace(text="book")], OllamaProvider(LOCAL))
    assert "book renewal" in graph.entities
    assert len(payloads) == 2
    assert payloads[0] == {**payloads[1], "think": False}
    assert "think" not in payloads[1]
    assert set(lookups) <= {"show"}


@pytest.mark.asyncio
async def test_question_gets_the_next_call_even_before_a_graph_retry(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    provider = OllamaProvider(LOCAL)
    running, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = []

    async def chat(messages, **kwargs):
        calls.append(messages[0]["role"])
        if len(calls) == 1:
            running.set()
            await release.wait()
            finished.set()
            return "{bad"
        return EXTRACTION

    async def answer(*args, **kwargs):
        release.set()
        await finished.wait()
        await provider.chat([{"role": "user", "content": QUESTION}])
        return {}

    monkeypatch.setattr(provider, "chat", chat)
    monkeypatch.setattr(orchestrator, "_answer_screened", answer)
    build = asyncio.create_task(GraphRAG().build_from_chunks([SimpleNamespace(text="book")], provider))
    await asyncio.wait_for(running.wait(), 2)
    await asyncio.wait_for(orchestrator.answer(QUESTION), 2)
    await asyncio.wait_for(build, 2)
    assert calls == ["system", "user", "system"]


@pytest.mark.asyncio
async def test_cancel_releases_graph_summaries_after_last_question(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    provider = OllamaProvider(LOCAL)
    started = asyncio.Queue()
    sent = asyncio.Event()

    async def answer(*args, **kwargs):
        started.put_nowait(True)
        await asyncio.Event().wait()

    async def chat(messages, **kwargs):
        sent.set()
        return "Summary"

    monkeypatch.setattr(orchestrator, "_answer_screened", answer)
    monkeypatch.setattr(provider, "chat", chat)
    tasks = [asyncio.create_task(orchestrator.answer(QUESTION)) for _ in range(2)]
    graph = GraphRAG()
    graph.communities = [Community(1, ["book", "desk"])]
    for _ in tasks:
        await asyncio.wait_for(started.get(), 2)
    tasks[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]
    build = asyncio.create_task(graph.summarize_communities(provider))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(sent.wait(), 0.1)
    finally:
        tasks[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[1]
        assert await asyncio.wait_for(build, 2) == {1: "Summary"}


@pytest.mark.asyncio
async def test_question_can_build_its_own_local_graph(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch, graph=True)
    provider = OllamaProvider(LOCAL)
    options = []

    async def chat(messages, **kwargs):
        if "knowledge graph" in messages[0]["content"]:
            options.append(kwargs)
        return FakeProvider()._reply(messages)

    provider.chat = chat
    provider.chat_stream = FakeProvider().chat_stream
    orchestrator._provider = provider
    await asyncio.wait_for(orchestrator.answer(QUESTION), 5)
    assert orchestrator._graph_ready
    assert options and all(kwargs == {"think": False} for kwargs in options)


@pytest.mark.asyncio
async def test_first_search_can_wait_for_the_index_already_being_built(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    engine = orchestrator._retrieval
    engine._config.graph = True
    provider = OllamaProvider(LOCAL)
    provider.chat = FakeProvider().chat
    monkeypatch.setattr(ProviderFactory, "get_default_provider", lambda self: provider)
    empty, waiting = threading.Event(), threading.Event()
    build_if_empty = engine._build_if_empty

    def progress(stage, *args):
        if stage == "loading_documents":
            empty.set()
            assert waiting.wait(5)

    def first_search():
        waiting.set()
        build_if_empty()

    async def answer(*args, **kwargs):
        assert await engine.query(QUESTION)
        return {}

    monkeypatch.setattr(engine, "_build_if_empty", first_search)
    monkeypatch.setattr(orchestrator, "_answer_screened", answer)
    build = asyncio.create_task(asyncio.to_thread(engine.build, progress))
    assert await asyncio.to_thread(empty.wait, 5)
    try:
        await asyncio.wait_for(orchestrator.answer(QUESTION), 5)
    finally:
        waiting.set()
        await asyncio.wait_for(build, 5)
    assert engine._graph_ready and waiting.is_set()


@pytest.fixture
def rebuild_with_a_graph(tmp_path, monkeypatch):
    """A filled index that is built again in the background, stopped at the first model call for its graph."""
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    engine = orchestrator._retrieval
    engine._config.graph = True
    provider = OllamaProvider(LOCAL)
    started, release = threading.Event(), threading.Event()
    calls = []

    async def chat(messages, **kwargs):
        calls.append("\n".join(message["content"] for message in messages))
        started.set()
        while not release.is_set():
            await asyncio.sleep(0.01)
        return FakeProvider()._reply(messages)

    provider.chat = chat
    monkeypatch.setattr(ProviderFactory, "get_default_provider", lambda self: provider)

    async def start(step=engine.build):
        build = asyncio.create_task(asyncio.to_thread(step))
        assert await asyncio.to_thread(started.wait, 5)
        return build

    yield SimpleNamespace(orchestrator=orchestrator, engine=engine, start=start, release=release, calls=calls)
    release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("way", ["rebuild", "after clearing", "settings"])
async def test_questions_search_the_new_index_while_its_graph_is_built(rebuild_with_a_graph, monkeypatch, way):
    case, engine = rebuild_with_a_graph, rebuild_with_a_graph.engine
    asked, leave = asyncio.Queue(), asyncio.Event()

    async def answer(*args, **kwargs):
        results = await engine.query(QUESTION)
        asked.put_nowait({result.document.id for result in results})
        await leave.wait()
        return {}

    def clear_and_build():
        engine.clear_cache()
        engine.build()

    def change_settings():
        engine._config.graph = False
        engine.reconfigure(replace(engine._config, graph=True))

    monkeypatch.setattr(case.orchestrator, "_answer_screened", answer)
    build = await case.start({"rebuild": engine.build, "after clearing": clear_and_build, "settings": change_settings}[way])
    questions = [asyncio.create_task(case.orchestrator.answer(QUESTION)) for _ in range(2)]
    try:
        for _ in questions:
            assert await asyncio.wait_for(asked.get(), 2) == {"lending-0", "desk-0"}
        case.release.set()  # The call under way ends. The next one waits for both questions.
        await asyncio.sleep(0.2)
        assert len(case.calls) == 1 and not build.done()
        questions[0].cancel()
        await asyncio.sleep(0.2)
        assert len(case.calls) == 1 and not build.done()
    finally:
        case.release.set()
        leave.set()
        await asyncio.gather(*questions, return_exceptions=True)
    await asyncio.wait_for(build, 5)
    assert engine._graph_ready and len(case.calls) > 1


@pytest.mark.asyncio
async def test_the_first_question_does_not_wait_for_the_graph_it_starts(rebuild_with_a_graph, monkeypatch):
    case, engine = rebuild_with_a_graph, rebuild_with_a_graph.engine
    engine.clear_cache()

    async def answer(*args, **kwargs):
        return {"found": len(await engine.query(QUESTION))}

    monkeypatch.setattr(case.orchestrator, "_answer_screened", answer)
    questions = [asyncio.create_task(case.orchestrator.answer(QUESTION)) for _ in range(3)]
    await asyncio.sleep(0)
    questions[0].cancel()  # What it started goes on for the others.
    try:
        found = await asyncio.wait_for(asyncio.gather(*questions, return_exceptions=True), 3)
    finally:
        case.release.set()
    assert isinstance(found[0], asyncio.CancelledError)
    assert [result["found"] for result in found[1:]] == [2, 2]
    for _ in range(500):
        if engine._graph_ready:
            break
        await asyncio.sleep(0.01)
    assert engine._graph_ready


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["delete", "add", "replace"])
async def test_a_changed_document_does_not_wait_for_a_paused_graph(rebuild_with_a_graph, monkeypatch, change):
    case, engine = rebuild_with_a_graph, rebuild_with_a_graph.engine
    store, asked, leave = engine._docs, asyncio.Event(), asyncio.Event()

    async def answer(*args, **kwargs):
        assert await engine.query(QUESTION)
        asked.set()
        await leave.wait()
        return {}

    monkeypatch.setattr(case.orchestrator, "_answer_screened", answer)
    build = await case.start()
    question = asyncio.create_task(case.orchestrator.answer(QUESTION))
    try:
        await asyncio.wait_for(asked.wait(), 2)
        case.release.set()
        await asyncio.sleep(0.2)
        assert not build.done()
        engine._config.graph = False  # Only the graph under way is of interest here.
        if change == "delete":
            store.delete("desk")
            step = engine.build
        else:
            doc = Document("desk" if change == "replace" else "new", "Desk hours" if change == "replace" else "New",
                           "Book renewal moved to the harbour.", {})
            store.upsert(doc)

            def step():
                engine.index_documents([doc])
        await asyncio.wait_for(asyncio.to_thread(step), 4)
        await asyncio.wait_for(build, 2)
        assert len(case.calls) == 1 and engine._graph_rag is None
        texts = " ".join(result.chunk_text for result in await asyncio.wait_for(engine.query("renewal harbour desk nine"), 2))
        assert ("harbour" in texts) == (change != "delete")
        assert ("opens at nine" in texts) == (change == "add")
    finally:
        case.release.set()
        leave.set()
        await asyncio.gather(question, return_exceptions=True)
