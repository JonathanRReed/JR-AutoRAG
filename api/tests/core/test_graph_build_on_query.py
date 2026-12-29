"""Graph and hierarchy builds triggered by a query (issue #185).

`GraphRAG.build_from_chunks` reports progress with four arguments
(stage, done, total, detail). The query path used to pass a three-argument
lambda, so the first chunk that finished extraction raised TypeError and the
on-demand graph build failed.
"""

from __future__ import annotations

import pytest

from app.core.artifact_builder import ArtifactBuilder, ArtifactState
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import Document, DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.planner import Planner
from app.core.providers import ProviderFactory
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
    base_url = "http://127.0.0.1:9"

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

    orchestrator._artifact_builder = ArtifactBuilder(tmp_path / "artifacts")
    advance = ArtifactState.advance

    def record(self, stage, done, total, detail=None):
        events.append({"stage": stage, "detail": detail or ""})
        advance(self, stage, done, total, detail)

    monkeypatch.setattr(ArtifactState, "advance", record)
    result = await orchestrator.answer(QUESTION)
    QueryResponse(**result)

    step = _step(result, "graph_build")
    assert step["status"] == "skipped" and step["details"]["reason"] == "background", step
    await orchestrator._graph_task
    status = orchestrator.get_artifact_build_status()["graph_rag"]
    assert status["status"] == "ready"
    assert status["item_count"] >= 2
    assert status["passages_done"] == status["passages_total"] > 0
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
