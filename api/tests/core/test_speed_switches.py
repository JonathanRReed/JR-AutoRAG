"""Tests for speed switches (v2) and removal of unused extract_knowledge_strips."""

from __future__ import annotations

from typing import Any

import pytest

from app.core import retrieval_evaluator
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.providers import ProviderFactory
from app.core.retrieval_evaluator import EvaluationResult, RetrievalVerdict
from app.core.smart_planner import Planner
from app.core.telemetry import TelemetryStore
from app.schemas.config import AppConfig, RetrievalDefaults


def _classify_call(messages: list[dict[str, Any]]) -> str:
    system = messages[0]["content"] if messages else ""
    user = messages[-1]["content"] if messages else ""
    if "Strategic Query Planner" in system:
        return "planner"
    if "query analyzer" in system:
        return "gate"
    if "retrieval quality evaluator" in system:
        return "evaluator"
    if "Continue the answer after:" in user:
        return "rewrite"
    return "generation"


class _CountingStubProvider:
    def __init__(
        self,
        answer_text: str = "Alpha service starts at 08:00 every Monday and operates through Friday evening [1].",
        rewrite_text: str = "Cloud subscriptions drove the revenue growth in 2025 [2].",
    ) -> None:
        self.answer_text = answer_text
        self.rewrite_text = rewrite_text
        self.calls: list[dict[str, Any]] = []

    def _reply(self, role: str) -> str:
        if role == "planner":
            return "TYPE: factual\nSUB_QUERIES: none\nKEY_TERMS: alpha\nCOMPLEXITY: low"
        if role == "gate":
            return "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: document question"
        if role == "evaluator":
            return "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: ok\nRELEVANT_PARTS: none\nSUGGESTED_QUERY: none"
        if role == "rewrite":
            return self.rewrite_text
        return self.answer_text

    async def chat(self, messages, **kwargs):
        msg_list = list(messages)
        role = _classify_call(msg_list)
        self.calls.append({"method": "chat", "role": role, "messages": msg_list, "kwargs": dict(kwargs)})
        return self._reply(role)

    async def complete(self, prompt, **kwargs):
        return await self.chat([{"role": "user", "content": prompt}], **kwargs)

    async def chat_stream(self, messages, **kwargs):
        msg_list = list(messages)
        role = _classify_call(msg_list)
        self.calls.append({"method": "chat_stream", "role": role, "messages": msg_list, "kwargs": dict(kwargs)})
        yield self._reply(role)

    @property
    def roles(self) -> list[str]:
        return [c["role"] for c in self.calls]


def _build_pipeline(
    tmp_path,
    monkeypatch,
    docs: list[tuple[str, str]] | None = None,
    *,
    provider: Any = None,
    **retrieval_overrides: Any,
):
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)
    monkeypatch.setattr("app.core.orchestrator.new_boundary", lambda: "FIXED_BOUNDARY")
    monkeypatch.setattr("app.core.retrieval_evaluator.new_boundary", lambda: "FIXED_BOUNDARY")

    store = DocumentStore(tmp_path / "documents.db")
    doc_ids = []
    for title, text in (
        docs
        or [
            ("Alpha Guide", "Alpha service starts at 08:00 every Monday and operates through Friday evening."),
            ("Alpha Schedule", "Alpha service maintenance runs on Sunday night after Monday schedule publication."),
        ]
    ):
        doc_ids.append(store.add(title=title, text=text).id)
    engine = HybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="",
            use_reranking=False,
            recency_weight=0.0,
            chunking_strategy=ChunkingStrategy.FIXED,
            rerank_top_k=5,
        ),
        persist_path=None,
    )
    engine._cache_manager = CacheManager()
    engine.build()

    defaults = dict(
        embedding_model="",
        use_reranking=False,
        dense_k=2,
        sparse_k=2,
        rerank_pool=5,
        top_n=5,
        planner_mode="smart",
        multi_resolution=False,
        compression=False,
        enforce_evidence_contract=False,
        flare_generation=False,
    )
    defaults.update(retrieval_overrides)
    config = AppConfig(retrieval=RetrievalDefaults(**defaults))
    orchestrator = Orchestrator(
        Planner(config),
        engine,
        Gatherer(engine),
        ProviderFactory(),
        TelemetryStore(tmp_path / "traces.json"),
    )
    orchestrator.rebuild(config)
    stub = provider or _CountingStubProvider()
    orchestrator._provider = stub
    orchestrator._planner.set_provider(stub)
    return orchestrator, stub, doc_ids


@pytest.mark.asyncio
async def test_unused_extract_knowledge_strips_and_dataclass_removed(tmp_path, monkeypatch):
    assert not hasattr(retrieval_evaluator, "KnowledgeStrip")
    assert not hasattr(retrieval_evaluator.RetrievalEvaluator, "extract_knowledge_strips")

    orch, _, _ = _build_pipeline(tmp_path, monkeypatch)

    async def ambiguous_eval(query, chunks, prov=None, shown_letters=2000):
        return EvaluationResult(verdict=RetrievalVerdict.AMBIGUOUS, confidence=0.5, reasoning="ambiguous")

    monkeypatch.setattr(orch._retrieval_evaluator, "evaluate", ambiguous_eval)
    result = await orch.answer("When does Alpha service start on Monday?")
    gatherer_step = next(s for s in result["steps"] if s["name"] == "gatherer")
    for iteration in gatherer_step["details"]["iterations"]:
        assert "knowledge_strips_extracted" not in iteration


@pytest.mark.asyncio
async def test_use_llm_gate_switch_uses_rules_and_drops_gate_call(tmp_path, monkeypatch):
    assert RetrievalDefaults().use_llm_gate is True

    orch_default, stub_default, _ = _build_pipeline(tmp_path / "default", monkeypatch)
    await orch_default.answer("When does Alpha service start on Monday?")
    assert stub_default.roles == ["planner", "gate", "evaluator", "generation"]

    orch_rules, stub_rules, _ = _build_pipeline(tmp_path / "rules", monkeypatch, use_llm_gate=False)
    await orch_rules.answer("When does Alpha service start on Monday?")
    assert stub_rules.roles == ["planner", "evaluator", "generation"]
    assert len(stub_rules.calls) == len(stub_default.calls) - 1

    orch_hi, stub_hi, _ = _build_pipeline(tmp_path / "hi", monkeypatch, use_llm_gate=False)
    res_hi = await orch_hi.answer("hello")
    assert "gate" not in stub_hi.roles
    assert res_hi["metrics"]["mode"] == "direct_no_retrieval"


@pytest.mark.asyncio
async def test_use_llm_evaluator_switch_uses_rules_and_drops_evaluator_call(tmp_path, monkeypatch):
    assert RetrievalDefaults().use_llm_evaluator is True

    orch_default, stub_default, _ = _build_pipeline(tmp_path / "default", monkeypatch)
    await orch_default.answer("When does Alpha service start on Monday?")
    assert stub_default.roles == ["planner", "gate", "evaluator", "generation"]

    orch_rules, stub_rules, _ = _build_pipeline(tmp_path / "rules", monkeypatch, use_llm_evaluator=False)
    heuristic_calls = {"n": 0}
    orig_heuristic = orch_rules._retrieval_evaluator.evaluate_heuristic

    def spy_heuristic(query, chunks):
        heuristic_calls["n"] += 1
        return orig_heuristic(query, chunks)

    monkeypatch.setattr(orch_rules._retrieval_evaluator, "evaluate_heuristic", spy_heuristic)

    await orch_rules.answer("When does Alpha service start on Monday?")
    assert stub_rules.roles == ["planner", "gate", "generation"]
    assert len(stub_rules.calls) == len(stub_default.calls) - 1
    assert heuristic_calls["n"] == 1
