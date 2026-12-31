"""Confidence must not read high when a verification check failed (issue #170)."""

from types import SimpleNamespace

import pytest

from app.core.answer_confidence import (
    EVIDENCE_CONTRACT_FAIL_CAP,
    HALLUCINATION_ERROR_CAP,
    HALLUCINATION_FAIL_CAP,
    build_confidence_block,
    cap_confidence,
    recap_cached_confidence,
    recap_cached_result,
)
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.planner import Planner
from app.core.providers import ProviderError, ProviderFactory
from app.core.telemetry import TelemetryStore
from app.schemas.config import AppConfig, RetrievalDefaults

# Console bands from src/components/features/ConfidenceIndicator.tsx.
HIGH_BAND = 0.8
MEDIUM_BAND = 0.5


def test_caps_sit_inside_the_console_bands():
    assert HALLUCINATION_FAIL_CAP < MEDIUM_BAND
    assert MEDIUM_BAND <= EVIDENCE_CONTRACT_FAIL_CAP < HIGH_BAND


@pytest.mark.parametrize(
    ("hallucination_pass", "contract_pass", "expected", "expected_capped_by"),
    [
        (True, True, 1.0, []),
        (None, None, 1.0, []),
        (True, False, EVIDENCE_CONTRACT_FAIL_CAP, ["evidence_contract"]),
        (None, False, EVIDENCE_CONTRACT_FAIL_CAP, ["evidence_contract"]),
        (False, True, HALLUCINATION_FAIL_CAP, ["hallucination_check"]),
        (False, None, HALLUCINATION_FAIL_CAP, ["hallucination_check"]),
        (False, False, HALLUCINATION_FAIL_CAP, ["hallucination_check"]),
    ],
)
def test_cap_confidence_matrix(hallucination_pass, contract_pass, expected, expected_capped_by):
    overall, capped_by = cap_confidence(
        1.0, hallucination_pass=hallucination_pass, evidence_contract_pass=contract_pass,
    )
    assert overall == expected
    assert capped_by == expected_capped_by


def test_crashed_hallucination_check_caps_to_medium():
    overall, capped_by = cap_confidence(
        1.0, hallucination_pass=None, evidence_contract_pass=None, hallucination_check_error=True,
    )
    assert overall == HALLUCINATION_ERROR_CAP
    assert MEDIUM_BAND <= overall < HIGH_BAND
    assert capped_by == ["hallucination_check_error"]


def test_cap_does_not_raise_a_low_score():
    overall, capped_by = cap_confidence(0.3, hallucination_pass=False, evidence_contract_pass=False)
    assert overall == 0.3
    assert capped_by == []


def test_block_reports_uncapped_score_and_keeps_existing_keys():
    block = build_confidence_block(
        reflection_confidence=1.0,
        factors={"retrieval": 1.0, "generation": 1.0, "citation": 1.0},
        hallucination_pass=True,
        evidence_contract_pass=False,
    )
    assert block["decision_score"] == EVIDENCE_CONTRACT_FAIL_CAP
    assert block["overall"] == 0.5
    assert block["uncapped"] == 1.0
    assert block["capped_by"] == ["evidence_contract"]
    assert block["hallucination_pass"] is True
    assert block["evidence_contract_pass"] is False
    assert block["factors"] == {"retrieval": 1.0, "generation": 1.0, "citation": 1.0}


def test_block_without_generator_is_zero_with_reason():
    block = build_confidence_block(
        reflection_confidence=1.0,
        factors={},
        hallucination_pass=True,
        evidence_contract_pass=None,
        no_generator_reason="No provider configured.",
    )
    assert block["overall"] == 0.0
    assert block["uncapped"] == 1.0
    assert block["capped_by"] == ["no_generator"]
    assert block["reason"] == "No provider configured."


def test_cached_block_from_before_caps_is_recapped():
    old = {
        "overall": 1.0,
        "factors": {"retrieval": 1.0},
        "hallucination_pass": True,
        "evidence_contract_pass": False,
    }
    block = recap_cached_confidence(old)
    assert block["decision_score"] == EVIDENCE_CONTRACT_FAIL_CAP
    assert block["overall"] == 0.5
    assert block["capped_by"] == ["evidence_contract"]
    already = build_confidence_block(reflection_confidence=0.9, factors={})
    assert recap_cached_confidence(already) is already


def test_cached_result_metrics_follow_the_recapped_score():
    cached = {
        "answer": "old answer",
        "confidence": {
            "overall": 1.0,
            "factors": {},
            "hallucination_pass": True,
            "evidence_contract_pass": False,
        },
        "metrics": {"answer_confidence": 1.0, "chunks": 3},
    }
    result = recap_cached_result(cached)
    assert result["confidence"]["decision_score"] == EVIDENCE_CONTRACT_FAIL_CAP
    assert result["confidence"]["overall"] == 0.5
    assert result["metrics"]["answer_confidence"] == 0.5
    assert result["metrics"]["chunks"] == 3


def test_cached_result_without_confidence_is_untouched():
    cached = {"answer": "direct answer", "metrics": {"answer_confidence": 0.9}}
    assert recap_cached_result(cached) == {"answer": "direct answer", "metrics": {"answer_confidence": 0.9}}


class FakeProvider:
    def __init__(self, answer="The refund is approved with code ZX-99 [1].", error=False):
        self.answer = answer
        self.error = error

    async def chat(self, messages, **kwargs):
        if self.error:
            raise ProviderError("boom")
        return self.answer

    async def complete(self, prompt, **kwargs):
        return await self.chat([])

    async def chat_stream(self, messages, **kwargs):
        raise NotImplementedError
        yield  # pragma: no cover


def answer_pipeline(tmp_path, monkeypatch, *, enforce_evidence_contract):
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)
    store = DocumentStore(tmp_path / "documents.db")
    store.add(title="Refund policy", text="Refunds are approved by the finance team after a signed request.")
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, rerank_top_k=5,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    config = AppConfig(retrieval=RetrievalDefaults(
        embedding_model="", use_reranking=False, dense_k=1, sparse_k=1,
        rerank_pool=5, top_n=1, planner_mode="simple", multi_resolution=False,
        enforce_evidence_contract=enforce_evidence_contract, flare_generation=False,
    ))
    orchestrator = Orchestrator(Planner(config), engine, Gatherer(engine),
                                ProviderFactory(), TelemetryStore(tmp_path / "traces.json"))
    orchestrator.rebuild(config)
    return orchestrator


def _pipeline_with_contract(tmp_path, monkeypatch, provider):
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=True)
    pipeline._provider = provider

    def passing_firewall(answer, chunks, query):
        return SimpleNamespace(
            verified_claims=1, total_claims=1, pass_rate=1.0, flagged_claims=[],
            details={"meets_threshold": True}, cleaned_answer=answer, original_answer=answer,
        )

    def failing_contract(answer, chunks):
        return SimpleNamespace(
            coverage_ratio=0.0, pass_threshold=False, verified_claims=[],
            unsupported_claims=["claim"], suggested_retrievals=[],
        )

    def perfect_reflection(answer, query, chunks, context_used):
        return SimpleNamespace(
            quality=SimpleNamespace(value="excellent"), confidence=1.0,
            issues=[], suggestions=[], should_retry=False,
        )

    monkeypatch.setattr(pipeline._hallucination_firewall, "verify", passing_firewall)
    monkeypatch.setattr(pipeline._evidence_contract, "verify_answer", failing_contract)
    monkeypatch.setattr(pipeline._reflector, "reflect", perfect_reflection)
    return pipeline


@pytest.mark.asyncio
async def test_failed_evidence_contract_caps_overall_below_high(tmp_path, monkeypatch):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())

    result = await pipeline.answer("How do I get a refund approved?")

    confidence = result["confidence"]
    assert confidence["evidence_contract_pass"] is False
    assert confidence["hallucination_pass"] is True
    assert confidence["overall"] < HIGH_BAND
    assert confidence["uncapped"] == 1.0
    assert confidence["capped_by"] == ["evidence_contract"]
    assert result["metrics"]["answer_confidence"] == confidence["overall"]


def test_block_without_generator_is_named_even_when_the_score_is_already_zero():
    block = build_confidence_block(reflection_confidence=0.0, factors={}, no_generator_reason="No provider configured.")
    assert block["overall"] == 0.0
    assert block["capped_by"] == ["no_generator"]


@pytest.mark.asyncio
async def test_provider_error_fallback_reports_zero(tmp_path, monkeypatch):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider(error=True))

    result = await pipeline.answer("How do I get a refund approved?")

    assert result["confidence"]["overall"] == 0.0
    assert "no_generator" in result["confidence"]["capped_by"]
    assert result["confidence"]["reason"]


@pytest.mark.asyncio
async def test_no_provider_fallback_reports_zero(tmp_path, monkeypatch):
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    assert pipeline._provider is None

    result = await pipeline.answer("How are refunds approved?")

    assert result["answer"].startswith("(No provider configured.)")
    confidence = result["confidence"]
    assert confidence["overall"] == 0.0
    assert confidence["capped_by"][-1] == "no_generator"
    assert confidence["reason"]
    assert result["metrics"]["answer_confidence"] == 0.0


@pytest.mark.asyncio
async def test_crashed_hallucination_check_is_no_result_not_a_pass(tmp_path, monkeypatch):
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    pipeline._provider = FakeProvider()

    def crashing_firewall(answer, chunks, query):
        raise RuntimeError("firewall unavailable")

    def perfect_reflection(answer, query, chunks, context_used):
        return SimpleNamespace(
            quality=SimpleNamespace(value="excellent"), confidence=1.0,
            issues=[], suggestions=[], should_retry=False,
        )

    monkeypatch.setattr(pipeline._hallucination_firewall, "verify", crashing_firewall)
    monkeypatch.setattr(pipeline._reflector, "reflect", perfect_reflection)

    result = await pipeline.answer("How do I get a refund approved?")

    assert result["metrics"]["firewall_pass_rate"] is None
    verification = [s for s in result["steps"] if s["name"] == "verification"]
    assert verification and verification[0]["status"] == "failed"
    assert verification[0]["details"]["pass_rate"] is None
    confidence = result["confidence"]
    assert confidence["hallucination_pass"] is None
    assert confidence["capped_by"] == ["hallucination_check_error"]
    assert confidence["decision_score"] == HALLUCINATION_ERROR_CAP
    assert confidence["overall"] == 0.5


@pytest.mark.parametrize("legacy", [True, False])
def test_display_ceiling_survives_cache_reads_without_changing_the_answer(legacy):
    block = {"overall": 1.0, "factors": {"generation": 1.0}, "hallucination_pass": True}
    if not legacy:
        block.update(uncapped=1.0, capped_by=[], evidence_contract_pass=True)
    cached = {
        "answer": "The desk opens on Monday [1].",
        "sources": [{"id": "desk", "score": 0.95}],
        "confidence": block,
        "metrics": {"answer_confidence": 1.0},
    }
    for _ in range(2):
        result = recap_cached_result(cached)
        assert result["confidence"]["overall"] == 0.5 and result["confidence"]["measured"] is False
        assert result["metrics"]["answer_confidence"] == 0.5
        assert result["confidence"]["decision_score"] == 1.0
        assert result["confidence"]["uncapped"] == 1.0
        assert result["answer"] == "The desk opens on Monday [1]."
        assert result["sources"] == [{"id": "desk", "score": 0.95}]


@pytest.mark.parametrize(("score", "shown"), [(1.0, 0.7), (0.5, 0.5), (0.3, 0.3)])
def test_measured_model_ceiling_never_raises_a_score(score, shown):
    block = build_confidence_block(
        reflection_confidence=score, factors={}, hallucination_pass=True,
        generator_model="gemma4:e4b",
    )
    assert block["overall"] == shown and block["measured"]
    assert block["decision_score"] == score
    assert block["uncapped"] == score
    assert block["capped_by"] == []
    assert recap_cached_confidence(block, generator_model="gemma4:e4b") == block
