"""Move the clock between calls. No sleeps or live providers."""

import time
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_answer_confidence import FakeProvider, _pipeline_with_contract

from app.schemas.config import RetrievalDefaults

QUESTION = "How do I get a refund approved?"


@pytest.fixture
def clock(monkeypatch):
    real = time.perf_counter
    offset = [0]
    monkeypatch.setattr(time, "perf_counter", lambda: real() + offset[0])

    def advance(seconds=121):
        offset[0] += seconds

    return advance


def skipped(result):
    return {step["name"] for step in result["steps"]
            if step["status"] == "skipped" and step["details"].get("reason") == "answer_time_limit"}


def test_setting():
    assert RetrievalDefaults().answer_time_limit_seconds == 120
    assert RetrievalDefaults(answer_time_limit_seconds=35).answer_time_limit_seconds == 35
    with pytest.raises(ValidationError):
        RetrievalDefaults(answer_time_limit_seconds=0)


@pytest.mark.asyncio
async def test_generation_finishes_and_all_checks_still_apply(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider("Refunds need a signature [99]."))
    pipeline._config.retrieval.self_rag_critic = True
    check = pipeline._evidence_contract.verify_answer
    reflect = pipeline._reflector.reflect
    calls = []

    def suggest(*args):
        result = check(*args)
        result.suggested_retrievals = ["refunds"]
        return result

    def retry(**kwargs):
        result = reflect(**kwargs)
        result.should_retry = True
        return result

    monkeypatch.setattr(pipeline._evidence_contract, "verify_answer", suggest)
    monkeypatch.setattr(pipeline._reflector, "reflect", retry)
    chat = pipeline._provider.chat

    async def slow(messages, **kwargs):
        calls.append(messages)
        if "generation" in stages:
            clock()
        return await chat(messages, **kwargs)

    stages = []
    pipeline._provider.chat = slow
    result = await pipeline.answer(QUESTION, on_stage=stages.append)
    assert {"evidence_contract_retry", "citation_repair", "self_rag", "retrieval_retry"} <= skipped(result)
    assert "Refunds need a signature" in result["answer"]
    assert "could not be verified" in result["answer"]
    assert result["confidence"]["overall"] <= 0.7
    assert result["confidence"]["evidence_contract_pass"] is False
    assert result["confidence"]["hallucination_pass"] is True
    assert result["metrics"]["answer_confidence"] == result["confidence"]["overall"]
    assert len([s for s in stages if s.startswith("generation")]) == 1
    assert not any("citation repair assistant" in str(call) for call in calls)
    assert "answer_time_limit" in pipeline.export_trace_json()


@pytest.mark.asyncio
async def test_time_before_first_draft_counts_but_generation_still_runs(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    cfg = pipeline._config.retrieval
    cfg.self_rag_critic = True
    cfg.thinking_outline_mode = "sync"
    cfg.answer_time_limit_seconds = 3
    stages = []
    original = pipeline._answer_screened

    async def slow_start(*args, **kwargs):
        clock(4)
        return await original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_answer_screened", slow_start)
    result = await pipeline.answer(QUESTION, on_stage=stages.append)
    assert "generation" in stages
    assert "ZX-99" in result["answer"]
    assert {"thinking", "self_rag"} <= skipped(result)


@pytest.mark.asyncio
async def test_budget_rechecked_between_repair_calls(tmp_path, monkeypatch, clock):
    provider = FakeProvider("A refund requires a signature [99].")
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    chat = provider.chat
    repairs = []

    async def slow(messages, **kwargs):
        if "citation repair assistant" in messages[0]["content"]:
            repairs.append(True)
            clock()
        return await chat(messages, **kwargs)

    provider.chat = slow
    result = await pipeline.answer(QUESTION)
    assert len(repairs) == 1
    assert "citation_repair" in skipped(result)
    assert result["confidence"]["overall"] <= 0.7


@pytest.mark.asyncio
async def test_budget_rechecked_after_retry_search(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    reflect = pipeline._reflector.reflect

    def retry(**kwargs):
        result = reflect(**kwargs)
        result.should_retry = True
        return result

    monkeypatch.setattr(pipeline._reflector, "reflect", retry)
    stages = []

    def stage(name):
        stages.append(name)
        if name == "retrieval_retry":
            clock()

    result = await pipeline.answer(QUESTION, on_stage=stage)
    assert "retrieval_retry" in stages and "generation_retry" not in stages
    assert "generation_retry" in skipped(result)
    assert result["sources"] and result["chunks"] and "ZX-99" in result["answer"]


@pytest.mark.asyncio
@pytest.mark.parametrize("expire_at", ["generation", "search"])
async def test_sentence_rewrites_stop_without_truncation(tmp_path, monkeypatch, clock, expire_at):
    provider = FakeProvider("A refund request must be signed by the customer [1]. The finance team approves it [1].")
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    pipeline._config.retrieval.flare_generation = True
    monkeypatch.setattr(pipeline._flare_generator._monitor, "should_trigger", lambda signal: True)
    stages, rewrites = [], []
    chat = provider.chat
    query = pipeline._retrieval.query

    async def slow(messages, **kwargs):
        if "Continue the answer after" in str(messages):
            rewrites.append(True)
        if "generation" in stages and expire_at == "generation":
            clock()
        return await chat(messages, **kwargs)

    async def retrieve(*args, **kwargs):
        results = await query(*args, **kwargs)
        if "generation" in stages and expire_at == "search":
            clock()
        return results

    provider.chat = slow
    monkeypatch.setattr(pipeline._retrieval, "query", retrieve)
    tokens = []
    result = await pipeline.answer(QUESTION, on_stage=stages.append, on_token=tokens.append)
    assert not rewrites
    assert "sentence_rewrite" in skipped(result)
    assert "finance team approves it" in result["answer"] and "finance team approves it" in "".join(tokens)


@pytest.mark.asyncio
async def test_no_more_search_rounds_after_first_evaluation(tmp_path, monkeypatch, clock):
    from app.core.retrieval_evaluator import RetrievalVerdict

    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    calls = []

    async def evaluate(*args, **kwargs):
        calls.append(True)
        clock()
        return SimpleNamespace(verdict=RetrievalVerdict.AMBIGUOUS, confidence=0.1, suggested_query="other", reasoning="")

    monkeypatch.setattr(pipeline._retrieval_evaluator, "evaluate", evaluate)
    monkeypatch.setattr(pipeline._retrieval_evaluator, "generate_clarification_queries", lambda *a: ["refunds"])
    result = await pipeline.answer(QUESTION)
    assert len(calls) == 1 and "further_search" in skipped(result)
    assert "ZX-99" in result["answer"]


@pytest.mark.asyncio
async def test_inside_budget_keeps_retries_without_extra_trace(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider("A refund requires a signature [99]."))
    result = await pipeline.answer(QUESTION, on_stage=lambda name: clock(1) if name == "generation" else None)
    assert not skipped(result)
    assert next(step for step in result["steps"] if step["name"] == "citation_verification")["details"]["repair_attempts"] == 2


@pytest.mark.asyncio
async def test_expiry_between_targeted_searches_keeps_the_first_checked_sources(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    verify = pipeline._evidence_contract.verify_answer
    gather = pipeline._gatherer.gather
    calls = []

    def suggest(*args):
        outcome = verify(*args)
        outcome.suggested_retrievals = ["first extra", "second extra"]
        return outcome

    async def slow(query, *args, **kwargs):
        if query.endswith("extra"):
            clock()
            calls.append(query)
        return await gather(query, *args, **kwargs)

    monkeypatch.setattr(pipeline._evidence_contract, "verify_answer", suggest)
    monkeypatch.setattr(pipeline._gatherer, "gather", slow)
    result = await pipeline.answer(QUESTION)
    assert calls == ["first extra"]
    assert "evidence_contract_retry" in skipped(result)
    assert result["chunks"] and result["sources"]
    assert result["confidence"]["capped_by"] == ["evidence_contract"]
    assert result["metrics"]["cache_write_skipped"] == "answer_time_limit"
