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
    for seconds in (0, 10, 3600):
        assert RetrievalDefaults(answer_time_limit_seconds=seconds).answer_time_limit_seconds == seconds
    for seconds in (-1, 1, 9, 3601, 10**400):
        with pytest.raises(ValidationError):
            RetrievalDefaults(answer_time_limit_seconds=seconds)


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
    cfg.answer_time_limit_seconds = 10
    stages = []
    original = pipeline._answer_screened

    async def slow_start(*args, **kwargs):
        clock(11)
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


def finished(result):
    assert result["answer"].strip()
    assert all(step["status"] != "running" for step in result["steps"])
    assert result["metrics"]["answer_confidence"] == result["confidence"]["overall"]


@pytest.mark.asyncio
async def test_refusal_survives_expiry_after_search(tmp_path, monkeypatch, clock):
    provider = FakeProvider()
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    pipeline._config.retrieval.abstain_when_unverified = True
    gather = pipeline._gatherer.gather
    calls = []

    async def search(*args, **kwargs):
        result = await gather(*args, **kwargs)
        clock()
        return result

    async def chat(messages, **kwargs):
        if "retrieval quality evaluator" in messages[0]["content"]:
            calls.append("evaluate")
            return "VERDICT: INCORRECT\nCONFIDENCE: 0.99"
        return provider.answer

    monkeypatch.setattr(pipeline._gatherer, "gather", search)
    provider.chat = chat
    result = await pipeline.answer(QUESTION)
    assert calls == ["evaluate"]
    assert result["confidence"]["abstained"]
    pipeline._config.retrieval.answer_time_limit_seconds = 0
    control = await pipeline.answer(QUESTION)
    assert control["confidence"]["abstained"]
    assert result["confidence"]["overall"] == control["confidence"]["overall"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["generation_contract_retry_1", "generation_contract_retry_2",
                                   "generation_retry", "citation_verification"])
@pytest.mark.parametrize("replacement", ["   ", "A different unsupported claim [97]."])
async def test_late_replacement_keeps_better_draft(tmp_path, monkeypatch, clock, stage, replacement):
    original = "A signed request is needed [1]."
    if stage == "citation_verification":
        original = "A signed request is needed [99]."
    provider = FakeProvider(original)
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    verify = pipeline._evidence_contract.verify_answer
    reflect = pipeline._reflector.reflect
    firewall = pipeline._hallucination_firewall.verify
    stages = []
    gather = pipeline._gatherer.gather

    async def search(*args, **kwargs):
        bundle = await gather(*args, **kwargs)
        if "generation" in stages:
            for chunk in bundle.chunks:
                chunk.id = "later-passage"
        return bundle

    def check(answer, chunks):
        result = verify(answer, chunks)
        result.coverage_ratio = 0.5 if answer.startswith("A signed") else 0
        if stage.startswith("generation_contract"):
            result.suggested_retrievals = ["signed request"]
        return result

    def review(**kwargs):
        result = reflect(**kwargs)
        result.should_retry = stage == "generation_retry"
        return result

    def claims(answer, chunks, query):
        result = firewall(answer, chunks, query)
        result.claim_verifications = [{"claim": answer}]
        return result

    async def chat(messages, **kwargs):
        if stages[-1] == stage:
            clock()
            return replacement.replace("[97]", "[1]") if stage == "citation_verification" else replacement
        return original

    provider.chat = chat
    monkeypatch.setattr(pipeline._evidence_contract, "verify_answer", check)
    monkeypatch.setattr(pipeline._reflector, "reflect", review)
    monkeypatch.setattr(pipeline._hallucination_firewall, "verify", claims)
    monkeypatch.setattr(pipeline._gatherer, "gather", search)
    result = await pipeline.answer(QUESTION, on_stage=stages.append)
    assert stage in stages
    finished(result)
    assert original in result["answer"]
    assert result["claim_verifications"][0]["claim"].startswith("A signed request")
    assert [s["id"] for s in result["sources"]] == [c["id"] for c in result["chunks"]]
    assert "later-passage" not in {s["id"] for s in result["sources"]}
    assert result["confidence"]["overall"] <= 0.7
    assert result["metrics"]["cache_write_skipped"] == "answer_time_limit"
    if stage == "citation_verification":
        assert "could not be verified" in result["answer"]
    stages.clear()
    pipeline._config.retrieval.answer_time_limit_seconds = 0
    control = await pipeline.answer(QUESTION, on_stage=stages.append)
    assert "generation" in stages
    assert result["confidence"]["overall"] <= control["confidence"]["overall"]


@pytest.mark.asyncio
async def test_zero_disables_deadline(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    pipeline._config.retrieval.answer_time_limit_seconds = 0
    pipeline._config.retrieval.thinking_outline_mode = "sync"
    result = await pipeline.answer(QUESTION, on_stage=lambda name: clock(5000) if name == "generation" else None)
    finished(result)
    assert not skipped(result)


@pytest.mark.asyncio
async def test_queued_outline_checks_time_when_it_runs(tmp_path, monkeypatch, clock):
    provider = FakeProvider()
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    pipeline._config.retrieval.thinking_outline_mode = "async"
    outlines = []

    async def chat(messages, **kwargs):
        if "answer outline" in messages[0]["content"]:
            outlines.append(True)
        return provider.answer

    provider.chat = chat
    result = await pipeline.answer(QUESTION, on_stage=lambda name: clock() if name == "generation" else None)
    finished(result)
    assert not outlines
    assert "thinking" in skipped(result)


@pytest.mark.asyncio
async def test_only_first_search_after_routing(tmp_path, monkeypatch, clock):
    from dataclasses import replace

    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    cfg = pipeline._config.retrieval
    cfg.graph = True
    cfg.raptor = True
    cfg.multi_resolution = True
    plan = pipeline._planner.plan(QUESTION)
    plan.steps.append(replace(plan.steps[0], query="extra variant"))
    monkeypatch.setattr(pipeline._planner, "plan", lambda query: plan)
    gather = pipeline._gatherer.gather
    calls = []

    async def search(query, *args, **kwargs):
        calls.append(query)
        return await gather(query, *args, **kwargs)

    async def build(**kwargs):
        calls.append("graph")

    monkeypatch.setattr(pipeline._gatherer, "gather", search)
    monkeypatch.setattr(pipeline, "_ensure_graph_context", build)
    result = await pipeline.answer(QUESTION, on_stage=lambda name: clock() if name == "routing" else None)
    finished(result)
    assert calls == [QUESTION]
    assert {"graph_build", "query_variant", "references", "table_search"} <= skipped(result)
    assert result["metrics"]["cache_write_skipped"] == "answer_time_limit"


@pytest.mark.asyncio
async def test_build_stops_before_summaries(tmp_path, monkeypatch, clock):
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    pipeline._config.retrieval.graph = True
    calls = []

    async def extract(self, *args, **kwargs):
        calls.append("extract")
        clock()
        if kwargs["should_continue"]():
            calls.append("next passage")

    async def summarize(*args, **kwargs):
        calls.append("summarize")

    monkeypatch.setattr("app.core.orchestrator.GraphRAG.build_from_chunks", extract)
    monkeypatch.setattr("app.core.orchestrator.GraphRAG.summarize_communities", summarize)
    result = await pipeline.answer(QUESTION)
    finished(result)
    assert calls == ["extract"]
    assert not pipeline._graph_ready
    assert "graph_build" in skipped(result)


@pytest.mark.asyncio
async def test_second_retry_gets_its_own_verdict(tmp_path, monkeypatch, clock):
    provider = FakeProvider()
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    stages = []
    verify = pipeline._evidence_contract.verify_answer

    def check(answer, chunks):
        result = verify(answer, chunks)
        result.suggested_retrievals = ["refunds"]
        if answer.startswith("Finance"):
            result.coverage_ratio = 1
            result.pass_threshold = True
        return result

    async def chat(messages, **kwargs):
        if stages[-1] == "generation_contract_retry_2":
            clock()
            return "Finance approves refunds [1]."
        return provider.answer

    monkeypatch.setattr(pipeline._evidence_contract, "verify_answer", check)
    provider.chat = chat
    result = await pipeline.answer(QUESTION, on_stage=stages.append)
    finished(result)
    assert result["answer"] == "Finance approves refunds [1]."
    assert result["confidence"]["evidence_contract_pass"] is True


@pytest.mark.asyncio
async def test_no_comparison_refill_after_search(tmp_path, monkeypatch, clock):
    from app.core.smart_planner import QueryType

    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    plan = pipeline._planner.plan(QUESTION)
    plan.query_type = QueryType.COMPARATIVE
    monkeypatch.setattr(pipeline._planner, "plan", lambda query: plan)
    gather = pipeline._gatherer.gather
    calls = []

    async def search(*args, **kwargs):
        calls.append(kwargs["document_ids"])
        result = await gather(*args, **kwargs)
        clock()
        return result

    monkeypatch.setattr(pipeline._gatherer, "gather", search)
    ids = [pipeline._chunk_records[0][0], "other"]
    result = await pipeline.answer(QUESTION, document_ids=ids)
    finished(result)
    assert calls == [ids]
    assert "comparison_search" in skipped(result)


@pytest.mark.asyncio
async def test_no_refill_when_screening_runs_out_of_time(tmp_path, monkeypatch, clock):
    from app.core.answer_budget import AnswerBudget, current

    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    calls = []

    def screen(chunks):
        calls.append(len(chunks))
        clock()
        return []

    monkeypatch.setattr(pipeline._gatherer._source_screener, "screen_chunks", screen)
    token = current.set(AnswerBudget(time.perf_counter() + 120))
    try:
        result = await pipeline._gatherer.gather(QUESTION, top_k=1)
        assert not result.chunks
        assert calls == [1]
    finally:
        current.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("expire_at", ["Semantic search", "Reranking candidates"])
async def test_only_first_query_keeps_embedding_and_reranking(tmp_path, monkeypatch, clock, expire_at):
    from app.core.answer_budget import AnswerBudget, current

    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    engine = pipeline._retrieval
    calls = []

    def dense(*args):
        calls.append("dense")
        return [(0, 1.0)]

    def rerank(query, candidates, *args):
        calls.append("rerank")
        return candidates

    monkeypatch.setattr(engine, "_reranker", object())
    monkeypatch.setattr(engine, "_dense_search", dense)
    monkeypatch.setattr(engine, "_rerank", rerank)
    for first in (True, False):
        calls.clear()
        token = current.set(AnswerBudget(time.perf_counter() + 120))
        try:
            await engine.query(
                QUESTION, routing_params={"_first_search": first, "use_reranking": True},
                on_progress=lambda name, _: clock() if name.startswith(expire_at) else None,
            )
        finally:
            current.reset(token)
        if first:
            assert calls == ["dense", "rerank"]
        else:
            assert calls == ([] if expire_at == "Semantic search" else ["dense"])


@pytest.mark.asyncio
async def test_expiry_in_sentence_rewrite_keeps_the_supported_sentence(tmp_path, monkeypatch, clock):
    provider = FakeProvider("Finance approves signed refund requests [1].")
    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, provider)
    pipeline._config.retrieval.flare_generation = True
    monkeypatch.setattr(pipeline._flare_generator._monitor, "should_trigger", lambda signal: True)
    rewrites = []

    async def chat(messages, **kwargs):
        if "Continue the answer after" in str(messages):
            rewrites.append(True)
            clock()
            return "No request is needed [99]."
        return provider.answer

    provider.chat = chat
    result = await pipeline.answer(QUESTION)
    finished(result)
    assert rewrites == [True]
    assert result["answer"] == provider.answer
    assert result["confidence"]["factors"]["citation"] == 1


@pytest.mark.asyncio
async def test_expiry_during_second_search_keeps_first_verdict(tmp_path, monkeypatch, clock):
    from app.core.retrieval_evaluator import RetrievalVerdict

    pipeline = _pipeline_with_contract(tmp_path, monkeypatch, FakeProvider())
    plan = pipeline._planner.plan(QUESTION)
    plan.max_iterations = 2
    monkeypatch.setattr(pipeline._planner, "plan", lambda query: plan)
    pipeline._config.retrieval.abstain_when_unverified = True
    gather = pipeline._gatherer.gather
    evaluations = []

    async def search(query, **kwargs):
        result = await gather(query, **kwargs)
        if query == "refunds again":
            clock()
        return result

    async def evaluate(query, *args, **kwargs):
        evaluations.append(query)
        verdict = RetrievalVerdict.INCORRECT if query == QUESTION else RetrievalVerdict.CORRECT
        return SimpleNamespace(verdict=verdict, confidence=0.99, suggested_query="refunds again", reasoning="")

    monkeypatch.setattr(pipeline._gatherer, "gather", search)
    monkeypatch.setattr(pipeline._retrieval_evaluator, "evaluate", evaluate)
    result = await pipeline.answer(QUESTION)
    assert evaluations == [QUESTION]
    assert "further_search" in skipped(result)
    assert result["confidence"]["abstained"]
