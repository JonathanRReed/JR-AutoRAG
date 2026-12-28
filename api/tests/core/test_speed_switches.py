"""Tests for speed switches (v2) and removal of unused extract_knowledge_strips."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from app.core import retrieval_evaluator
from app.core.autotune.job import Job
from app.core.autotune.model import LocalModel, NoReply, Passage
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import EvidenceBundle, EvidenceChunk, Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.providers import (
    CloudProvider,
    LMStudioProvider,
    OllamaProvider,
    OpenRouterProvider,
    ProviderError,
    ProviderFactory,
)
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


@pytest.mark.asyncio
@respx.mock
async def test_think_in_control_calls_switch_non_thinking_ollama_and_other_providers(tmp_path, monkeypatch):
    assert RetrievalDefaults().think_in_control_calls is True

    orch_off, stub_off, _ = _build_pipeline(tmp_path / "off", monkeypatch, think_in_control_calls=False)
    await orch_off.answer("When does Alpha service start on Monday?")
    assert stub_off.roles == ["planner", "gate", "evaluator", "generation"]
    for call in stub_off.calls:
        if call["role"] in ("planner", "gate", "evaluator"):
            assert call["kwargs"] == {"prefer_no_think": True}
        else:
            assert call["kwargs"] == {}

    # OllamaProvider turns prefer_no_think=True into wire "think": false only on control calls.
    ollama_payloads: list[dict[str, Any]] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        ollama_payloads.append(body)
        text = _CountingStubProvider()._reply(_classify_call(body["messages"]))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})

    respx.post("http://127.0.0.1:19101/api/chat").mock(side_effect=ollama_handler)
    ollama = OllamaProvider("http://127.0.0.1:19101", "qwen3.5:4b")
    orch_ollama, _, _ = _build_pipeline(
        tmp_path / "ollama", monkeypatch, provider=ollama, think_in_control_calls=False
    )
    await orch_ollama.answer("When does Alpha service start on Monday?")
    assert len(ollama_payloads) == 4
    assert [p.get("think") for p in ollama_payloads] == [False, False, False, None]
    assert all("prefer_no_think" not in p and "keep_alive" not in p for p in ollama_payloads)

    # Non-thinking Ollama model: repeats once without "think" and remembers that model.
    no_think_payloads: list[dict[str, Any]] = []

    def no_think_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        no_think_payloads.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"llama3" does not support thinking'})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    respx.post("http://127.0.0.1:19102/api/chat").mock(side_effect=no_think_handler)
    no_think_ollama = OllamaProvider("http://127.0.0.1:19102", "llama3")
    assert await no_think_ollama.chat([{"role": "user", "content": "hi"}], prefer_no_think=True) == "ok"
    assert await no_think_ollama.chat([{"role": "user", "content": "hi"}], prefer_no_think=True) == "ok"
    assert len(no_think_payloads) == 3
    assert no_think_payloads[0].get("think") is False
    assert "think" not in no_think_payloads[1]
    assert "think" not in no_think_payloads[2]

    # Stream fallback on a fresh non-thinking model.
    stream_payloads: list[dict[str, Any]] = []

    def stream_no_think_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        stream_payloads.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"llama3" does not support thinking'})
        line = json.dumps({"message": {"role": "assistant", "content": "stream-ok"}, "done": True}) + "\n"
        return httpx.Response(200, text=line)

    respx.post("http://127.0.0.1:19103/api/chat").mock(side_effect=stream_no_think_handler)
    no_think_stream = OllamaProvider("http://127.0.0.1:19103", "llama3")
    tokens = [t async for t in no_think_stream.chat_stream([{"role": "user", "content": "hi"}], prefer_no_think=True)]
    assert "".join(tokens) == "stream-ok"
    assert len(stream_payloads) == 2
    assert stream_payloads[0].get("think") is False and "think" not in stream_payloads[1]

    # Unrelated 400 error still raises without retrying.
    unrelated_count = {"n": 0}

    def unrelated_400(request: httpx.Request) -> httpx.Response:
        unrelated_count["n"] += 1
        return httpx.Response(400, json={"error": "model not found"})

    respx.post("http://127.0.0.1:19104/api/chat").mock(side_effect=unrelated_400)
    with pytest.raises(ProviderError):
        await OllamaProvider("http://127.0.0.1:19104", "missing").chat(
            [{"role": "user", "content": "hi"}], prefer_no_think=True
        )
    assert unrelated_count["n"] == 1

    # Other providers ignore prefer_no_think and never forward it or "think".
    other_payloads: list[dict[str, Any]] = []

    def other_handler(request: httpx.Request) -> httpx.Response:
        other_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    respx.post("http://127.0.0.1:19105/v1/chat/completions").mock(side_effect=other_handler)
    respx.post("https://example.invalid/v1/chat/completions").mock(side_effect=other_handler)
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(side_effect=other_handler)

    await LMStudioProvider("http://127.0.0.1:19105", "m").chat([{"role": "user", "content": "hi"}], prefer_no_think=True)
    await CloudProvider("https://example.invalid", "m").chat([{"role": "user", "content": "hi"}], prefer_no_think=True)
    await OpenRouterProvider(api_key="k", default_model="m", base_url="https://openrouter.ai/api/v1").chat(
        [{"role": "user", "content": "hi"}], prefer_no_think=True
    )
    assert len(other_payloads) == 3
    assert all("think" not in p and "prefer_no_think" not in p for p in other_payloads)


@pytest.mark.asyncio
@respx.mock
async def test_autotune_explicit_think_is_unchanged_and_does_not_retry():
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        payloads.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"llama3" does not support thinking'})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    respx.post("http://127.0.0.1:19106/api/chat").mock(side_effect=handler)
    provider = OllamaProvider("http://127.0.0.1:19106", "llama3")

    # Even after prefer_no_think learns llama3 lacks thinking, explicit think=False (autotune) still sends think=False
    # and never makes a second request on 400.
    assert await provider.chat([{"role": "user", "content": "hi"}], prefer_no_think=True) == "ok"
    assert len(payloads) == 2

    model = LocalModel(provider, "llama3")
    with pytest.raises(NoReply):
        await model.ask(
            Job("test", 60),
            "Answer.",
            [Passage("d1", "Doc", 0, 5, "hello")],
            "Question?",
            {"type": "object", "properties": {"a": {"type": "string"}}},
        )
    assert len(payloads) == 3
    assert payloads[2].get("think") is False


@pytest.mark.asyncio
@respx.mock
async def test_think_in_rewrites_only_affects_flare_sentence_rewrites(tmp_path, monkeypatch):
    assert RetrievalDefaults().think_in_rewrites is True

    uncertain_draft = (
        "Alpha service starts at 08:00 every Monday [1]. "
        "Neptune orbital habitats exported titanium alloys during winter expeditions."
    )
    stub = _CountingStubProvider(
        answer_text=uncertain_draft,
        rewrite_text="Alpha service maintenance runs on Sunday night [2].",
    )
    orch, _, _ = _build_pipeline(
        tmp_path / "stub",
        monkeypatch,
        provider=stub,
        flare_generation=True,
        think_in_rewrites=False,
    )
    await orch.answer("When does Alpha service start on Monday?")

    assert "rewrite" in stub.roles
    for call in stub.calls:
        if call["role"] == "rewrite":
            assert call["kwargs"] == {"prefer_no_think": True}
        else:
            assert call["kwargs"] == {}

    # Ollama wire payload: think: false appears only on FLARE's one-sentence rewrite call.
    wire_payloads: list[dict[str, Any]] = []
    wire_roles: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        role = _classify_call(body["messages"])
        wire_payloads.append(body)
        wire_roles.append(role)
        text = _CountingStubProvider(
            answer_text=uncertain_draft,
            rewrite_text="Alpha service maintenance runs on Sunday night [2].",
        )._reply(role)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})

    respx.post("http://127.0.0.1:19107/api/chat").mock(side_effect=handler)
    orch_ollama, _, _ = _build_pipeline(
        tmp_path / "ollama",
        monkeypatch,
        provider=OllamaProvider("http://127.0.0.1:19107", "qwen3.5:4b"),
        flare_generation=True,
        think_in_rewrites=False,
    )
    await orch_ollama.answer("When does Alpha service start on Monday?")
    assert "rewrite" in wire_roles
    for role, payload in zip(wire_roles, wire_payloads, strict=True):
        if role == "rewrite":
            assert payload.get("think") is False
        else:
            assert "think" not in payload


@pytest.mark.asyncio
@respx.mock
async def test_think_in_answer_switch_covers_draft_direct_and_flare_full_not_rewrites(tmp_path, monkeypatch):
    assert RetrievalDefaults().think_in_answer is True

    # Standard draft (chat and chat_stream).
    orch_chat, stub_chat, _ = _build_pipeline(tmp_path / "chat", monkeypatch, think_in_answer=False)
    await orch_chat.answer("When does Alpha service start on Monday?")
    for call in stub_chat.calls:
        assert call["kwargs"] == ({"prefer_no_think": True} if call["role"] == "generation" else {})

    orch_stream, stub_stream, _ = _build_pipeline(tmp_path / "stream", monkeypatch, think_in_answer=False)
    tokens: list[str] = []
    await orch_stream.answer("When does Alpha service start on Monday?", on_token=tokens.append)
    assert tokens
    gen_call = next(c for c in stub_stream.calls if c["role"] == "generation")
    assert gen_call["method"] == "chat_stream"
    assert gen_call["kwargs"] == {"prefer_no_think": True}
    assert all(c["kwargs"] == {} for c in stub_stream.calls if c["role"] != "generation")

    # Direct no-retrieval answer.
    orch_direct, stub_direct, _ = _build_pipeline(
        tmp_path / "direct", monkeypatch, use_llm_gate=False, think_in_answer=False
    )
    await orch_direct.answer("hello")
    assert all(c["kwargs"] == {"prefer_no_think": True} for c in stub_direct.calls if c["role"] == "generation")
    assert all(c["kwargs"] == {} for c in stub_direct.calls if c["role"] == "planner")

    # FLARE full response gets prefer_no_think=True, while FLARE one-sentence rewrite stays unaffected!
    uncertain_draft = (
        "Alpha service starts at 08:00 every Monday [1]. "
        "Neptune orbital habitats exported titanium alloys during winter expeditions."
    )
    stub_flare = _CountingStubProvider(
        answer_text=uncertain_draft,
        rewrite_text="Alpha service maintenance runs on Sunday night [2].",
    )
    orch_flare, _, _ = _build_pipeline(
        tmp_path / "flare",
        monkeypatch,
        provider=stub_flare,
        flare_generation=True,
        think_in_answer=False,
        think_in_rewrites=True,
    )
    await orch_flare.answer("When does Alpha service start on Monday?")
    assert "rewrite" in stub_flare.roles
    for call in stub_flare.calls:
        if call["role"] == "generation":
            assert call["kwargs"] == {"prefer_no_think": True}
        else:
            assert call["kwargs"] == {}

    # Ollama wire check: only final answer carries think: false when only think_in_answer=False.
    wire_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        wire_payloads.append(body)
        text = _CountingStubProvider()._reply(_classify_call(body["messages"]))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})

    respx.post("http://127.0.0.1:19108/api/chat").mock(side_effect=handler)
    orch_ollama, _, _ = _build_pipeline(
        tmp_path / "ollama_answer",
        monkeypatch,
        provider=OllamaProvider("http://127.0.0.1:19108", "qwen3.5:4b"),
        think_in_answer=False,
    )
    await orch_ollama.answer("When does Alpha service start on Monday?")
    assert [p.get("think") for p in wire_payloads] == [None, None, None, False]


@pytest.mark.asyncio
async def test_skip_contract_retry_on_refusal_whole_refusal_and_finding_2_counterexample(tmp_path, monkeypatch):
    assert RetrievalDefaults().skip_contract_retry_on_refusal is False

    from app.core.orchestrator import _refusal_fails_only_as_refusal

    fact = "The passages say the bridge opened in 1931 [1]."
    for refusal in (
        "I cannot answer.",
        "I can’t answer that question.",
        "I'm sorry, but I cannot answer this question.",
        "I cannot answer this question because the information is not available in the current knowledge base.",
        "I cannot answer because the provided passages do not mention the price.",
        "**I cannot answer.** The passages do not state when the bridge was built.",
        f"I cannot answer. The passages do not state who built it. {fact}",
    ):
        assert _refusal_fails_only_as_refusal(refusal, {fact}) is True, refusal
    for needs_retry in (
        "",
        fact,
        f"I cannot answer. The passages do not state who built it. {fact.replace('1931', '1950')}",
        "I cannot answer. Alpha costs 999 dollars.",
        "I cannot answer - Alpha costs 999 dollars.",
        "I cannot answer. The passages do not state the price, Alpha costs 999 dollars.",
        "I cannot answer.\nThe passages do not state the price\n- Alpha costs 999 dollars",
        "I cannot answer. The passages do not state the price and Alpha costs 999 dollars.",
        "I cannot answer because the passages do not mention the price and Alpha costs 999 dollars.",
        "I cannot answer this because Alpha service moved to Tuesday.",
        "I cannot answer this since Alpha service moved to Tuesday.",
        "I cannot answer the price, but Alpha service starts at 09:30.",
        "I cannot answer the price; it is 999 dollars.",
        "I cannot confirm the price, which rose to 40 dollars.",
        "There is no evidence of damage.",
        "The source does not support HTTP/3.",
        '"I cannot answer." That was the reply of the witness.',
        "No puedo responder porque Alpha cuesta 999 dólares.",
        "I cannot answer. The passages do not state " + "x " * 50_000,
    ):
        assert _refusal_fails_only_as_refusal(needs_retry, {fact}) is False, needs_retry[:80]

    # End-to-end: whole refusal skips retries when switch is True, runs retries by default.
    refusal_text = (
        "I cannot answer when Beta service launches because the provided passages do not mention Beta launch dates."
    )
    orch_default, stub_default, _ = _build_pipeline(
        tmp_path / "default",
        monkeypatch,
        provider=_CountingStubProvider(answer_text=refusal_text),
        enforce_evidence_contract=True,
    )
    await orch_default.answer("When does Beta service launch?")
    assert stub_default.roles == ["planner", "gate", "evaluator", "generation", "generation", "generation"]

    for name, text in (
        ("cannot", refusal_text),
        ("short", "I cannot answer that question."),
    ):
        orch_skip, stub_skip, _ = _build_pipeline(
            tmp_path / name,
            monkeypatch,
            provider=_CountingStubProvider(answer_text=text),
            enforce_evidence_contract=True,
            skip_contract_retry_on_refusal=True,
        )
        # Prevent short refusal from triggering reflection retry so we isolate the contract retry count.
        monkeypatch.setattr(
            orch_skip._reflector,
            "reflect",
            lambda *a, **kw: type("R", (), {"quality": type("Q", (), {"value": "ok"})(), "confidence": 0.5, "issues": [], "suggestions": [], "should_retry": False})(),
        )
        await orch_skip.answer("When does Beta service launch?")
        assert stub_skip.roles == ["planner", "gate", "evaluator", "generation"], name

    # Finding 2 counterexample end-to-end: mixed refusal + claim MUST continue to retry and correct the draft.
    counterexample_replies = iter(
        [
            "The passages do not state the price, but Alpha service starts at 09:30 every Tuesday in winter.",
            "Alpha service starts at 08:00 every Monday and operates through Friday evening [1].",
        ]
    )

    class _CounterexampleProvider(_CountingStubProvider):
        def _reply(self, role: str) -> str:
            if role == "generation":
                return next(counterexample_replies)
            return super()._reply(role)

    orch_ce, stub_ce, _ = _build_pipeline(
        tmp_path / "finding2",
        monkeypatch,
        provider=_CounterexampleProvider(),
        enforce_evidence_contract=True,
        skip_contract_retry_on_refusal=True,
    )
    res_ce = await orch_ce.answer("What is the price and when does Alpha service start?")
    assert stub_ce.roles.count("generation") == 2
    assert "08:00" in res_ce["answer"]


@pytest.mark.asyncio
async def test_skip_contract_retry_without_new_passages_and_finding_4_counterexample(tmp_path, monkeypatch):
    assert RetrievalDefaults().skip_contract_retry_without_new_passages is False

    unsupported_answer = (
        "Alpha service costs 999 dollars per year and runs on Mars every weekend according to unsupported notes [1]."
    )

    # Default (False): identical passages still run both contract retries (6 calls total).
    orch_default, stub_default, _ = _build_pipeline(
        tmp_path / "default",
        monkeypatch,
        provider=_CountingStubProvider(answer_text=unsupported_answer),
        enforce_evidence_contract=True,
    )
    await orch_default.answer("When does Alpha service start on Monday?")
    assert stub_default.roles == ["planner", "gate", "evaluator", "generation", "generation", "generation"]

    # Switch ON (True) with identical (id, text): stops retry and keeps draft's cohort report untouched.
    orch_skip, stub_skip, _ = _build_pipeline(
        tmp_path / "skip",
        monkeypatch,
        provider=_CountingStubProvider(answer_text=unsupported_answer),
        enforce_evidence_contract=True,
        skip_contract_retry_without_new_passages=True,
    )
    cohort_calls = {"n": 0}

    def fake_cohort_guard(guarded, policy="flag", embeddings=None):
        cohort_calls["n"] += 1
        marker = "draft_report" if cohort_calls["n"] == 1 else "abandoned_retry_report"
        report = type("Rep", (), {"to_dict": lambda self, m=marker: {"marker": m, "suspect_clusters": 0 if m == "draft_report" else 7}})()
        return guarded, report

    monkeypatch.setattr("app.core.orchestrator.apply_cohort_guard", fake_cohort_guard)
    res_skip = await orch_skip.answer("When does Alpha service start on Monday?")
    assert stub_skip.roles == ["planner", "gate", "evaluator", "generation"]
    assert cohort_calls["n"] == 2
    step_names = [s["name"] for s in res_skip["steps"]]
    assert not any("contract_retry" in name for name in step_names)
    screening_step = next(s for s in res_skip["steps"] if s["name"] == "source_screening")
    assert screening_step["details"]["cohort_security"]["marker"] == "draft_report"

    # Finding 4 counterexample: a better-ranked fuller passage under the SAME chunk ID IS new and MUST retry.
    orch_fuller, stub_fuller, doc_ids = _build_pipeline(
        tmp_path / "finding4",
        monkeypatch,
        enforce_evidence_contract=True,
        skip_contract_retry_without_new_passages=True,
    )
    replies = iter(
        [
            "Alpha service operates on Tuesday at 09:30 according to short notes [1].",
            "Alpha service starts at 08:00 every Monday and operates through Friday evening [1].",
        ]
    )

    class _Finding4Provider(_CountingStubProvider):
        def _reply(self, role: str) -> str:
            if role == "generation":
                return next(replies)
            return super()._reply(role)

    stub_f4 = _Finding4Provider()
    orch_fuller._provider = stub_f4
    orch_fuller._planner.set_provider(stub_f4)

    same_id = f"{doc_ids[0]}-0"
    gather_calls = {"n": 0}

    async def fuller_same_id_gather(query, top_k, document_ids=None, routing_params=None, on_progress=None):
        gather_calls["n"] += 1
        if gather_calls["n"] == 1:
            chunk = EvidenceChunk(
                id=same_id,
                title="Alpha Guide",
                snippet="Alpha service operates on weekdays.",
                score=0.5,
                doc_id=doc_ids[0],
                retrieval_rank=2,
            )
        else:
            chunk = EvidenceChunk(
                id=same_id,
                title="Alpha Guide",
                snippet="Alpha service starts at 08:00 every Monday and operates through Friday evening.",
                score=0.95,
                doc_id=doc_ids[0],
                retrieval_rank=1,
            )
        return EvidenceBundle(chunks=[chunk], coverage=1.0, token_estimate=12, cache_info={})

    monkeypatch.setattr(orch_fuller._gatherer, "gather", fuller_same_id_gather)
    res_f4 = await orch_fuller.answer("When does Alpha service start on Monday?")
    assert stub_f4.roles.count("generation") == 2
    assert "08:00" in res_f4["answer"]
    assert "08:00 every Monday" in stub_f4.calls[-1]["messages"][-1]["content"]


@pytest.mark.asyncio
@respx.mock
async def test_all_defaults_equal_main_request_bodies_prompts_and_calls(tmp_path, monkeypatch):
    defaults = RetrievalDefaults()
    assert defaults.use_llm_gate is True
    assert defaults.use_llm_evaluator is True
    assert defaults.think_in_control_calls is True
    assert defaults.think_in_rewrites is True
    assert defaults.think_in_answer is True
    assert defaults.skip_contract_retry_on_refusal is False
    assert defaults.skip_contract_retry_without_new_passages is False

    wire_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        wire_payloads.append(body)
        text = _CountingStubProvider()._reply(_classify_call(body["messages"]))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})

    respx.post("http://127.0.0.1:19109/api/chat").mock(side_effect=handler)
    orch, _, _ = _build_pipeline(
        tmp_path / "defaults_wire",
        monkeypatch,
        provider=OllamaProvider("http://127.0.0.1:19109", "qwen3.5:4b"),
    )

    # Finding 7 regression check: a strict 2-arg gate_llm override works when defaults are untouched.
    orig_gate_llm = orch._adaptive_gate.gate_llm

    async def strict_gate_llm(query, provider):
        return await orig_gate_llm(query, provider)

    monkeypatch.setattr(orch._adaptive_gate, "gate_llm", strict_gate_llm)

    await orch.answer("When does Alpha service start on Monday?")
    assert len(wire_payloads) == 4
    assert [set(p.keys()) for p in wire_payloads] == [{"model", "messages", "stream"}] * 4
    assert [_classify_call(p["messages"]) for p in wire_payloads] == ["planner", "gate", "evaluator", "generation"]
