"""Compare the default answer path with the measured S3 requests on fixed replies."""

import json

import httpx
import pytest
import respx
from test_screening_enforcement import build_pipeline

from app.core.config_store import ConfigStore
from app.core.gatherer import EvidenceChunk
from app.core.providers import OllamaProvider, ProviderError
from app.core.retrieval_evaluator import RetrievalEvaluator
from app.core.smart_planner import QueryType, SmartPlanner
from app.schemas.config import RETRIEVAL_PRESETS, AppConfig, RetrievalDefaults

URL = "http://127.0.0.1:9"
DOCS = [
    ("alpha", "Alpha schedule", "Alpha service starts at eight every Monday. The desk closes at noon."),
    ("beta", "Beta schedule", "Beta service starts at ten every Monday. The desk closes at five."),
]
CASES = {
    "greeting": ("hello!", "Hello!"),
    "plain": ("When does Alpha service start?", "Alpha service starts at eight every Monday [1]."),
    "refusal": ("What is the Alpha service price?", "I cannot find the Alpha service price in the provided documents."),
    "hard": (
        "Compare Alpha and Beta service hours and explain how their schedules differ.",
        "Alpha service starts at eight every Monday [1]. Beta service starts at ten every Monday [2].",
    ),
    "unsupported": ("When does Alpha service start?", "Alpha service starts at midnight on Saturday in 2048 [1]."),
}


def reply(messages, case):
    system = messages[0]["content"]
    if "Strategic Query Planner" in system:
        if case == "hard":
            return "planner", "TYPE: comparative\nSUB_QUERIES: Alpha hours; Beta hours\nKEY_TERMS: Alpha, Beta\nCOMPLEXITY: high"
        return "planner", "TYPE: factual\nSUB_QUERIES: none\nKEY_TERMS: Alpha\nCOMPLEXITY: low"
    if "query analyzer" in system:
        return "gate", "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: needs documents"
    if "retrieval quality evaluator" in system:
        return "evaluator", "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: relevant\nSUGGESTED_QUERY: none"
    return "answer", CASES[case][1]


@pytest.fixture(autouse=True)
def fixed_window(monkeypatch):
    monkeypatch.setattr("app.core.ollama_context._windows", {})
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "16384")


async def replay(tmp_path, monkeypatch, case, stream=False, preset=None, model="test"):
    monkeypatch.setattr("app.core.orchestrator.new_boundary", lambda: "FIXED_BOUNDARY")
    monkeypatch.setattr("app.core.retrieval_evaluator.new_boundary", lambda: "FIXED_BOUNDARY")
    respx.post(URL + "/api/show").respond(json={"parameters": "num_ctx 16384"})
    calls = []

    def respond(request):
        body = json.loads(request.content)
        role, content = reply(body["messages"], case)
        calls.append((role, body))
        return httpx.Response(200, json={"message": {"content": content}, "done": True})

    respx.post(URL + "/api/chat").mock(side_effect=respond)
    pipeline, _, _ = build_pipeline(tmp_path, monkeypatch, DOCS)
    settings = RETRIEVAL_PRESETS[preset] if preset else RetrievalDefaults()
    config = AppConfig(retrieval=settings.model_copy(update={"embedding_model": "", "use_reranking": False}))
    pipeline.set_planner(SmartPlanner(config))
    pipeline.rebuild(config, provider=OllamaProvider(URL, model))
    tokens = []
    result = await pipeline.answer(CASES[case][0], on_token=tokens.append if stream else None)

    if result.get("confidence") and "answer_confidence" in result["metrics"]:
        trace = next(t for t in pipeline._telemetry.list() if t.id == result["trace_id"])
        assert trace.metrics["answer_confidence"] == result["confidence"]["overall"]
    return calls, result, tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["plain", "hard", "refusal", "unsupported"])
@pytest.mark.parametrize("stream", [False, True])
@respx.mock
async def test_default_requests(tmp_path, monkeypatch, case, stream):
    calls, result, tokens = await replay(tmp_path, monkeypatch, case, stream)
    question, answer = CASES[case]
    # S3 at 95dea5cd, with #315's context window and #310's whole passages.
    evaluators = ["evaluator"] * (3 if case == "hard" else 1)
    assert [role for role, _ in calls] == ["planner", *evaluators, "answer"]
    for role, body in calls:
        messages = body.pop("messages")
        assert [m["role"] for m in messages] == ["system", "user"]
        prompt = messages[-1]["content"]
        assert question in prompt
        if role != "planner":
            assert all(doc[2] in prompt for doc in DOCS)
        assert body == {
            "model": "test", "stream": stream and role == "answer",
            "options": {"num_ctx": 16384}, "truncate": False,
            **({} if role == "answer" else {"think": False}),
        }
    assert result["answer"] == answer
    if stream:
        assert "".join(tokens) == answer

    # No contract verdict or rewrite. The other checks still mark unsupported claims.
    steps = {step["name"]: step["details"] for step in result["steps"]}
    assert "evidence_contract" not in steps
    assert result["confidence"]["evidence_contract_pass"] is None
    supported = case in ("plain", "hard")
    count = 2 if case == "hard" else 1
    assert [c["status"] for c in result["claim_verifications"]] == ["supported" if supported else "unsupported"] * count
    assert steps["verification"]["flagged_claims_count"] == (0 if supported else 1)
    assert result["confidence"]["capped_by"] == ([] if supported else ["hallucination_check"])
    assert result["confidence"]["overall"] == (0.5 if supported else 0.4)
    assert result["metrics"]["answer_confidence"] == result["confidence"]["overall"]
    assert result["confidence"]["decision_score"] == {"plain": 0.7, "hard": 1.0, "refusal": 0.4, "unsupported": 0.4}[case]
    assert steps["reflection"]["issues"] == {
        "plain": ["Answer is very short"],
        "refusal": ["Some uncertainty detected (1 markers)", "No citations in answer despite having evidence"],
    }.get(case, [])


@pytest.mark.asyncio
@respx.mock
async def test_greeting_skips_retrieval_and_keeps_answer_thinking(tmp_path, monkeypatch):
    calls, result, _ = await replay(tmp_path, monkeypatch, "greeting")
    assert [role for role, _ in calls] == ["planner", "answer"]
    assert "think" not in calls[-1][1]
    assert result["metrics"]["mode"] == "direct_no_retrieval"


@pytest.mark.asyncio
@respx.mock
async def test_thorough_asks_the_model_and_checks_the_draft(tmp_path, monkeypatch):
    calls, result, _ = await replay(tmp_path, monkeypatch, "plain", preset="thorough")
    roles = [role for role, _ in calls]
    assert roles[:2] == ["planner", "gate"]
    assert "evaluator" in roles
    assert all("think" not in body for _, body in calls)
    assert any(step["name"] == "evidence_contract" for step in result["steps"])


def test_saved_answer_settings(tmp_path):
    path = tmp_path / "config.json"
    store = ConfigStore(path)
    fresh = store.read().retrieval
    assert not fresh.flare_generation and not fresh.enforce_evidence_contract
    for flare in (None, True, False):
        for contract in (None, True, False):
            saved = {}
            if flare is not None:
                saved["flare_generation"] = flare
            if contract is not None:
                saved["enforce_evidence_contract"] = contract
            data = json.dumps({"retrieval": saved})
            path.write_text(data)
            settings = store.read().retrieval
            assert settings.flare_generation is bool(flare)
            assert settings.enforce_evidence_contract is bool(contract)
            assert path.read_text() == data


def test_presets_round_trip(tmp_path):
    store = ConfigStore(tmp_path / "config.json")
    for name, preset in RETRIEVAL_PRESETS.items():
        store.write(AppConfig(retrieval=preset))
        saved = store.read().retrieval
        assert saved.preset_id == name
        assert saved.flare_generation is (name in ("thorough", "ultra_accurate"))
        assert saved.enforce_evidence_contract is saved.flare_generation


@pytest.mark.asyncio
@respx.mock
async def test_unsupported_thinking_retries_once_per_model():
    respx.post(URL + "/api/show").respond(json={"parameters": "num_ctx 16384"})
    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body["model"] == "missing":
            return httpx.Response(400, json={"error": "model not found"})
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    respx.post(URL + "/api/chat").mock(side_effect=respond)
    provider = OllamaProvider(URL, "first")
    messages = [{"role": "user", "content": "test"}]
    for model in ("first", "first", "second"):
        assert await provider.chat(messages, model=model, prefer_no_think=True) == "ok"
    assert len(bodies) == 5
    assert bodies[0] == {**bodies[1], "think": False}
    assert bodies[1] == bodies[2] and "think" not in bodies[1]
    assert bodies[3] == {**bodies[4], "think": False}
    assert "think" not in bodies[4]

    with pytest.raises(ProviderError):
        await provider.chat(messages, model="explicit", prefer_no_think=True, think=True)
    assert len(bodies) == 6 and bodies[-1]["think"] is True
    with pytest.raises(ProviderError):
        await provider.chat(messages, model="missing", prefer_no_think=True)
    assert len(bodies) == 7


@pytest.mark.asyncio
async def test_free_prose_plan_and_failed_evaluation_use_local_rules():
    class Provider:
        async def chat(self, messages, **kwargs):
            if "Strategic Query Planner" in messages[0]["content"]:
                return "I would compare both schedules."
            raise ProviderError("unavailable")

    provider = Provider()
    planner = SmartPlanner(AppConfig(), provider)
    question = "Compare Alpha service vs Beta service"
    plan = await planner.plan_async(question, prefer_no_think=True)
    assert planner._last_planner_mode == "heuristic"
    assert plan.query_type == QueryType.COMPARATIVE
    assert len(plan.steps) > 1
    evaluator = RetrievalEvaluator()
    chunks = [EvidenceChunk("alpha", "Alpha schedule", DOCS[0][2], 1)]
    result = await evaluator.evaluate(question, chunks, provider, prefer_no_think=True)
    assert result == evaluator.evaluate_heuristic(question, chunks)


@pytest.mark.asyncio
@respx.mock
async def test_display_ceiling_cannot_change_requests_sources_or_decisions(tmp_path, monkeypatch):
    from app.core import answer_confidence

    # The two stores have different creation times. Keep their passage scores identical.
    monkeypatch.setattr(
        "app.core.hybrid_retrieval.HybridRetrievalEngine._apply_recency_boost",
        lambda self, results, recency_weight, half_life_days: results,
    )

    def behavior(run):
        calls, result, tokens = run
        steps = [(s["name"], s["status"]) for s in result["steps"]]
        return (
            calls, result["answer"], tokens, result["sources"], result["chunks"], steps,
            result["claim_verifications"], result["confidence"]["decision_score"],
        )

    (tmp_path / "limited").mkdir()
    (tmp_path / "original").mkdir()
    limited = await replay(tmp_path / "limited", monkeypatch, "hard", stream=True)
    monkeypatch.setattr(answer_confidence, "_display_score", lambda score, model: score)
    original = await replay(tmp_path / "original", monkeypatch, "hard", stream=True)
    assert limited[1]["confidence"]["overall"] == 0.5
    assert original[1]["confidence"]["overall"] == 1.0
    assert behavior(limited) == behavior(original)


@pytest.mark.asyncio
@respx.mock
async def test_measured_model_uses_the_same_ceiling_in_the_answer_and_trace(tmp_path, monkeypatch):
    _, result, _ = await replay(tmp_path, monkeypatch, "hard", model="gemma4:e4b")
    assert result["confidence"]["decision_score"] == 1.0
    assert result["confidence"]["overall"] == result["metrics"]["answer_confidence"] == 0.7
