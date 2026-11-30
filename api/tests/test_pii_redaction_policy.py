"""PII redaction follows data_policy.pii_redaction_required (issue #168).

The policy field decides whether redaction runs. AUTORAG_PII_REDACT can turn
redaction on for a config that does not require it, never off for one that
does. When active, nothing that leaves answer() or is persisted for the query
(trace, query cache, conversation memory) carries the raw PII.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.memory import ConversationMemory
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.pii_detector import pii_redaction_state, redact_payload, redact_text
from app.core.planner import Planner
from app.core.providers import ProviderFactory
from app.core.telemetry import TelemetryStore, pipeline_step_to_public_dict
from app.schemas.config import AppConfig, ClientDataPolicy, RetrievalDefaults

EMAIL = "dana.whitfield@example.com"
PHONE = "214-555-0142"
SSN = "123-45-6789"
PII = (EMAIL, PHONE, SSN)

DOC_TEXT = (
    f"Payroll questions go to Dana Whitfield at {EMAIL} or {PHONE}. "
    f"Her employee SSN on file is {SSN}."
)
QUESTION = "Who handles payroll questions and how do I reach them?"
REPEATED = f"Dana Whitfield handles payroll. Email {EMAIL}, call {PHONE}, SSN {SSN} [1]."


class RepeatingProvider:
    """Fake LLM that repeats the PII in every reply, streamed or not."""

    async def chat(self, messages, **kwargs) -> str:
        return REPEATED

    async def chat_stream(self, messages, **kwargs) -> AsyncIterator[str]:
        for piece in (REPEATED[:20], REPEATED[20:45], REPEATED[45:]):
            yield piece


@pytest.fixture(autouse=True)
def _env_unset(monkeypatch):
    monkeypatch.delenv("AUTORAG_PII_REDACT", raising=False)


def build_pipeline(tmp_path, monkeypatch, *, required: bool):
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)

    stored_in_memory_cache: list[dict] = []
    original_set = cache.queries.set

    def recording_set(query, result, *args, **kwargs):
        stored_in_memory_cache.append(result)
        return original_set(query, result, *args, **kwargs)

    monkeypatch.setattr(cache.queries, "set", recording_set)

    store = DocumentStore(tmp_path / "documents.db")
    doc = store.add(title="Staff contact sheet", text=DOC_TEXT)
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, rerank_top_k=5,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    config = AppConfig(
        retrieval=RetrievalDefaults(
            embedding_model="", use_reranking=False, dense_k=1, sparse_k=1,
            rerank_pool=5, top_n=1, planner_mode="simple", multi_resolution=False,
            enforce_evidence_contract=False, flare_generation=False,
        ),
        data_policy=ClientDataPolicy(pii_redaction_required=required),
    )
    telemetry_path = tmp_path / "traces.json"
    memory = ConversationMemory()
    orchestrator = Orchestrator(
        Planner(config), engine, Gatherer(engine), ProviderFactory(),
        TelemetryStore(telemetry_path), memory_store=memory,
    )
    orchestrator.rebuild(config)
    orchestrator._provider = RepeatingProvider()
    return {
        "orchestrator": orchestrator,
        "doc": doc,
        "disk_cache": disk_cache,
        "memory_cache_writes": stored_in_memory_cache,
        "telemetry_path": telemetry_path,
        "memory": memory,
    }


def persisted_text(pipeline) -> dict[str, str]:
    rows = pipeline["disk_cache"]._get_conn().execute("SELECT result FROM query_cache").fetchall()
    return {
        "trace_file": pipeline["telemetry_path"].read_text(encoding="utf-8"),
        "disk_cache": "\n".join(row[0] if isinstance(row[0], str) else row[0].decode() for row in rows),
        "memory_cache": json.dumps(pipeline["memory_cache_writes"], default=str),
        "conversation_memory": repr(pipeline["memory"]._conversations)
        + repr(pipeline["memory"]._episodic_memories),
        "trace_bundle": pipeline["orchestrator"].export_trace_json() or "",
    }


def assert_no_pii(text: str, where: str) -> None:
    for value in PII:
        assert value not in text, f"{value!r} leaked into {where}"


async def ask(pipeline, **kwargs) -> dict:
    return await pipeline["orchestrator"].answer(QUESTION, conversation_id="conv-1", **kwargs)


# ---------------------------------------------------------------------------
# Policy resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("required", "env", "active"),
    [
        (True, None, True),
        (False, None, False),
        (True, "false", True),
        (False, "true", True),
    ],
)
def test_policy_decides_and_env_can_only_add(monkeypatch, required, env, active):
    if env is not None:
        monkeypatch.setenv("AUTORAG_PII_REDACT", env)
    state = pii_redaction_state(required)
    assert state.active is active
    assert state.required is required
    assert state.reason


# ---------------------------------------------------------------------------
# End to end through Orchestrator.answer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_policy_redacts_response_trace_cache_and_memory(tmp_path, monkeypatch):
    assert AppConfig().data_policy.pii_redaction_required is True
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)

    result = await ask(pipeline)

    assert result["chunks"], "the PII document must be retrieved for this test to mean anything"
    assert_no_pii(json.dumps(result, default=str), "response")
    assert result["metrics"]["pii_redacted"] is True
    assert "[EMAIL_REDACTED]" in result["answer"]

    traces = pipeline["orchestrator"]._telemetry.list()
    assert traces
    assert all(trace.metrics.get("pii_redacted") for trace in traces)
    for where, text in persisted_text(pipeline).items():
        assert_no_pii(text, where)
    assert pipeline["memory_cache_writes"], "expected a query cache write"


@pytest.mark.asyncio
async def test_not_required_and_env_unset_redacts_nothing(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=False)

    result = await ask(pipeline)

    assert EMAIL in result["answer"]
    assert EMAIL in json.dumps(result["chunks"])
    assert result["metrics"]["pii_redacted"] is False
    assert EMAIL in persisted_text(pipeline)["trace_file"]


@pytest.mark.asyncio
async def test_env_false_cannot_turn_off_required_redaction(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTORAG_PII_REDACT", "false")
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)

    result = await ask(pipeline)

    assert_no_pii(json.dumps(result, default=str), "response")
    assert result["metrics"]["pii_redacted"] is True
    assert_no_pii(persisted_text(pipeline)["trace_file"], "trace")


@pytest.mark.asyncio
async def test_env_true_turns_on_redaction_when_not_required(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTORAG_PII_REDACT", "true")
    pipeline = build_pipeline(tmp_path, monkeypatch, required=False)

    result = await ask(pipeline)

    assert_no_pii(json.dumps(result, default=str), "response")
    assert result["metrics"]["pii_redacted"] is True
    for where, text in persisted_text(pipeline).items():
        assert_no_pii(text, where)


@pytest.mark.asyncio
async def test_streaming_never_emits_raw_tokens_when_active(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    tokens: list[str] = []
    events: list[str] = []

    result = await ask(
        pipeline,
        on_token=tokens.append,
        on_step=lambda step: events.append(json.dumps(pipeline_step_to_public_dict(step), default=str)),
        on_progress=lambda progress: events.append(json.dumps(progress, default=str)),
    )

    stream = "".join(tokens)
    assert tokens, "the redacted answer must still reach the stream"
    assert_no_pii(stream, "token stream")
    assert_no_pii("\n".join(events), "step and progress events")
    assert stream == result["answer"]


@pytest.mark.asyncio
async def test_streaming_unchanged_when_inactive(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=False)
    tokens: list[str] = []

    await ask(pipeline, on_token=tokens.append)

    assert EMAIL in "".join(tokens)


@pytest.mark.asyncio
async def test_cache_hit_is_redacted_even_if_stored_before_policy_changed(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=False)
    first = await ask(pipeline)
    assert EMAIL in first["answer"]

    orchestrator = pipeline["orchestrator"]
    config = orchestrator._config.model_copy(deep=True)
    config.data_policy.pii_redaction_required = True
    orchestrator.rebuild(config)
    orchestrator._provider = RepeatingProvider()

    cached = await ask(pipeline)

    assert cached.get("from_cache") is True
    assert_no_pii(json.dumps(cached, default=str), "cache-hit response")
    assert cached["metrics"]["pii_redacted"] is True


@pytest.mark.asyncio
async def test_ids_scores_and_timings_survive_redaction(tmp_path, monkeypatch):
    (tmp_path / "plain").mkdir()
    (tmp_path / "redacted").mkdir()
    plain_pipeline = build_pipeline(tmp_path / "plain", monkeypatch, required=False)
    redacted_pipeline = build_pipeline(tmp_path / "redacted", monkeypatch, required=True)
    plain = await ask(plain_pipeline)
    redacted = await ask(redacted_pipeline)

    def ids_and_scores(result, doc_id):
        # Document ids are random per store, so compare them relative to it.
        def rel(value):
            return value.replace(doc_id, "DOC") if isinstance(value, str) else value

        return (
            [(rel(c["id"]), c["score"]) for c in result["chunks"]],
            [(rel(s.get("id")), s.get("score")) for s in result["sources"]],
            [s["name"] for s in result["steps"]],
        )

    redacted_ids = ids_and_scores(redacted, redacted_pipeline["doc"].id)
    assert redacted_ids[0], "expected retrieved chunks"
    assert all(chunk_id.startswith("DOC") for chunk_id, _ in redacted_ids[0])
    assert ids_and_scores(plain, plain_pipeline["doc"].id) == redacted_ids
    assert redacted["trace_id"] == redacted_pipeline["orchestrator"]._telemetry.list()[-1].id
    assert all(isinstance(s["duration_ms"], float | int) for s in redacted["steps"])
    assert all(isinstance(s["started_at"], str) for s in redacted["steps"])


# ---------------------------------------------------------------------------
# Detector precision and payload walking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kept", "removed"),
    [
        ("The inspection on 2025-11-30 found corrosion", "2025-11-30", None),
        ("Date of birth: 04/12/1988", None, "04/12/1988"),
        ("She was born 1988-04-12 in Austin", None, "1988-04-12"),
        ("Upgrade to v1.2.3.4 today", "v1.2.3.4", None),
        ("Running version 1.2.3.4 in prod", "1.2.3.4", None),
        ("The host 10.0.0.5 is down", None, "10.0.0.5"),
        ("Not an address: 10.0.0.256", "10.0.0.256", None),
        ("In my opinion the password rule is fine", "opinion the password", None),
    ],
)
def test_detector_precision(text, kept, removed):
    out, _ = redact_text(text)
    if kept is not None:
        assert kept in out
    if removed is not None:
        assert removed not in out


def test_redaction_is_idempotent():
    once, _ = redact_text(f"SSN {SSN}, mail {EMAIL}")
    twice, changed = redact_text(once)
    assert twice == once
    assert changed is False


def test_redact_payload_keeps_identifiers_and_numbers():
    payload = {
        "id": "doc-2145550142",
        "trace_id": "123-45-6789",
        "score": 0.8123,
        "duration_ms": 2145550142,
        "snippet": f"call {PHONE}",
        "nested": [{"chunk_id": "c-1", "text": EMAIL}],
    }
    out, changed = redact_payload(payload)
    assert changed is True
    assert out["id"] == payload["id"]
    assert out["trace_id"] == payload["trace_id"]
    assert out["score"] == payload["score"]
    assert out["duration_ms"] == payload["duration_ms"]
    assert out["nested"][0]["chunk_id"] == "c-1"
    assert PHONE not in out["snippet"]
    assert EMAIL not in out["nested"][0]["text"]
    assert payload["snippet"] == f"call {PHONE}", "input must not be mutated"


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


@pytest.fixture()
def client():
    from app.main import app
    from app.services import ServiceContainer, get_container

    with tempfile.TemporaryDirectory() as tmpdir:
        container = ServiceContainer(base_path=Path(tmpdir))
        app.dependency_overrides[get_container] = lambda: container
        yield TestClient(app)
        app.dependency_overrides.clear()


def test_policy_posture_and_install_report_state_effective_redaction(client, monkeypatch):
    monkeypatch.setenv("AUTORAG_PII_REDACT", "false")

    policy = client.get("/config/policy").json()
    assert policy["guardrails"]["pii_redaction_required"] is True
    assert policy["guardrails"]["pii_redaction_active"] is True
    assert policy["pii_redaction"]["active"] is True
    assert "ignored" in policy["pii_redaction"]["reason"]

    posture = client.get("/security/posture").json()
    checks = {item["id"]: item for item in posture["checks"]}
    assert checks["pii_redaction"]["status"] == "pass"
    assert "Names and street addresses are not detected" in checks["pii_redaction"]["detail"]
    assert posture["settings"]["pii_redaction_required"] is True
    assert posture["settings"]["pii_redaction_active"] is True

    report = client.get("/install/report").json()
    assert report["policy"]["pii_redaction"]["active"] is True
    report_checks = {item["id"]: item for item in report["security"]["checks"]}
    assert report_checks["pii_redaction"]["status"] == "pass"
