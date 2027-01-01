"""PII redaction follows data_policy.pii_redaction_required (issue #168).

The policy field decides whether redaction runs. AUTORAG_PII_REDACT can turn
redaction on for a config that does not require it, never off for one that
does. When active, nothing that leaves answer() or is persisted for the query
(trace, query cache, conversation memory) carries the raw PII.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sqlite3
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import pii_detector
from app.core.cache import CacheManager
from app.core.decision_logger import RAGDecisionLogger
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.memory import ConversationMemory
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.pii_detector import pii_redaction_state, redact_payload, redact_text
from app.core.planner import Planner
from app.core.smart_planner import SmartPlanner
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


def build_pipeline(
    tmp_path,
    monkeypatch,
    *,
    required: bool,
    retrieval: RetrievalDefaults | None = None,
    doc_text: str = DOC_TEXT,
):
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)

    store = DocumentStore(tmp_path / "documents.db")
    doc = store.add(title="Staff contact sheet", text=doc_text)
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, rerank_top_k=5,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    config = AppConfig(
        retrieval=retrieval or RetrievalDefaults(
            embedding_model="", use_reranking=False, dense_k=1, sparse_k=1,
            rerank_pool=5, top_n=1, planner_mode="simple", multi_resolution=False,
            enforce_evidence_contract=False, flare_generation=False,
        ),
        data_policy=ClientDataPolicy(pii_redaction_required=required),
    )
    telemetry_path = tmp_path / "traces.json"
    memory = ConversationMemory()
    # As in services.py: the smart planner unless the config asks for the simple one.
    planner = Planner(config) if config.retrieval.planner_mode == "simple" else SmartPlanner(config)
    orchestrator = Orchestrator(
        planner, engine, Gatherer(engine), ProviderFactory(),
        TelemetryStore(telemetry_path), memory_store=memory,
    )
    orchestrator.rebuild(config)
    orchestrator._provider = RepeatingProvider()
    # Training logs go to a temporary directory so the test can read them.
    training_logs = RAGDecisionLogger(log_dir=tmp_path / "rag_training_logs")
    orchestrator._decision_logger = training_logs
    return {
        "training_logs": training_logs,
        "orchestrator": orchestrator,
        "doc": doc,
        "disk_cache": disk_cache,
        "telemetry_path": telemetry_path,
        "memory": memory,
    }


def persisted_text(pipeline) -> dict[str, str]:
    rows = pipeline["disk_cache"]._get_conn().execute("SELECT result FROM query_cache").fetchall()
    return {
        "trace_file": pipeline["telemetry_path"].read_text(encoding="utf-8"),
        "disk_cache": "\n".join(row[0] if isinstance(row[0], str) else row[0].decode() for row in rows),
        "conversation_memory": repr(pipeline["memory"]._conversations)
        + repr(pipeline["memory"]._episodic_memories),
        "trace_bundle": pipeline["orchestrator"].export_trace_json() or "",
        "training_logs": training_log_text(pipeline),
    }


def training_log_text(pipeline) -> str:
    logger = pipeline["training_logs"]
    logger.flush()
    return "\n".join(path.read_text(encoding="utf-8") for path in sorted(logger.log_dir.glob("*.jsonl")))


def assert_no_pii(text: str, where: str) -> None:
    for value in PII:
        assert value not in text, f"{value!r} leaked into {where}"


async def ask(pipeline, **kwargs) -> dict:
    return await pipeline["orchestrator"].answer(QUESTION, conversation_id="conv-1", **kwargs)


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
    assert pipeline["disk_cache"]._get_conn().execute("SELECT COUNT(*) FROM query_cache").fetchone()[0] == 1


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
    # The stream carries each generation's redacted text, as the unredacted
    # path carries each generation's raw text. The final result is the
    # source of truth for the answer, since later steps can still change it.
    generations = [e for e in events if '"name": "generation' in e]
    assert generations
    assert stream == redact_text(REPEATED)[0] * len(generations)
    assert_no_pii(result["answer"], "answer")


DOB = "04/12/1987"
LONG_RAW_ANSWER = (
    f"Dana Whitfield handles payroll for the whole office and answers most questions "
    f"within a day. Write to {EMAIL} or call {PHONE} on weekdays before five. "
    f"Her SSN on file is {SSN}, and she was born on {DOB} in Austin, Texas [1]. "
    "Questions about bonuses go through the same contact, and so do tax forms."
)


class CharStreamingProvider:
    """Fake LLM that streams one character at a time and records the stream."""

    def __init__(self, sink: list[str]) -> None:
        self.sink = sink
        self.emitted_before_last_char: int | None = None

    async def chat(self, messages, **kwargs) -> str:
        return LONG_RAW_ANSWER

    async def chat_stream(self, messages, **kwargs) -> AsyncIterator[str]:
        for index, char in enumerate(LONG_RAW_ANSWER):
            if index == len(LONG_RAW_ANSWER) - 1 and self.emitted_before_last_char is None:
                self.emitted_before_last_char = len("".join(self.sink))
            yield char


@pytest.mark.asyncio
async def test_streaming_is_incremental_and_redacted_char_by_char(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    tokens: list[str] = []
    steps: list[str] = []
    provider = CharStreamingProvider(tokens)
    pipeline["orchestrator"]._provider = provider

    await ask(pipeline, on_token=tokens.append, on_step=lambda step: steps.append(step.name))

    stream = "".join(tokens)
    for value in (*PII, DOB):
        assert value not in stream
    generations = [name for name in steps if name.startswith("generation")]
    assert stream == redact_text(LONG_RAW_ANSWER)[0] * len(generations)
    # Real streaming: most of the answer arrives while the model is still
    # generating, in many pieces, not as one chunk at the end.
    assert provider.emitted_before_last_char is not None
    assert provider.emitted_before_last_char > len(LONG_RAW_ANSWER) // 2
    assert len(tokens) > 20


def cache_files_bytes(db_path: Path) -> bytes:
    data = b""
    for path in db_path.parent.glob(db_path.name + "*"):
        data += path.read_bytes()
    return data


@pytest.mark.asyncio
async def test_disk_cache_file_never_holds_the_raw_question(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    question = f"Who handles payroll? My SSN is {SSN} and my email is {EMAIL}."

    await pipeline["orchestrator"].answer(question, conversation_id="conv-1")

    disk_cache = pipeline["disk_cache"]
    rows = disk_cache._get_conn().execute("SELECT query_normalized FROM query_cache").fetchall()
    assert rows, "the answer should have been cached"
    assert all(row[0] == "" for row in rows)
    disk_cache.close()
    data = cache_files_bytes(tmp_path / "query-cache.db")
    for value in (SSN, EMAIL, "who handles payroll"):
        assert value.encode() not in data, f"{value!r} found in the cache database file"


def test_disk_cache_drops_rows_written_by_older_versions(tmp_path):
    """Old rows hold the question and an unredacted result blob; both go."""
    db_path = tmp_path / "cache.db"
    DiskQueryCache(QueryCacheConfig(db_path=db_path)).close()
    conn = sqlite3.connect(db_path)
    old_result = json.dumps({"answer": f"Call {PHONE}", "chunks": [{"snippet": SSN}]}).encode()
    conn.execute(
        "INSERT INTO query_cache VALUES (?, ?, '', 1, 'balanced', '{}', ?, ?, 0)",
        ("old", f"reach me at {EMAIL}", old_result, 0.0),
    )
    # A row written by this version (empty query_normalized) is kept.
    conn.execute(
        "INSERT INTO query_cache VALUES (?, '', '', 1, 'balanced', '{}', ?, ?, 0)",
        ("new", b'{"answer": "[EMAIL_REDACTED]"}', 0.0),
    )
    conn.commit()
    conn.close()
    assert EMAIL.encode() in db_path.read_bytes()
    assert PHONE.encode() in db_path.read_bytes()

    DiskQueryCache(QueryCacheConfig(db_path=db_path)).close()

    data = cache_files_bytes(db_path)
    for value in (EMAIL, PHONE, SSN):
        assert value.encode() not in data, value
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT key FROM query_cache").fetchall() == [("new",)]
    conn.close()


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


@pytest.mark.parametrize(
    ("text", "kept", "removed"),
    [
        ("The inspection on 2025-11-30 found corrosion", "2025-11-30", None),
        ("Date of birth: 04/12/1988", None, "04/12/1988"),
        ("She was born 1988-04-12 in Austin", None, "1988-04-12"),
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
    posture = client.get("/security/posture").json()
    checks = {item["id"]: item for item in posture["checks"]}
    assert checks["pii_redaction"]["status"] == "pass"
    assert posture["settings"]["pii_redaction_required"] is True
    assert posture["settings"]["pii_redaction_active"] is True

    report = client.get("/install/report").json()
    assert report["policy"]["pii_redaction"]["active"] is True
    report_checks = {item["id"]: item for item in report["security"]["checks"]}
    assert report_checks["pii_redaction"]["status"] == "pass"


# ---------------------------------------------------------------------------
# Review of #182: values that left without passing through the choke point
# ---------------------------------------------------------------------------

# The email starts at character 45, so a 50-character preview cuts it.
QUESTION_WITH_PII = f"Please confirm the payroll contact listed as {EMAIL} and SSN {SSN}"
EMAIL_LOCAL = "dana.whitfield"


def assert_no_partial_email(text: str, where: str) -> None:
    """Any piece of the address is a leak, not only the whole of it."""
    assert EMAIL_LOCAL not in text, f"part of {EMAIL!r} leaked into {where}"
    assert "@example" not in text, f"part of {EMAIL!r} leaked into {where}"
    assert "dana.whit" not in text, f"part of {EMAIL!r} leaked into {where}"


@pytest.mark.asyncio
async def test_progress_events_never_carry_the_question(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    events: list[dict] = []
    stages: list[str] = []

    await pipeline["orchestrator"].answer(
        QUESTION_WITH_PII, on_progress=events.append, on_stage=stages.append
    )

    blob = json.dumps(events)
    assert any("detail" in event for event in events)
    assert "dana" not in blob.lower(), blob
    assert SSN not in blob
    assert "cache" in stages, "stage names pass through unchanged"


@pytest.mark.asyncio
async def test_training_logs_hold_no_pii(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)

    await pipeline["orchestrator"].answer(QUESTION_WITH_PII)

    logs = training_log_text(pipeline)
    files = {path.name.split("_2")[0] for path in pipeline["training_logs"].log_dir.glob("*.jsonl")}
    assert {"gate_decisions", "route_decisions", "retrieval_verdicts", "answer_quality"} <= files
    assert "[EMAIL_REDACTED]" in logs
    assert_no_pii(logs, "training logs")
    assert_no_partial_email(logs, "training logs")


def test_learned_router_and_decision_logger_get_redacted_arguments():
    from app.core.orchestrator import _RequestRedactor

    calls: list[tuple] = []

    class Recorder:
        def log_gate_decision(self, *args, **kwargs):
            calls.append((args, kwargs))

    writer = _RequestRedactor(True).writer(Recorder())
    writer.log_gate_decision(f"ask {EMAIL}", reasoning=f"mentions {PHONE}", confidence=0.5)

    assert_no_pii(repr(calls), "decision logger call")
    assert calls[0][1]["confidence"] == 0.5


# Values placed so each kind of cut lands inside one: the first sentence ends
# inside an address (split('.')), and characters 100, 150 and 200 fall inside
# the second, third and fourth.
STRADDLE_EMAILS = (
    "dana.whitfield@example.com",
    "dana.whitley@example.com",
    "dana.whitman@example.com",
    "dana.whitney@example.com",
)


def straddle_text() -> str:
    parts = ["Payroll owner dana.whitfield@example.com handles payroll questions"]
    for limit, email in zip((100, 150, 200), STRADDLE_EMAILS[1:], strict=True):
        filler = " payroll" * 20
        head = " ".join(parts)
        pad = (filler * 3)[: max(0, limit - 5 - len(head) - 1)]
        parts.append(f"{pad} {email}")
    return " ".join(parts) + " for payroll."


def assert_no_partial_values(text: str, where: str) -> None:
    """Every address starts with "dana", and "dana" appears nowhere else, so
    any "dana" that is not part of a whole address is a cut-off piece."""
    whole = sum(text.count(email) for email in STRADDLE_EMAILS)
    assert text.lower().count("dana") == whole, f"part of an address in {where}: {text[:400]!r}"
    assert text.count("@example") == whole, f"part of an address in {where}"


@pytest.mark.parametrize("method", ["format_with_citations", "compress_simple", "compress_extractive"])
def test_compressor_redacts_before_cutting(method):
    from app.core.compression import ContextCompressor
    from app.core.gatherer import EvidenceChunk

    text = straddle_text()
    chunk = EvidenceChunk(id="c1", title="Staff", snippet=text, score=0.9)
    compressor = ContextCompressor(max_tokens=40)  # forces compress_simple to truncate
    redact = lambda value: redact_text(value)[0]  # noqa: E731

    if method == "format_with_citations":
        context, citations = compressor.format_with_citations([chunk], redact=redact)
    elif method == "compress_simple":
        out = compressor.compress_simple([chunk, chunk], redact=redact)
        context, citations = out.text, out.citations
    else:
        out = compressor.compress_extractive([chunk], query="payroll owner", redact=redact)
        context, citations = out.text, out.citations

    previews = json.dumps(citations)
    for email in STRADDLE_EMAILS:
        assert email not in previews
    assert_no_partial_values(previews, f"{method} citations")
    assert_no_partial_values(context, f"{method} context")


@pytest.mark.asyncio
async def test_cut_previews_and_fallback_answer_leak_no_partial_value(tmp_path, monkeypatch):
    # The pipeline wraps chunk text in a source marker, which moves every
    # offset, so here the addresses sit back to back and almost any cut
    # lands inside one; the first sentence still ends inside the first.
    doc_text = "Payroll owners " + " ".join(STRADDLE_EMAILS * 3) + " handle payroll."
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True, doc_text=doc_text)
    pipeline["orchestrator"]._provider = None  # the context summary becomes the answer

    result = await pipeline["orchestrator"].answer("Who is the payroll owner?", conversation_id="conv-1")

    assert result["sources"], "expected a citation"
    blob = json.dumps(result, default=str)
    for email in STRADDLE_EMAILS:
        assert email not in blob
    assert_no_partial_values(blob, "response")
    for where, text in persisted_text(pipeline).items():
        assert_no_partial_values(text, where)


class FailingStreamProvider:
    """Streams half of a phone number, then fails."""

    async def chat(self, messages, **kwargs) -> str:
        from app.core.providers import ProviderError

        raise ProviderError("down")

    async def chat_stream(self, messages, **kwargs) -> AsyncIterator[str]:
        from app.core.providers import ProviderError

        yield "Her number is 214-555-"
        raise ProviderError("connection reset")


@pytest.mark.asyncio
async def test_provider_failure_mid_stream_drops_the_held_back_tail(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    pipeline["orchestrator"]._provider = FailingStreamProvider()
    tokens: list[str] = []

    result = await ask(pipeline, on_token=tokens.append)

    assert "214-555" not in "".join(tokens)
    assert "214-555" not in json.dumps(result, default=str)


class RecordingProgress:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def __call__(self, done: int, total: int, question: str) -> None:
        self.questions.append(question)


@pytest.mark.asyncio
async def test_golden_eval_results_and_reports_hold_no_pii(tmp_path, monkeypatch):
    from app.core.golden_eval import EvalRunStore, GoldenSetEvaluator, GoldenSetStore, GoldenTestCase

    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    golden = GoldenSetStore(tmp_path / "golden.json")
    golden.create_set("payroll", [GoldenTestCase(question=QUESTION_WITH_PII, id="case-1")])
    runs = EvalRunStore(tmp_path / "runs" / "eval_runs.json")
    progress = RecordingProgress()

    result = await GoldenSetEvaluator(golden, runs).run_batch(
        pipeline["orchestrator"], "payroll", on_progress=progress
    )

    assert "[EMAIL_REDACTED]" in result.individual_results[0].question
    stored = "\n".join(path.read_text(encoding="utf-8") for path in (tmp_path / "runs").rglob("*.json"))
    assert "eval_reports" in result.report_path
    assert_no_pii(stored, "eval runs and reports")
    assert_no_pii(" ".join(progress.questions), "eval progress")


def default_retrieval(planner_mode: str) -> RetrievalDefaults:
    defaults = RetrievalDefaults(embedding_model="", use_reranking=False)
    assert not defaults.flare_generation and not defaults.enforce_evidence_contract and defaults.multi_resolution
    assert defaults.planner_mode != "simple", "the smart planner is the default"
    return defaults if planner_mode == "default" else defaults.model_copy(update={"planner_mode": planner_mode})


def test_stored_traces_are_redacted_when_returned(client):
    from app.services import get_container

    container = client.app.dependency_overrides[get_container]()
    container.telemetry.record(
        prompt=f"mail {EMAIL}", answer=f"call {PHONE}", metrics={"note": f"SSN {SSN}", "chunks": 2}
    )

    for route in ("/query/traces", "/monitoring/traces"):
        response = client.get(route)
        assert response.status_code == 200, response.text
        body = response.text
        assert "[EMAIL_REDACTED]" in body
        assert_no_pii(body, route)
        assert response.json()[-1]["metrics"]["chunks"] == 2
    # Redacted on read: the file itself is not rewritten.
    assert EMAIL in container.telemetry._path.read_text(encoding="utf-8")


def test_failed_config_update_does_not_change_reported_redaction(client, monkeypatch):
    from app.services import get_container

    container = client.app.dependency_overrides[get_container]()
    off = container.config_store.read().model_copy(deep=True)
    off.data_policy.pii_redaction_required = False
    container.apply_config(off)
    assert container.orchestrator.pii_redaction_state().active is False

    def refuse(cfg):
        raise RuntimeError("runtime policy check failed")

    monkeypatch.setattr(container, "_enforce_runtime_policy", refuse)
    on = off.model_copy(deep=True)
    on.data_policy.pii_redaction_required = True
    response = client.put("/config", json=on.model_dump(mode="json"))
    assert response.status_code == 400

    assert container.orchestrator.pii_redaction_state().active is False
    policy = client.get("/config/policy").json()
    assert policy["pii_redaction"]["active"] is False
    assert policy["guardrails"]["pii_redaction_active"] is False
    # Every field reads the config that is still running, not the refused one.
    assert policy["data_policy"]["pii_redaction_required"] is False
    assert policy["guardrails"]["pii_redaction_required"] is False
    assert policy["pii_redaction"]["required"] is False
    posture = client.get("/security/posture").json()
    assert {c["id"]: c for c in posture["checks"]}["pii_redaction"]["status"] == "warn"
    assert posture["settings"]["pii_redaction_active"] is False
    report = client.get("/install/report").json()
    assert report["policy"]["pii_redaction"]["active"] is False
    assert report["policy"]["data_policy"]["pii_redaction_required"] is False


@pytest.mark.asyncio
async def test_artifact_routes_redact_document_text(tmp_path, monkeypatch):
    from app.routers import artifact_routes

    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    orchestrator = pipeline["orchestrator"]
    monkeypatch.setattr(artifact_routes, "get_orchestrator", lambda: orchestrator)
    monkeypatch.setattr(orchestrator, "get_graph_data", lambda: {
        "entities": [{"name": "Dana", "type": "person", "description": f"reach at {EMAIL}"}],
        "relationships": [],
        "communities": [{"id": "community_1", "entities": ["Dana"], "summary": f"SSN {SSN}"}],
    })
    monkeypatch.setattr(orchestrator, "get_raptor_data", lambda: {
        "trees": {"doc-1": {"doc_id": "doc-1", "root_id": "r", "nodes": [
            {"id": "n1", "title": "t", "summary": f"call {PHONE}", "level": 0, "children": [], "parent": None},
        ]}},
    })

    graph = await artifact_routes.get_graph_data()
    raptor = await artifact_routes.get_raptor_data()

    assert_no_pii(json.dumps(graph), "graph artifact")
    assert_no_pii(json.dumps(raptor), "raptor artifact")
    assert graph["communities"][0]["id"] == "community_1"
    assert raptor["trees"]["doc-1"]["nodes"][0]["level"] == 0


# ---------------------------------------------------------------------------
# Second re-check of #182: values that were split, cut, reordered or filed
# under an identifier key before they reached the redaction at the exit
# ---------------------------------------------------------------------------

LOCAL_PHONE = "(555) 867-5309"
DOB = "03/14/1985"
# Pieces that word lists and trimming used to cut out of the values above.
FRAGMENTS = ("867-5309", "dana", "whitfield", DOB, EMAIL, SSN, LOCAL_PHONE)

# Nothing here says "Dana" except the address, so any "dana" in the output is
# a piece of it. "d.o.b." ends a sentence for the evaluator's trimming, which
# separates the date from it.
FRAGMENT_DOC = (
    f"Payroll contact record. Email {EMAIL}. Phone {LOCAL_PHONE}. "
    f"Employee d.o.b. {DOB} is on file for payroll checks."
)
FRAGMENT_QUESTION = f"Which payroll contact uses {EMAIL} and phone {LOCAL_PHONE}?"
# The model writes values inside "(Source: ...)", which the citation
# verifier used to store under the exempt key "id".
FRAGMENT_REPLY = (
    f"The payroll contact uses {EMAIL} and {LOCAL_PHONE}, d.o.b. {DOB} "
    f"(Source: {EMAIL}, SSN {SSN}) [1]."
)


class FragmentProvider:
    async def chat(self, messages, **kwargs) -> str:
        return FRAGMENT_REPLY

    async def chat_stream(self, messages, **kwargs) -> AsyncIterator[str]:
        for i in range(0, len(FRAGMENT_REPLY), 9):
            yield FRAGMENT_REPLY[i:i + 9]


def assert_no_fragments(text: str, where: str) -> None:
    lowered = text.lower()
    for fragment in FRAGMENTS:
        assert fragment.lower() not in lowered, f"{fragment!r} leaked into {where}"


async def ask_everywhere(pipeline, question: str) -> dict[str, str]:
    tokens: list[str] = []
    steps: list[dict] = []
    events: list[dict] = []
    result = await pipeline["orchestrator"].answer(
        question,
        conversation_id="conv-1",
        on_token=tokens.append,
        on_step=lambda step: steps.append(pipeline_step_to_public_dict(step)),
        on_progress=events.append,
    )
    assert "generation" in [step["name"] for step in result["steps"]]
    return {
        "response": json.dumps(result, default=str),
        "stream": "".join(tokens),
        "step_events": json.dumps(steps, default=str),
        "progress": json.dumps(events, default=str),
        **persisted_text(pipeline),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("planner_mode", ["default", "simple"])
@pytest.mark.parametrize("old_defaults", [False, True])
async def test_default_settings_leak_no_values_or_fragments(tmp_path, monkeypatch, planner_mode, old_defaults):
    """Check both planners with fresh settings and the previous saved defaults."""
    retrieval = default_retrieval(planner_mode)
    if old_defaults:
        retrieval.flare_generation = retrieval.enforce_evidence_contract = True
    pipeline = build_pipeline(
        tmp_path, monkeypatch, required=True,
        retrieval=retrieval, doc_text=FRAGMENT_DOC,
    )
    pipeline["orchestrator"]._provider = FragmentProvider()

    surfaces = await ask_everywhere(pipeline, FRAGMENT_QUESTION)

    assert surfaces["training_logs"], "expected training log files"
    for where, text in surfaces.items():
        assert_no_fragments(text, where)


@pytest.mark.asyncio
async def test_model_text_in_a_citation_is_redacted(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    pipeline["orchestrator"]._provider = FragmentProvider()

    result = await ask(pipeline)

    step = next(s for s in result["steps"] if s["name"] == "citation_verification")
    invalid = step["details"]["invalid_citations"]
    assert invalid and all("id" not in item for item in invalid), invalid
    assert "[EMAIL_REDACTED]" in json.dumps(invalid)
    for where, text in {"response": json.dumps(result), **persisted_text(pipeline)}.items():
        assert_no_pii(text, where)


@pytest.mark.asyncio
async def test_word_lists_are_recorded_as_counts_when_redacting(tmp_path, monkeypatch):
    pipeline = build_pipeline(
        tmp_path, monkeypatch, required=True,
        retrieval=default_retrieval("default"), doc_text=FRAGMENT_DOC,
    )
    pipeline["orchestrator"]._provider = FragmentProvider()

    result = await pipeline["orchestrator"].answer(FRAGMENT_QUESTION)

    planning = next(s for s in result["steps"] if s["name"] == "planning")["details"]
    assert "expanded_terms" not in planning
    assert planning["expanded_terms_count"] > 0
    blob = json.dumps(result["steps"])
    for key in ("missing_aspects", "slot_fill_queries", "suggested_retrievals",
                "refined_query", "clarification_queries", "expanded_terms"):
        assert f'"{key}"' not in blob, key
    assert '"missing_aspects_count"' in blob


@pytest.mark.asyncio
async def test_date_of_birth_separated_by_sentence_trimming_is_redacted(tmp_path, monkeypatch):
    doc = f"Employee record for payroll. d.o.b. {DOB} is on file for payroll checks."
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True, doc_text=doc)
    pipeline["orchestrator"]._provider = None  # the context summary becomes the answer

    result = await pipeline["orchestrator"].answer("What is on file for payroll checks?", conversation_id="c")

    assert result["chunks"], "expected a retrieved chunk"
    for where, text in {"response": json.dumps(result), **persisted_text(pipeline)}.items():
        assert DOB not in text, f"date of birth leaked into {where}"


# Summaries cut at a fixed length before anything is redacted.


def test_tree_summaries_never_cut_inside_a_value():
    from app.core.hierarchy import HierarchyBuilder

    builder = HierarchyBuilder(summary_max_length=60)
    text = "Payroll questions go to the office of dana.whitfield@example.com today."
    assert text.index(EMAIL) < 60 < text.index(EMAIL) + len(EMAIL)

    summary = builder._summarize_cluster_extractive([text])

    assert "dana" not in summary.lower() or EMAIL in summary, summary


@pytest.mark.asyncio
async def test_graph_community_summary_never_cut_inside_a_value():
    from app.core.graph_rag import Community, GraphRAG

    reply = "x" * 290 + f" {EMAIL} more"

    class Summarizer:
        async def chat(self, messages, **kwargs) -> str:
            return reply

    graph = GraphRAG()
    graph.communities = [Community(id=1, entities=["Payroll", "Office"])]
    await graph.summarize_communities(Summarizer())

    summary = graph.communities[0].summary
    assert "dana" not in summary.lower(), summary[-40:]


@pytest.mark.asyncio
async def test_exception_leaving_answer_is_redacted(tmp_path, monkeypatch):
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True)
    orchestrator = pipeline["orchestrator"]

    async def fail(query, *args, **kwargs):
        raise RuntimeError(f"evaluator could not parse {query!r}")

    monkeypatch.setattr(orchestrator._retrieval_evaluator, "evaluate", fail)

    with pytest.raises(RuntimeError) as raised:
        await orchestrator.answer(QUESTION_WITH_PII)

    assert "[EMAIL_REDACTED]" in str(raised.value)
    assert_no_pii(str(raised.value), "exception message")


def test_stream_error_event_is_redacted(client, monkeypatch):
    from app.services import get_container

    container = client.app.dependency_overrides[get_container]()

    async def fail(*args, **kwargs):
        raise RuntimeError(f"failed on {EMAIL} / {SSN}")

    monkeypatch.setattr(container.orchestrator, "answer", fail)

    response = client.post("/query/stream", json={"question": "who handles payroll?"})

    assert response.status_code == 200
    assert '"error"' in response.text
    assert "[EMAIL_REDACTED]" in response.text
    assert_no_pii(response.text, "stream error event")


@pytest.mark.asyncio
async def test_planner_failure_log_holds_only_the_exception_type(capsys):
    class Failing:
        async def chat(self, messages, **kwargs) -> str:
            raise ValueError(f"could not analyse: {messages[-1]['content']}")

    planner = SmartPlanner(AppConfig())
    planner.set_provider(Failing())

    await planner.analyze_query_llm(QUESTION_WITH_PII)

    out = capsys.readouterr().out
    assert "ValueError" in out
    assert_no_pii(out, "log")


# ---------------------------------------------------------------------------
# Third re-check of #182: failed config updates, value memory cap, the
# echoed conversation_id
# ---------------------------------------------------------------------------


def _reported_redaction(client) -> dict[str, bool]:
    policy = client.get("/config/policy").json()
    posture = client.get("/security/posture").json()
    report = client.get("/install/report").json()
    return {
        "policy.active": policy["pii_redaction"]["active"],
        "policy.required": policy["pii_redaction"]["required"],
        "policy.data_policy": policy["data_policy"]["pii_redaction_required"],
        "policy.guardrails": policy["guardrails"]["pii_redaction_active"],
        "posture.active": posture["settings"]["pii_redaction_active"],
        "posture.required": posture["settings"]["pii_redaction_required"],
        "report.active": report["policy"]["pii_redaction"]["active"],
        "report.data_policy": report["policy"]["data_policy"]["pii_redaction_required"],
    }


def _fail_provider_build(container, monkeypatch):
    def refuse(provider_config):
        raise RuntimeError("provider could not be built")

    monkeypatch.setattr(container.provider_factory, "build", refuse)


def _fail_retrieval_reconfigure(container, monkeypatch):
    def refuse(config, rebuild=None):
        raise RuntimeError("retrieval reconfigure failed")

    monkeypatch.setattr(container.retrieval_engine, "reconfigure", refuse)


def _fail_bq_config(container, monkeypatch):
    def refuse(config, enabled=None, rebuild=True):
        raise RuntimeError("binary retrieval config failed")

    monkeypatch.setattr(container.retrieval_engine, "set_bq_config", refuse)


@pytest.mark.parametrize("required_before", [True, False])
@pytest.mark.parametrize(
    "fail", [_fail_provider_build, _fail_retrieval_reconfigure, _fail_bq_config],
    ids=["provider_build", "retrieval_reconfigure", "bq_config"],
)
def test_failed_config_update_changes_nothing(client, monkeypatch, required_before, fail):
    """A PUT /config that fails part way leaves the running config in place."""
    from app.schemas.config import ProviderConfig
    from app.services import get_container

    container = client.app.dependency_overrides[get_container]()
    before = container.config_store.read().model_copy(deep=True)
    before.data_policy.pii_redaction_required = required_before
    container.apply_config(before)
    container.config_store.write(before)
    assert container.orchestrator.pii_redaction_state().active is required_before
    reported_before = _reported_redaction(client)
    assert set(reported_before.values()) == {required_before}
    planners_before = (container.simple_planner._config, container.smart_planner._config)
    planner_before = container.planner
    retrieval_before = container.retrieval_engine._config

    update = before.model_copy(deep=True)
    update.data_policy.pii_redaction_required = not required_before
    update.retrieval.planner_mode = "simple" if before.retrieval.planner_mode != "simple" else "smart"
    update.retrieval.top_n = before.retrieval.top_n + 1
    update.provider = ProviderConfig(name="ollama", base_url="http://127.0.0.1:11434", model="fake-model")
    fail(container, monkeypatch)
    response = client.put("/config", json=update.model_dump(mode="json"))
    assert response.status_code == 400, response.text

    orchestrator = container.orchestrator
    assert orchestrator.pii_redaction_state().active is required_before
    assert orchestrator._config.data_policy.pii_redaction_required is required_before
    assert _reported_redaction(client) == reported_before
    assert container.planner is planner_before and orchestrator._planner is planner_before
    assert (container.simple_planner._config, container.smart_planner._config) == planners_before
    assert container.retrieval_engine._config is retrieval_before
    assert container.config_store.read().data_policy.pii_redaction_required is required_before

    response = client.post("/query", json={"question": f"Who uses {EMAIL} and {PHONE}?"})
    assert response.status_code == 200, response.text
    if required_before:
        assert_no_pii(response.text, "query response after a failed update")
    else:
        assert EMAIL in response.text, "redaction must stay off, as before the update"


@pytest.mark.asyncio
async def test_retrieval_with_thousands_of_values_reports_a_full_value_memory(tmp_path, monkeypatch):
    from app.core.pii_detector import MAX_REMEMBERED_VALUES

    rows = [f"Contact {i}: user{i}@example.com, (214) 555-{i:04d}." for i in range(3000)]
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True, doc_text=" ".join(rows))
    engine = pipeline["orchestrator"]._retrieval
    # One chunk holds every row, so the retrieval carries all 6000 values.
    engine.reconfigure(HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, rerank_top_k=5, chunk_size=200_000,
    ))
    assert len(engine._chunks) == 1

    result = await pipeline["orchestrator"].answer("Which contact uses user7@example.com?")

    assert result["metrics"]["value_memory_full"] is True
    assert MAX_REMEMBERED_VALUES < 6000
    for where, text in {"response": json.dumps(result), **persisted_text(pipeline)}.items():
        assert "user7@example.com" not in text, where
        assert "555-0007" not in text, where


@pytest.mark.parametrize(
    "conversation_id",
    [EMAIL, f"session {EMAIL}", PHONE, SSN, "conv/1", "x" * 129, " leading-space"],
)
def test_conversation_id_must_be_an_id(client, conversation_id):
    for route in ("/query", "/query/stream"):
        response = client.post(route, json={"question": "hello", "conversation_id": conversation_id})
        assert response.status_code == 422, (route, response.text)
        assert conversation_id not in response.text, "the error must not quote the value"


@pytest.mark.parametrize("conversation_id", ["session-1", "3f2a9c1e-0b7d-4c55-9f1e-2a3b4c5d6e7f", "demo.test:2"])
def test_id_shaped_conversation_ids_are_accepted_and_echoed(client, conversation_id):
    response = client.post("/query", json={"question": "hello", "conversation_id": conversation_id})
    assert response.status_code == 200, response.text
    assert response.json()["metrics"]["conversation_id"] == conversation_id


# Review follow-ups on the cache identity, training outcomes and iteration details.


def test_training_outcomes_are_matched_by_request_not_by_redacted_text(tmp_path):
    """Two questions that read the same once redacted must not swap scores."""
    from app.core.decision_logger import RAGDecisionLogger

    logger = RAGDecisionLogger(log_dir=tmp_path / "logs")
    redacted = "Find records for [EMAIL_REDACTED]"
    for request_id in ("alice-request", "bob-request"):
        logger.log_gate_decision(query=redacted, decision="single", confidence=0.9, reasoning="", request_id=request_id)
        logger.log_route_decision(
            query=redacted, decision="single", features={}, suggested_k=5, use_rerank=True,
            max_iterations=1, request_id=request_id,
        )

    # Bob's request finishes first.
    logger.update_outcome(query=redacted, outcome_quality=0.2, request_id="bob-request")
    logger.update_outcome(query=redacted, outcome_quality=0.9, request_id="alice-request")

    assert {log.request_id: log.outcome_quality for log in logger._gate_logs} == {
        "alice-request": 0.9, "bob-request": 0.2,
    }
    assert {log.request_id: log.outcome_quality for log in logger._route_logs} == {
        "alice-request": 0.9, "bob-request": 0.2,
    }


def test_training_outcome_without_a_request_id_still_matches_on_the_question(tmp_path):
    from app.core.decision_logger import RAGDecisionLogger

    logger = RAGDecisionLogger(log_dir=tmp_path / "logs")
    logger.log_gate_decision(query="plain question", decision="single", confidence=0.9, reasoning="")
    logger.update_outcome(query="plain question", outcome_quality=0.5)
    assert logger._gate_logs[0].outcome_quality == 0.5


def test_cache_identity_differs_between_redaction_states(tmp_path, monkeypatch):
    """An answer cached with redaction off is never served once it is on."""
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    on = build_pipeline(tmp_path / "on", monkeypatch, required=True)["orchestrator"]
    off = build_pipeline(tmp_path / "off", monkeypatch, required=False)["orchestrator"]
    assert on.pii_redaction_state().active and not off.pii_redaction_state().active
    assert on._cache_config_hash(None) != off._cache_config_hash(None)

    monkeypatch.setenv("AUTORAG_PII_REDACT", "true")
    assert off.pii_redaction_state().active
    assert on._cache_config_hash(None) == off._cache_config_hash(None)


def test_an_answer_from_before_the_masking_changed_is_not_used_again(tmp_path, monkeypatch):
    orchestrator = build_pipeline(tmp_path, monkeypatch, required=True)["orchestrator"]
    before = orchestrator._cache_config_hash(None)
    monkeypatch.setattr(pii_detector, "MASKING_VERSION", pii_detector.MASKING_VERSION + 1)
    assert orchestrator._cache_config_hash(None) != before


class PromptProvider:
    """Keeps what it was sent, and answers with it."""

    def __init__(self) -> None:
        self.sent = ""

    async def chat(self, messages, **kwargs) -> str:
        text = "\n".join(message["content"] for message in messages)
        self.sent += text
        return text

    async def chat_stream(self, messages, **kwargs) -> AsyncIterator[str]:
        text = await self.chat(messages)
        for at in range(0, len(text), 7):
            yield text[at:at + 7]


@pytest.mark.asyncio
async def test_personal_data_in_documents_of_older_versions_reaches_no_model_and_no_answer(tmp_path, monkeypatch):
    text = "Payroll questions go to dana.whitfield@[FILTERED].example or to [FILTERED].office@pier.example. Payroll handles them on weekdays."
    pipeline = build_pipeline(tmp_path, monkeypatch, required=True, doc_text=text)
    provider = pipeline["orchestrator"]._provider = PromptProvider()
    tokens: list[str] = []
    result = await ask(pipeline, on_token=tokens.append)
    texts = {**persisted_text(pipeline), "prompt": provider.sent, "stream": "".join(tokens), "result": json.dumps(result, default=str)}
    assert "[EMAIL_REDACTED][FILTERED]" in provider.sent and "[EMAIL_REDACTED][FILTERED]" in texts["stream"]
    for where, said in texts.items():
        assert not [part for part in ("dana", "whitfield", "office@", "pier.example") if part in said], where


def test_later_iterations_record_the_query_length_not_its_words():
    """A refined query is built from chunk words, so its text is not recorded."""
    from app.core.orchestrator import _iteration_query_field

    refined = "payroll records dana whitfield"
    assert _iteration_query_field(True, 1, refined) == {"query_words": 4}
    assert _iteration_query_field(True, 2, refined) == {"query_words": 4}
    # The first iteration searches the question itself, which the redactor handles.
    assert _iteration_query_field(True, 0, "What is on file?") == {"query": "What is on file?"}
    # With redaction off nothing changes.
    assert _iteration_query_field(False, 1, refined) == {"query": refined}


def test_stored_trace_redaction_uses_context_from_the_whole_trace():
    """A date recognised in the prompt is also redacted where it stands alone."""
    from datetime import UTC, datetime

    from app.core.telemetry import Trace, trace_to_public_dict

    date = "03/14/1985"
    now = datetime.now(UTC)
    trace = Trace(
        id="trace-1",
        started_at=now,
        completed_at=now,
        prompt=f"My date of birth is {date}. What date is on file?",
        answer=f"The date on file is {date}.",
        metrics={},
        steps=[],
    )

    public = trace_to_public_dict(trace, redact_pii=True)

    assert date not in json.dumps(public)
    assert trace_to_public_dict(trace, redact_pii=False)["answer"] == f"The date on file is {date}."


@pytest.mark.asyncio
async def test_values_in_remembered_turns_are_registered_before_the_follow_up(tmp_path, monkeypatch):
    """A turn stored while redaction was off must not leak through a later answer."""
    date = "03/14/1985"
    pipeline = build_pipeline(tmp_path, monkeypatch, required=False)
    orchestrator = pipeline["orchestrator"]
    orchestrator._memory.record_exchange(
        conversation_id="c1",
        user_query=f"My date of birth is {date}.",
        answer="Noted.",
        metadata={},
        # As a real request records it. A turn written under another
        # screening revision is cleared before the follow-up loads memory.
        screening_revision=orchestrator._source_screener.screening_revision(),
    )
    assert date in orchestrator._memory.build_context_prompt("c1", "What date is on file?")

    config = orchestrator._config.model_copy(deep=True)
    config.data_policy.pii_redaction_required = True
    orchestrator.rebuild(config)

    class EchoDateProvider:
        async def chat(self, messages, **kwargs) -> str:
            return f"The date on file is {date} [1]."

        async def complete(self, prompt, **kwargs) -> str:
            return await self.chat([])

        async def chat_stream(self, messages, **kwargs):
            raise NotImplementedError
            yield  # pragma: no cover

    orchestrator._provider = EchoDateProvider()
    result = await orchestrator.answer("What date is on file?", conversation_id="c1")

    assert date not in json.dumps(result, default=str)
    for where, text in persisted_text(pipeline).items():
        if where == "conversation_memory":
            # The turn planted above is still there, raw, by construction.
            # What this request added to memory must be redacted.
            assert text.count(date) == 1, "the follow-up exchange stored the date again"
            continue
        assert date not in text, f"date of birth leaked into {where}"


@pytest.mark.parametrize("text,values", [
    ("|anna@pier.example|berta@quay.example|", ["anna@pier.example", "berta@quay.example"]),
    ("anna@pier.example|Fees|12", ["anna@pier.example"]),
    ("Berth|berta@quay.example\n---|---", ["berta@quay.example"]),
])
def test_an_address_ends_where_its_cell_ends(text, values):
    masked = text
    for value in values:
        masked = masked.replace(value, "\u2588" * len(value))
    assert pii_detector.mask_texts(text) == [masked]
    assert redact_text(text)[0] == re.sub("\u2588+", "[EMAIL_REDACTED]", masked)


@pytest.mark.parametrize("name", ["y\u0131ld\u0131", "\u0130pek", "gu\u017fta", "\u212aai"])
def test_every_letter_that_an_address_can_have_is_masked_in_older_documents(name):
    text = f"Write to {name}@[FILTERED].example now."
    assert name not in pii_detector.mask_texts(text, stored=True)[0] and name not in redact_text(text)[0]


@pytest.mark.parametrize("text,value", [
    ("payslip_123-45-6789.pdf", "123-45-6789"), ("123-45-6789_payslip", "123-45-6789"),
    ("card_4111 1111 1111 1111_old", "4111 1111 1111 1111"), ("4111-1111-1111-1111_a", "4111-1111-1111-1111"),
    ("ann@pier.example_letter.pdf", "ann@pier.example"), ("letter_dana_whitfield@pier.example", "letter_dana_whitfield@pier.example"),
    ("log_192.168.0.17_a2.txt", "192.168.0.17"), ("born_1984-03-12.pdf", "1984-03-12"),
    (r"Call\n214-555-0142\nor write", "214-555-0142"), (r"Call\t2145550142\r\n", "2145550142"), (r"\n123-45-6789\n", "123-45-6789"),
    (r"\n4111 1111 1111 1111\n", "4111 1111 1111 1111"), (r"\n192.168.0.17\n", "192.168.0.17"), (r"Born:\n1984-03-12\n", "1984-03-12"),
])
def test_an_underscore_and_a_written_line_break_end_a_number(text, value):
    masked = text.replace(value, "\u2588" * len(value))
    assert pii_detector.mask_texts(text) == [masked]
    assert "\u2588" not in redact_text(text)[0] and value not in redact_text(text)[0]


@pytest.mark.parametrize("name", [
    "IMG_123456789.jpg", "123456789_scan.pdf", "report_1732999999.pdf", "shop_1.7.0.0.zip", "version_10.2.3.4.zip", "tool_v_10.2.3.4", "2024-01-02_report", "scan_000\n004520_3.pdf",
])
def test_numbers_and_versions_in_file_names_stay(name):
    assert pii_detector.mask_texts(name) == [name]


@pytest.mark.parametrize("text,masked", [
    ("ann@pier.example_bob@quay.example", "#" * 16 + "_" + "#" * 16),
    ("ann@pier.example__bob.lee@quay.example_cy@pier.example.pdf", "#" * 16 + "__" + "#" * 20 + "_" + "#" * 19),
    ("ann@pier.example_%bob@quay.example", "#" * 16 + "_" + "#" * 17),
    ("8.8.8.8_x", "#######_x"), ("8.8.8.8_3.txt", "#######_3.txt"), ("8.8.8.8_", "#######_"),
])
def test_values_joined_by_an_underscore_are_all_masked(text, masked):
    assert pii_detector.mask_texts(text) == [masked.replace("#", "\u2588")]


def test_a_value_is_known_again_beside_an_underscore():
    assert pii_detector.mask_texts("Server 192.0.2.44 is new.", "log_192.0.2.44_a3.txt")[1] == "log_" + "\u2588" * 10 + "_a3.txt"


def test_a_change_of_the_masking_is_noticed() -> None:
    """Texts on a shelf are masked again when ``masking_rules`` changes, and kept answers aren't used any more. The patterns are part of that name, but this code isn't."""
    detector, memory = pii_detector.PIIDetector, pii_detector.PIIValueMemory
    code = "".join(inspect.getsource(one) for one in (
        pii_detector._emails, pii_detector._number_ranges, pii_detector._candidates,
        detector.detect, detector._validate_match, detector._luhn_check, memory, pii_detector.mask_texts, pii_detector._value_matches, pii_detector._merge_spans,
        pii_detector._literal_context_ok, pii_detector._numeric_context_ok, pii_detector._overlaps_a_span, pii_detector._phone_context_ok, pii_detector._has_birth_context, pii_detector._with_borders, pii_detector._is_file_number,
        pii_detector.left_beside_filtered))
    code += repr((pii_detector._NUMBER_SIGN, pii_detector._BEFORE_AT, pii_detector._BOUNDARY, pii_detector._JOINED_EMAIL, pii_detector._UNDERSCORES, pii_detector._DIGITS_BEFORE, pii_detector._DIGITS_AFTER,
                  pii_detector._ESCAPED_BREAK, pii_detector._WRITTEN_SSN, pii_detector._IP_BAD_BEFORE, pii_detector._IP_BAD_AFTER))
    assert (pii_detector.MASKING_VERSION, hashlib.sha256(code.encode()).hexdigest()[:12]) == (7, "871a68c506c0"), \
        "If mask_texts hides something else now, raise MASKING_VERSION. Then put the new digest here."


def test_the_masking_version_names_the_current_rules() -> None:
    """A change to the patterns or to MASKING_VERSION gives ``masking_rules`` another name. Pin both, so a change to either is seen here."""
    assert (pii_detector.MASKING_VERSION, pii_detector.masking_rules()) == (7, "7 a5b92c137583"), \
        "If the patterns or MASKING_VERSION changed, put the new MASKING_VERSION and masking_rules() here."


@pytest.mark.parametrize("text", [
    # The total of one row and the year that starts the next one.
    "2015 | 68166 | 771 | N/A | 391341\n2016 | 177077 | 142643",
    "2018 | 5127276 | 58261\n2019 | 5371635",
    "Total 391341\r2016 142643",
    # A column of figures.
    "250\n300\n350\n2016\n2017",
    "350\n40\n2016",
    # Decimal numbers, and years after a footnote sign.
    "At 122.419416 west. Rates 149.739152 and 57957.9551 and 391341.2016",
    "Forecast 20242 2025 2026 2027",
    "Total 391341 2016 142643",
])
def test_table_figures_are_no_personal_numbers(text):
    assert redact_text(text)[0] == text


@pytest.mark.parametrize("number", [
    "202-694-5148", "202 694 5148", "202.694.5148", "2026945148", "202 6945148", "202694-5148", "202694 5148", "(202) 694-5148", "(202)694-5148",
    "(202)6945148", "1-202-694-5148", "+1 202 694 5148", "+1202694 5148", "202\u00a0694\u00a05148",
    # Broken over two lines.
    "202-694\n5148", "202 694\n5148", "202\n694-5148", "202\n694 5148", "(202)\n694-5148", "(202)694\n5148", "(202)\n6945148", "+1 202694\n5148", "202694\n5148", "202\n6945148", "21909\n9999", "219\n099999", "202\n694\n5148", "(202)\n694\n5148", "219\n09\n9999",
    "219-09-9999", "219 09 9999", "219.09.9999", "219099999", "21909 9999", "219 099999", "219-099999", "21909-9999", "219 09 2016", "202 694 2016", "219-09\n9999", "219\n09-9999", "219 09\n9999",
])
def test_written_personal_numbers_stay_masked(number):
    masked = redact_text(f"Reach me at {number} today")[0]
    assert not re.search(r"\d", masked) and masked.startswith("Reach me at ") and masked.endswith(" today")
