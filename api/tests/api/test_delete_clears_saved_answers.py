"""Deleting a document clears the finished answers saved elsewhere (#210).

A trace records no source document ids, so it cannot be tied to the documents
its answer used. Like the caches and conversation memory, every delete clears
every trace, the last trace bundle and the decision logger's training logs.
Evaluation reports are evidence handed to a client: a delete leaves them, and
an operator removes one with ``DELETE /evaluation/runs/{run_id}``.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import audit as audit_module
from app.core import auth as auth_module
from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.audit import AuditAction, AuditLog
from app.core.auth import APIKeyAuth
from app.core.decision_logger import get_decision_logger
from app.core.document_acl import ACLStore
from app.core.golden_eval import AnswerMetrics, EvalRunResult, EvalRunStore, RetrievalMetrics
from app.core.paths import set_active_data_dir
from app.core.telemetry import PipelineStep
from app.core.trace_export import TraceBundle
from app.main import app
from app.routers import audit_trail, evaluation, ragfuzz_audit
from app.schemas.config import AppConfig
from app.services import ServiceContainer, get_container

GONE_MARKER = "GONE-MARKER-5512"
DAY = 86400.0
ROUTES = ["one", "all", "demo", "retention", "ragfuzz"]
NOT_KEPT = "Not kept: a document was deleted while this answer was being written."


class FakeVault:
    def set(self, key: str, value: str) -> None:
        pass

    def get(self, key: str) -> str | None:
        return None


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, ServiceContainer]]:
    monkeypatch.chdir(tmp_path)
    for name in ("AUTORAG_ENV", "ENVIRONMENT", "NODE_ENV", "AUTORAG_RAGFUZZ_ENABLED", "AUTORAG_RAGFUZZ_SECRET"):
        monkeypatch.delenv(name, raising=False)

    async def no_providers() -> list[object]:
        return []

    monkeypatch.setattr(providers, "discover_local_providers", no_providers)
    monkeypatch.setattr(hybrid_retrieval, "_get_sentence_transformer", lambda: None)
    monkeypatch.setattr(hybrid_retrieval, "_get_cross_encoder", lambda: None)
    monkeypatch.setattr(secrets_vault, "get_secrets_vault", lambda: FakeVault())
    monkeypatch.setattr(document_acl, "_acl_store", ACLStore(tmp_path / "document_acls.json"))
    monkeypatch.setattr(document_acl, "_acl_enforcer", None)
    monkeypatch.setattr(
        persistence, "_disk_query_cache",
        persistence.DiskQueryCache(persistence.QueryCacheConfig(db_path=tmp_path / "query_cache.db")),
    )
    log = AuditLog(log_dir=tmp_path / "audit")
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: log)
    monkeypatch.setattr(audit_module, "get_audit_log", lambda: log)
    monkeypatch.setattr(ragfuzz_audit, "get_audit_log", lambda: log)
    monkeypatch.setattr(evaluation, "_eval_run_store", EvalRunStore(tmp_path / "evals" / "eval_runs.json"))
    container = ServiceContainer(base_path=tmp_path / "data")
    # The logger the delete clears is the one the orchestrator writes to, under this test's directory.
    assert container.orchestrator._decision_logger is get_decision_logger()
    assert tmp_path in get_decision_logger().log_dir.parents
    from app.core import retention

    retention.resume()
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield TestClient(app), container
    finally:
        app.dependency_overrides.pop(get_container, None)
        set_active_data_dir(None)


def _ingest(client: TestClient, title: str, text: str) -> str:
    resp = client.post("/documents/text", json={"title": title, "text": text, "sync": True})
    assert resp.status_code == 200, resp.text
    return resp.json()["document_id"]


def _setup(client: TestClient, container: ServiceContainer, route: str) -> str:
    """Store the document to delete and one to keep. Returns the marker the deleted document holds."""
    _ingest(client, "Kept memo", "The kept memo covers the reading room hours.")
    if route == "demo":
        assert client.post("/onboarding/demo/seed").status_code == 200
        demo = [doc for doc in container.document_store.list() if doc.metadata.get("demo_corpus") == "true"]
        return demo[0].text.strip().splitlines()[0][:40]
    if route == "ragfuzz":
        resp = client.post("/rag/audit/poison", json={"content": f"{GONE_MARKER} The gone memo covers the keys."})
        assert resp.status_code == 200, resp.text
        return GONE_MARKER
    gone = _ingest(client, "Gone memo", f"{GONE_MARKER} The gone memo covers the archive keys.")
    if route == "retention":
        store = container.document_store
        store._conn.execute("UPDATE documents SET text_stored_at = ? WHERE id = ?", (time.time() - 40 * DAY, gone))
        store._conn.commit()
        raw = container.config_store.read().model_dump(mode="json")
        raw["data_policy"].update(retention_enforcement="enforce", document_retention_days=30)
        container.config_store.write(AppConfig.model_validate(raw))
    return GONE_MARKER


def _delete(client: TestClient, container: ServiceContainer, route: str) -> dict | None:
    if route == "one":
        doc = next(doc for doc in container.document_store.list() if doc.title == "Gone memo")
        assert client.delete(f"/documents/{doc.id}").status_code == 204
    elif route == "all":
        assert client.delete("/documents").status_code == 204
    elif route == "demo":
        assert client.delete("/onboarding/demo").status_code == 200
    elif route == "ragfuzz":
        doc = next(doc for doc in container.document_store.list() if GONE_MARKER in doc.text)
        resp = client.delete(f"/rag/audit/poison/{doc.id}")
        assert resp.status_code == 200, resp.text
    else:
        from app.core import retention

        result = retention.purge(container)
        assert result["documents_deleted"] == 1
        return result
    return None


def _save_answers(container: ServiceContainer, marker: str) -> Path:
    """A trace, the last trace bundle and training logs (on disk and in memory) that quote ``marker``."""
    now = datetime.now(UTC)
    container.telemetry.record(
        prompt="Which keys does the memo cover?",
        answer=f"{marker} says the archive keys.",
        steps=[PipelineStep(name="retrieval", started_at=now, completed_at=now, duration_ms=1.0,
                            details={"preview": marker})],
    )
    container.orchestrator._last_trace_bundle = TraceBundle(
        query="Which keys?", answer=marker, corpus_version="v", config_hash="h", retrieval_mode_flags=0,
        created_at=now.isoformat(),
    )
    logger = get_decision_logger()
    logger.log_retrieval_verdict(query=f"which keys {marker}", verdict="correct", confidence=0.9,
                                 chunks_count=1, iteration=1)
    logger.flush()
    logger.log_retrieval_verdict(query=f"which keys {marker}", verdict="correct", confidence=0.9,
                                 chunks_count=1, iteration=2)
    assert len(_own_log_files()) == 1 and logger.get_stats()["verdict_logs"] == 1
    return container.telemetry._path


def _own_log_files() -> list[Path]:
    log_dir = get_decision_logger().log_dir
    return [p for p in log_dir.glob("*.jsonl") if p.name.startswith("retrieval_verdicts_")]


def _entries(tmp_path: Path, action: AuditAction) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for path in sorted((tmp_path / "audit").glob("audit_*.jsonl")):
        lines.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [entry for entry in lines if entry["action"] == action.value]


@pytest.mark.parametrize("route", ROUTES)
def test_a_delete_clears_every_trace_the_bundle_and_the_training_logs(env, route) -> None:
    client, container = env
    marker = _setup(client, container, route)
    traces_file = _save_answers(container, marker)
    assert client.get("/monitoring/traces").json()

    _delete(client, container, route)

    assert client.get("/monitoring/traces").json() == []
    assert client.get("/query/traces").json() == []
    assert json.loads(traces_file.read_text()) == []
    assert container.orchestrator.get_trace_bundle() is None
    assert _own_log_files() == []
    assert all(count == 0 for count in get_decision_logger().get_stats().values())


@pytest.mark.parametrize("route", ["one", "all", "demo", "ragfuzz"])
def test_the_delete_audit_entry_carries_what_was_cleared(env, tmp_path, route) -> None:
    client, container = env
    marker = _setup(client, container, route)
    _save_answers(container, marker)

    _delete(client, container, route)

    entry = _entries(tmp_path, AuditAction.DELETE)[-1]["details"]
    assert entry["traces_cleared"] == 1
    assert entry["trace_bundle_cleared"] is True
    assert entry["training_log_files_cleared"] == 1


def test_the_retention_purge_reports_what_was_cleared_in_its_result_and_audit_entry(env, tmp_path) -> None:
    client, container = env
    marker = _setup(client, container, "retention")
    _save_answers(container, marker)

    result = _delete(client, container, "retention")

    assert result["traces_cleared"] == 1
    assert result["trace_bundle_cleared"] is True
    assert result["training_log_files_cleared"] == 1
    entries = [e["details"] for e in _entries(tmp_path, AuditAction.DELETE)
               if e["details"].get("kind") == "saved_answers"]
    assert len(entries) == 1
    assert entries[0]["traces_cleared"] == 1
    assert entries[0]["trace_bundle_cleared"] is True
    assert entries[0]["training_log_files_cleared"] == 1


@pytest.mark.parametrize("route", ROUTES)
def test_a_trace_file_that_cannot_be_written_does_not_stop_the_other_steps(env, monkeypatch, route) -> None:
    client, container = env
    marker = _setup(client, container, route)
    _save_answers(container, marker)
    cleared_turns: list[bool] = []
    monkeypatch.setattr(container.memory, "clear_all", lambda: cleared_turns.append(True))

    def fail() -> None:
        raise OSError("traces.json is read-only")

    monkeypatch.setattr(container.telemetry, "_persist", fail)
    if route == "ragfuzz":
        # This route reports a cleanup failure as a 500.
        doc = next(doc for doc in container.document_store.list() if GONE_MARKER in doc.text)
        assert client.delete(f"/rag/audit/poison/{doc.id}").status_code == 500
    else:
        with pytest.raises(OSError):
            _delete(client, container, route)

    # The file still holds the trace, so memory does too: nothing claims it is gone.
    assert len(container.telemetry.list()) == 1
    assert container.orchestrator.get_trace_bundle() is None
    assert _own_log_files() == []
    assert all(count == 0 for count in get_decision_logger().get_stats().values())
    assert cleared_turns
    if route == "retention":
        from app.core import retention

        assert "OSError" in retention.last_run(container)["error"]


def test_a_file_in_the_log_directory_that_is_not_the_loggers_is_left_alone(env) -> None:
    client, container = env
    marker = _setup(client, container, "one")
    _save_answers(container, marker)
    log_dir = get_decision_logger().log_dir
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    others = [log_dir / f"my_notes_{stamp}.jsonl", log_dir / "gate_decisions_notes.jsonl", log_dir / "readme.txt"]
    for path in others:
        path.write_text("{}\n")

    _delete(client, container, "one")

    assert _own_log_files() == []
    assert all(path.exists() for path in others)


class PausingProvider:
    """Answers with the marker. The first call that carries the marker waits while a delete runs."""

    def __init__(self, on_marker) -> None:
        self._on_marker = on_marker
        self.paused = False

    async def _reply(self, messages: list[dict]) -> str:
        if not self.paused and GONE_MARKER in json.dumps(messages):
            self.paused = True
            await asyncio.to_thread(self._on_marker)
        return f"{GONE_MARKER} opens the archive [1]."

    async def chat(self, messages, **kwargs):
        return await self._reply(messages)

    async def chat_stream(self, messages, **kwargs):
        yield await self._reply(messages)


def _ask(container: ServiceContainer, on_marker) -> dict:
    provider = PausingProvider(on_marker)
    container.orchestrator._provider = provider
    result = asyncio.run(container.orchestrator.answer("Which archive keys does the memo cover?"))
    assert provider.paused, "fixture: a model call carried the document text"
    return result


def test_query_finishing_after_delete_keeps_no_answer(env) -> None:
    client, container = env
    _setup(client, container, "one")
    gone = next(doc for doc in container.document_store.list() if doc.title == "Gone memo")

    result = _ask(container, lambda: client.delete(f"/documents/{gone.id}"))

    assert container.document_store.get(gone.id) is None
    # The client still gets its answer and a trace id that leads to a trace.
    assert result["trace_id"]
    traces = container.telemetry.list()
    assert [trace.id for trace in traces] == [result["trace_id"]]
    trace = traces[0]
    assert trace.answer == NOT_KEPT
    assert trace.steps, "the step names, timings and status stay"
    assert all(step.details == {} for step in trace.steps)
    assert GONE_MARKER not in container.telemetry._path.read_text()
    assert GONE_MARKER not in json.dumps(client.get("/monitoring/traces").json())
    assert container.orchestrator.get_trace_bundle() is None
    assert not result.get("trace_bundle_available")


def test_a_delete_landing_just_before_the_trace_is_written_never_writes_the_answer(env, monkeypatch) -> None:
    """The check and the write are one step under the store's lock: nothing is written and then taken back."""
    client, container = env
    _setup(client, container, "one")
    orchestrator = container.orchestrator
    telemetry = container.telemetry
    record, persist = telemetry.record, telemetry._persist
    written: list[str] = []

    def delete_then_record(*args, **kwargs):
        orchestrator.forget_derived_artifacts()
        telemetry.clear()
        return record(*args, **kwargs)

    def persist_and_keep():
        persist()
        written.append(telemetry._path.read_text())

    monkeypatch.setattr(telemetry, "record", delete_then_record)
    monkeypatch.setattr(telemetry, "_persist", persist_and_keep)
    _ask(container, lambda: None)

    trace = telemetry.list()[0]
    assert trace.answer == NOT_KEPT
    assert all(step.details == {} for step in trace.steps)
    assert written and not any(GONE_MARKER in text for text in written)
    assert orchestrator.get_trace_bundle() is None


def test_training_log_entries_written_after_a_delete_are_not_kept(env) -> None:
    client, container = env
    _setup(client, container, "one")
    gone = next(doc for doc in container.document_store.list() if doc.title == "Gone memo")

    _ask(container, lambda: client.delete(f"/documents/{gone.id}"))

    logger = get_decision_logger()
    logger.flush()
    for path in logger.log_dir.glob("*.jsonl"):
        assert GONE_MARKER not in path.read_text()
    assert _own_log_files() == []


def test_a_query_with_no_delete_keeps_its_answer(env) -> None:
    client, container = env
    _setup(client, container, "one")

    result = _ask(container, lambda: None)

    trace = container.telemetry.list()[0]
    assert trace.answer == result["answer"]
    assert container.orchestrator.get_trace_bundle() is not None


def _save_run(run_id: str) -> EvalRunResult:
    run = EvalRunResult(
        run_id=run_id, golden_set_name="set", timestamp=datetime.now(UTC),
        retrieval_metrics=RetrievalMetrics(), answer_metrics=AnswerMetrics(),
    )
    evaluation.get_eval_run_store().save_run(run)
    return run


def _report_dir() -> Path:
    return evaluation.get_eval_run_store()._report_dir


def test_deleting_an_evaluation_run_removes_its_entry_and_report(env, tmp_path) -> None:
    client, _ = env
    _save_run("run-1")
    _save_run("run-2")

    resp = client.delete("/evaluation/runs/run-1")

    assert resp.status_code == 204
    store = evaluation.get_eval_run_store()
    assert "run-1" not in json.loads(store._path.read_text())
    assert "run-2" in json.loads(store._path.read_text())
    assert not (_report_dir() / "run-1.json").exists()
    assert (_report_dir() / "run-2.json").exists()
    assert [run["run_id"] for run in client.get("/evaluation/runs").json()] == ["run-2"]
    entry = _entries(tmp_path, AuditAction.DELETE)[-1]["details"]
    assert entry["kind"] == "evaluation_run" and entry["run_id"] == "run-1"


def test_deleting_an_unknown_evaluation_run_is_404(env) -> None:
    client, _ = env
    _save_run("run-1")

    assert client.delete("/evaluation/runs/no-such-run").status_code == 404
    assert client.delete("/evaluation/runs/..%2Feval_runs").status_code == 404
    assert (_report_dir() / "run-1.json").exists()


def test_deleting_an_evaluation_run_requires_admin_when_auth_is_on(env, monkeypatch) -> None:
    client, _ = env
    _save_run("run-1")
    auth = APIKeyAuth(enabled=True)
    keys = {scope: auth.generate_key(scope, scopes=[scope])[0] for scope in ("read", "write", "eval", "admin")}
    monkeypatch.setattr(auth_module, "_auth_instance", auth)

    for scope in ("read", "write", "eval"):
        resp = client.delete("/evaluation/runs/run-1", headers={"X-API-Key": keys[scope]})
        assert resp.status_code == 403, (scope, resp.text)
    assert (_report_dir() / "run-1.json").exists()
    assert client.delete("/evaluation/runs/run-1", headers={"X-API-Key": keys["admin"]}).status_code == 204
    assert not (_report_dir() / "run-1.json").exists()


def test_a_report_path_outside_the_report_directory_is_never_deleted(env, tmp_path) -> None:
    client, _ = env
    _save_run("run-1")
    store = evaluation.get_eval_run_store()
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    store._runs["run-1"]["report_path"] = str(outside)
    store._save()

    assert client.delete("/evaluation/runs/run-1").status_code == 204

    assert outside.exists()
    assert "run-1" not in json.loads(store._path.read_text())
    # The data directory moved: the run's file in the report directory of today goes.
    assert not (_report_dir() / "run-1.json").exists()


def test_deleting_a_document_leaves_evaluation_runs_and_reports_as_they_were(env) -> None:
    client, container = env
    marker = _setup(client, container, "one")
    _save_run("run-1")
    store = evaluation.get_eval_run_store()
    runs_before = store._path.read_bytes()
    report_before = (_report_dir() / "run-1.json").read_bytes()
    _save_answers(container, marker)

    _delete(client, container, "one")

    assert store._path.read_bytes() == runs_before
    assert (_report_dir() / "run-1.json").read_bytes() == report_before


def test_a_deferred_checkpoint_does_not_interrupt_delete_cleanup(env, monkeypatch):
    import sqlite3

    client, container = env
    marker = _setup(client, container, "one")
    traces = _save_answers(container, marker)
    store = container.document_store
    revision = store.get_revision()

    def busy():
        raise sqlite3.OperationalError("database table is locked")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_checkpoint", busy)
        _delete(client, container, "one")
    assert store.get_revision() != revision
    assert store.get_by_title("Gone memo") is None
    assert all(marker not in chunk.text for _, chunk in container.retrieval_engine.get_chunk_records())
    assert json.loads(traces.read_text()) == []
    assert container.orchestrator.get_trace_bundle() is None
    assert _own_log_files() == []
