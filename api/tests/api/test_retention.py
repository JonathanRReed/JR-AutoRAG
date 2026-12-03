"""Retention: what the data policy says is deleted, is deleted, and only when an operator chose it (#173).

Tests run the real ``ServiceContainer`` under ``tmp_path``. Ages are set by
backdating the server-owned ``text_stored_at`` column and trace timestamps.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import audit as audit_module
from app.core import auth as auth_module
from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.audit import AuditAction, AuditEntry, AuditLog
from app.core.auth import APIKeyAuth
from app.core.document_acl import ACLStore
from app.core.documents import Document, DocumentStore
from app.core.paths import set_active_data_dir
from app.core.security_middleware import _resolve_required_scope
from app.core.trace_export import TraceBundle
from app.main import app
from app.routers import audit_trail
from app.schemas.config import AppConfig
from app.services import ServiceContainer, get_container

DAY = 86400.0


class FakeVault:
    def set(self, key: str, value: str) -> None:
        pass

    def get(self, key: str) -> str | None:
        return None


class FailingAuditLog:
    def __init__(self) -> None:
        self.entries: list[AuditEntry] = []

    def log(self, entry: AuditEntry) -> None:
        raise OSError("audit write failed")


from app.core import retention as _retention_module  # noqa: E402


def _retention():
    # Imported here so each test fails on its own while the module is missing.
    from app.core import retention

    return retention


def _patch_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AuditLog:
    monkeypatch.chdir(tmp_path)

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
    return log


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, ServiceContainer]]:
    _patch_world(tmp_path, monkeypatch)
    container = ServiceContainer(base_path=tmp_path / "data")
    app.dependency_overrides[get_container] = lambda: container
    # A test that ran the service lifespan left the module stopped, as shutdown does.
    _retention_module.resume()
    try:
        yield TestClient(app), container
    finally:
        app.dependency_overrides.pop(get_container, None)
        set_active_data_dir(None)


def _ingest(client: TestClient, title: str, text: str | None = None, metadata: dict | None = None) -> str:
    body: dict[str, Any] = {"title": title, "text": text or f"{title} holds shelving rules.", "sync": True}
    if metadata:
        body["metadata"] = metadata
    resp = client.post("/documents/text", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["document_id"]


def _backdate(store: DocumentStore, doc_id: str, days: float) -> None:
    store._conn.execute(
        "UPDATE documents SET text_stored_at = ? WHERE id = ?", (time.time() - days * DAY, doc_id)
    )
    store._conn.commit()


def _stored_at(store: DocumentStore, doc_id: str) -> float:
    return float(store._conn.execute(
        "SELECT text_stored_at FROM documents WHERE id = ?", (doc_id,)
    ).fetchone()[0])


def _policy(container: ServiceContainer, **changes: Any) -> None:
    raw = container.config_store.read().model_dump(mode="json")
    raw["data_policy"].update(changes)
    container.config_store.write(AppConfig.model_validate(raw))


def _entries(tmp_path: Path, action: AuditAction) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for path in sorted((tmp_path / "audit").glob("audit_*.jsonl")):
        lines.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [entry for entry in lines if entry["action"] == action.value]


def _retention_entries(tmp_path: Path) -> list[dict[str, Any]]:
    return [e for e in _entries(tmp_path, AuditAction.DELETE) if e["details"].get("source") == "retention"]


def _age_traces(container: ServiceContainer, days: float, count: int) -> None:
    for index in range(count):
        trace = container.telemetry.record(prompt=f"old question {index}", answer="old answer")
        trace.completed_at = datetime.now(UTC) - timedelta(days=days + index)
        trace.started_at = trace.completed_at
    container.telemetry._persist()


# --- documents -------------------------------------------------------------------


def test_enforce_removes_a_document_past_the_period(env, tmp_path: Path) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    fresh = _ingest(client, "Fresh memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce", document_retention_days=30)

    _retention().run_if_enforced(container)

    assert container.document_store.get(old) is None
    assert container.document_store.get(fresh) is not None
    assert old not in {doc_id for doc_id, _ in container.retrieval_engine.get_chunk_records()}
    assert document_acl.get_acl_store().get(old) is None
    entry = [e for e in _retention_entries(tmp_path) if e["details"].get("document_id") == old]
    assert len(entry) == 1
    details = entry[0]["details"]
    assert details["title"] == "Old memo"
    assert details["document_retention_days"] == 30
    assert 39.9 < details["age_days"] < 40.1


def test_report_mode_keeps_a_document_past_the_period(env, tmp_path: Path) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 400)

    assert _retention().run_if_enforced(container) is None

    assert container.document_store.get(old) is not None
    assert _retention_entries(tmp_path) == []
    assert [d.id for d in _retention().plan(container).documents] == [old]


def test_a_config_and_database_from_0_2_0_delete_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_world(tmp_path, monkeypatch)
    data = tmp_path / "data"
    data.mkdir()
    # documents.db as 0.2.0 wrote it: no text_stored_at column.
    conn = sqlite3.connect(data / "documents.db")
    conn.execute(
        "CREATE TABLE documents (id TEXT PRIMARY KEY, title TEXT NOT NULL, title_normalized TEXT NOT NULL UNIQUE,"
        " text TEXT NOT NULL, metadata_json TEXT NOT NULL, updated_at REAL NOT NULL)"
    )
    stored = time.time() - 400 * DAY
    conn.execute(
        "INSERT INTO documents VALUES ('old-doc', 'Old memo', 'old memo', 'Old memo text.', '{}', ?)", (stored,)
    )
    conn.commit()
    conn.close()
    # config.json as 0.2.0 wrote it: no retention_enforcement field.
    config = AppConfig().model_dump(mode="json")
    config["data_policy"].pop("retention_enforcement", None)
    (data / "config.json").write_text(json.dumps(config), encoding="utf-8")

    container = ServiceContainer(base_path=data)
    try:
        assert container.config_store.read().data_policy.retention_enforcement == "report"
        assert _stored_at(container.document_store, "old-doc") == pytest.approx(stored)

        _retention().run_if_enforced(container)

        assert container.document_store.get("old-doc") is not None
    finally:
        set_active_data_dir(None)


def test_zero_days_deletes_nothing(env, tmp_path: Path) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 4000)
    _age_traces(container, days=4000, count=1)
    _policy(container, retention_enforcement="enforce", document_retention_days=0, trace_retention_days=0)

    planned = _retention().plan(container)
    _retention().purge(container)

    assert planned.documents == [] and planned.trace_count == 0
    assert container.document_store.get(old) is not None
    assert len(container.telemetry.list()) == 1
    assert _retention_entries(tmp_path) == []


def test_a_metadata_only_write_does_not_reset_the_age(env) -> None:
    client, container = env
    store = container.document_store
    old = _ingest(client, "Old memo")
    _backdate(store, old, 40)
    before = _stored_at(store, old)

    store.update_metadata_fields(old, {"processing_status": "ready"})
    # The demo seed refresh writes the same text back with new metadata.
    doc = store.get(old)
    doc.metadata["demo_corpus"] = "true"
    store.upsert(doc)

    assert _stored_at(store, old) == before
    assert [d.id for d in _retention().plan(container).documents] == [old]


def test_new_text_under_the_same_id_resets_the_age(env) -> None:
    client, container = env
    store = container.document_store
    old = _ingest(client, "Old memo")
    _backdate(store, old, 40)

    store.upsert(Document(id=old, title="Old memo", text="Replacement text.", metadata={}))

    assert _stored_at(store, old) > time.time() - 60
    assert _retention().plan(container).documents == []


def test_a_client_supplied_created_at_does_not_change_the_age(env) -> None:
    client, container = env
    backdated_by_client = _ingest(client, "Claims to be old", metadata={"created_at": "2001-01-01T00:00:00Z"})
    old = _ingest(client, "Claims to be new", metadata={"created_at": "2999-01-01T00:00:00Z"})
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")

    assert [d.id for d in _retention().plan(container).documents] == [old]
    _retention().run_if_enforced(container)

    assert container.document_store.get(backdated_by_client) is not None
    assert container.document_store.get(old) is None


def test_a_document_replaced_between_plan_and_purge_survives(env, tmp_path: Path, monkeypatch) -> None:
    client, container = env
    store = container.document_store
    old = _ingest(client, "Old memo")
    _backdate(store, old, 40)
    _policy(container, retention_enforcement="enforce")
    real_plan = _retention().plan

    def plan_then_rewrite(*args: Any, **kwargs: Any):
        planned = real_plan(*args, **kwargs)
        assert [d.id for d in planned.documents] == [old]
        store.upsert(Document(id=old, title="Old memo", text="Rewritten today.", metadata={}))
        return planned

    monkeypatch.setattr(_retention(), "plan", plan_then_rewrite)
    _retention().purge(container)

    assert store.get(old) is not None
    assert store.get(old).text == "Rewritten today."
    assert _retention_entries(tmp_path) == []


def test_a_purge_with_nothing_overdue_leaves_memory_and_index_alone(env, monkeypatch) -> None:
    client, container = env
    _ingest(client, "Fresh memo")
    _policy(container, retention_enforcement="enforce")
    calls = {"build": 0, "memory": 0}
    monkeypatch.setattr(container.retrieval_engine, "build", lambda *a, **k: calls.__setitem__("build", calls["build"] + 1))
    monkeypatch.setattr(container.memory, "clear_all", lambda *a, **k: calls.__setitem__("memory", calls["memory"] + 1))

    _retention().purge(container)

    assert calls == {"build": 0, "memory": 0}


def test_a_batch_rebuilds_the_index_and_clears_memory_once(env, monkeypatch) -> None:
    client, container = env
    ids = [_ingest(client, f"Old memo {n}") for n in range(3)]
    for doc_id in ids:
        _backdate(container.document_store, doc_id, 40)
    _policy(container, retention_enforcement="enforce")
    calls = {"memory": 0}
    real_build = container.retrieval_engine.build
    builds: list[int] = []

    def counting_build(*args, **kwargs):
        builds.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(container.retrieval_engine, "build", counting_build)
    monkeypatch.setattr(container.memory, "clear_all", lambda *a, **k: calls.__setitem__("memory", calls["memory"] + 1))

    result = _retention().purge(container)

    assert result["documents_deleted"] == 3
    assert len(builds) == 1 and calls["memory"] == 1


def test_a_failed_audit_write_stops_the_purge_and_is_reported(env, monkeypatch) -> None:
    client, container = env
    ids = [_ingest(client, f"Old memo {n}") for n in range(2)]
    for doc_id in ids:
        _backdate(container.document_store, doc_id, 40)
    _policy(container, retention_enforcement="enforce")
    failing = FailingAuditLog()
    monkeypatch.setattr(audit_module, "get_audit_log", lambda: failing)

    with pytest.raises(OSError):
        _retention().purge(container)

    # The entry is written before the delete commits: no entry, no deletion.
    remaining = [doc_id for doc_id in ids if container.document_store.get(doc_id) is not None]
    assert remaining == ids
    assert "audit write failed" in (_retention().last_run(container) or {}).get("error", "")


def test_a_failed_audit_write_keeps_the_traces(env, monkeypatch) -> None:
    _, container = env
    _age_traces(container, days=20, count=2)
    _policy(container, retention_enforcement="enforce", trace_retention_days=14)
    monkeypatch.setattr(audit_module, "get_audit_log", lambda: FailingAuditLog())

    with pytest.raises(OSError):
        _retention().purge(container)

    assert len(container.telemetry.list()) == 2


def test_a_scheduled_run_rereads_the_mode_after_waiting_for_another_purge(env) -> None:
    """Switching to report while a run waits its turn must stop that run deleting."""
    import threading

    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    retention = _retention()

    retention._purge_lock.acquire()
    try:
        waiting = threading.Thread(target=retention.run_if_enforced, args=(container,))
        waiting.start()
        time.sleep(0.3)
        _policy(container, retention_enforcement="report")
    finally:
        retention._purge_lock.release()
    waiting.join(timeout=30)

    assert not waiting.is_alive()
    assert container.document_store.get(old) is not None


def test_shutdown_waits_for_a_purge_that_is_running(env) -> None:
    import threading

    retention = _retention()
    released: list[float] = []

    def hold() -> None:
        with retention._purge_lock:
            time.sleep(0.3)
            released.append(time.monotonic())

    holder = threading.Thread(target=hold)
    holder.start()
    time.sleep(0.05)
    try:
        retention.stop_and_wait()
        returned = time.monotonic()
    finally:
        retention.resume()
    holder.join()

    assert released and returned >= released[0]


def test_a_queued_background_build_does_not_reindex_a_purged_document(env, monkeypatch) -> None:
    from app.core import ingest

    client, container = env
    queued = []
    monkeypatch.setattr(ingest._INDEX_EXECUTOR, "submit", lambda fn: queued.append(fn))
    resp = client.post("/documents/text", json={"title": "Old memo", "text": "Old memo text.", "sync": False})
    doc_id = resp.json()["document_id"]
    _backdate(container.document_store, doc_id, 40)
    _policy(container, retention_enforcement="enforce")
    _retention().run_if_enforced(container)
    assert container.document_store.get(doc_id) is None
    indexed: list[list[str]] = []
    monkeypatch.setattr(container.retrieval_engine, "index_documents", lambda docs: indexed.append([d.id for d in docs]))

    queued[0]()

    # The engine would also reset an index whose sources no longer match the
    # store (#144). The build must not get that far.
    assert indexed == []
    assert doc_id not in {chunk_doc for chunk_doc, _ in container.retrieval_engine.get_chunk_records()}


# --- traces ----------------------------------------------------------------------


def test_traces_past_the_period_are_removed_and_the_file_stays_valid(env, tmp_path: Path) -> None:
    _, container = env
    _age_traces(container, days=20, count=2)
    container.telemetry.record(prompt="new question", answer="new answer")
    _policy(container, retention_enforcement="enforce", trace_retention_days=14)

    _retention().run_if_enforced(container)

    remaining = container.telemetry.list()
    assert [t.prompt for t in remaining] == ["new question"]
    on_disk = json.loads((container.data_dir / "traces.json").read_text(encoding="utf-8"))
    assert [t["prompt"] for t in on_disk] == ["new question"]
    entries = [e for e in _retention_entries(tmp_path) if e["details"].get("kind") == "traces"]
    assert len(entries) == 1
    assert entries[0]["details"]["count"] == 2
    assert entries[0]["details"]["trace_retention_days"] == 14
    assert entries[0]["details"]["oldest"].startswith(str((datetime.now(UTC) - timedelta(days=21)).date()))


def test_the_last_trace_bundle_older_than_the_period_is_dropped(env, tmp_path: Path) -> None:
    _, container = env
    old = (datetime.now(UTC) - timedelta(days=20)).isoformat()
    container.orchestrator._last_trace_bundle = TraceBundle(
        query="q", answer="a", corpus_version="v", config_hash="h", retrieval_mode_flags=0, created_at=old,
    )
    _policy(container, retention_enforcement="enforce", trace_retention_days=14)

    _retention().run_if_enforced(container)

    assert container.orchestrator.get_trace_bundle() is None
    # Dropping only the bundle is still a deletion, and is audited as one.
    entries = [e["details"] for e in _retention_entries(tmp_path)]
    assert len(entries) == 1
    assert entries[0]["kind"] == "traces"
    assert entries[0]["trace_bundle"] is True


def test_a_failed_trace_file_write_keeps_the_traces_in_memory(env, monkeypatch) -> None:
    from app.core import telemetry

    _, container = env
    _age_traces(container, days=20, count=2)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(telemetry.os, "replace", fail)
    with pytest.raises(OSError):
        container.telemetry.remove_completed_before(datetime.now(UTC) - timedelta(days=14))

    # Memory still matches the file, so the next run tries again.
    assert len(container.telemetry.list()) == 2


def test_query_cache_rows_and_training_logs_past_the_trace_period_are_removed(env) -> None:
    from app.core.decision_logger import get_decision_logger

    _, container = env
    cache = persistence.get_disk_query_cache()
    cache.set("old question", {"answer": "old"}, corpus_version="v")
    cache.set("new question", {"answer": "new"}, corpus_version="v")
    conn = cache._get_conn()
    old_key = cache._make_key("old question", "v", 1, "balanced", None, None)
    conn.execute("UPDATE query_cache SET created_at = ? WHERE key = ?", (time.time() - 20 * DAY, old_key))
    conn.commit()
    log_dir = get_decision_logger().log_dir
    old_name = (datetime.now(UTC) - timedelta(days=20)).strftime("gate_decisions_%Y%m%d_%H%M%S.jsonl")
    new_name = datetime.now(UTC).strftime("gate_decisions_%Y%m%d_%H%M%S.jsonl")
    (log_dir / old_name).write_text("{}\n")
    (log_dir / new_name).write_text("{}\n")
    _policy(container, retention_enforcement="enforce", trace_retention_days=14)

    _retention().run_if_enforced(container)

    assert cache.get("old question", corpus_version="v") is None
    assert cache.get("new question", corpus_version="v") is not None
    assert not (log_dir / old_name).exists()
    assert (log_dir / new_name).exists()


# --- scheduling and status ---------------------------------------------------------


def test_the_scheduled_run_records_its_time_and_counts(env) -> None:
    client, container = env
    _backdate(container.document_store, _ingest(client, "Old memo"), 40)
    _policy(container, retention_enforcement="enforce")

    _retention().run_if_enforced(container)

    last = _retention().last_run(container)
    assert last is not None and last["error"] is None
    assert last["documents_deleted"] == 1
    assert last["traces_deleted"] == 0
    assert last["completed_at"]


def test_the_periodic_task_runs_at_start(env, monkeypatch) -> None:
    _, container = env
    runs = []
    monkeypatch.setattr(_retention(), "run_if_enforced", lambda c: runs.append(c))

    async def run_once():
        task = asyncio.create_task(_retention().run_periodically(container, interval_seconds=3600))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if runs:
                break
        task.cancel()

    asyncio.run(run_once())

    assert runs == [container]


def test_the_service_lifespan_starts_retention(env, monkeypatch) -> None:
    import app.main as main_module

    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    monkeypatch.setattr(main_module, "get_container", lambda: container)

    with TestClient(app):
        for _ in range(200):
            if container.document_store.get(old) is None:
                break
            time.sleep(0.02)

    assert container.document_store.get(old) is None


# --- routes ------------------------------------------------------------------------


def test_the_purge_route_requires_admin_when_auth_is_on(env, monkeypatch) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    assert _resolve_required_scope("/retention/purge", "POST") == "admin"
    auth = APIKeyAuth(enabled=True)
    read_key, _ = auth.generate_key("reader", scopes=["read"])
    write_key, _ = auth.generate_key("writer", scopes=["write"])
    admin_key, _ = auth.generate_key("admin", scopes=["admin"])
    monkeypatch.setattr(auth_module, "_auth_instance", auth)

    assert client.post("/retention/purge", headers={"X-API-Key": read_key}).status_code == 403
    assert client.post("/retention/purge", headers={"X-API-Key": write_key}).status_code == 403
    resp = client.post("/retention/purge", headers={"X-API-Key": admin_key})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["dry_run"] is True
    assert [d["id"] for d in body["plan"]["documents"]] == [old]
    assert container.document_store.get(old) is not None


def test_the_purge_route_deletes_in_report_mode_when_asked(env, tmp_path: Path) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)

    resp = client.post("/retention/purge", params={"dry_run": "false"})

    assert resp.status_code == 200, resp.text
    assert resp.json()["result"]["documents_deleted"] == 1
    assert container.document_store.get(old) is None
    # One for the document, one for the saved answers its delete cleared (#210).
    assert [e["details"].get("kind") for e in _retention_entries(tmp_path)] == [None, "saved_answers"]


def test_config_policy_reports_the_mode_and_what_is_overdue(env) -> None:
    client, container = env
    _backdate(container.document_store, _ingest(client, "Old memo"), 40)
    _ingest(client, "Fresh memo")
    _age_traces(container, days=20, count=2)

    body = client.get("/config/policy").json()

    retention = body["retention"]
    assert retention["enforcement"] == "report"
    assert retention["document_retention_days"] == 30
    assert retention["trace_retention_days"] == 14
    assert retention["overdue"]["documents"] == 1
    assert retention["overdue"]["traces"] == 2
    assert retention["last_run"] is None
    assert retention["last_error"] is None
    assert set(body["recorded_only"]["fields"]) == {
        "operator_review_required", "client_handoff_required", "report_export_mode",
    }


def _retention_check(client: TestClient) -> dict[str, Any]:
    checks = client.get("/security/posture").json()["checks"]
    return next(check for check in checks if check["id"] == "retention")


def test_the_posture_fails_for_client_safe_in_report_mode(env) -> None:
    client, container = env
    raw = container.config_store.read().model_dump(mode="json")
    raw["deployment_profile"] = "client_safe"
    container.config_store.write(AppConfig.model_validate(raw))

    assert _retention_check(client)["status"] == "fail"

    _policy(container, retention_enforcement="enforce", trace_retention_days=0)
    assert _retention_check(client)["status"] == "fail"

    _policy(container, retention_enforcement="enforce", trace_retention_days=14)
    assert _retention_check(client)["status"] == "pass"


def test_the_posture_warns_under_local_only(env) -> None:
    client, container = env
    assert _retention_check(client)["status"] == "warn"

    _policy(container, retention_enforcement="enforce")
    assert _retention_check(client)["status"] == "pass"

    _backdate(container.document_store, _ingest(client, "Old memo"), 40)
    assert _retention_check(client)["status"] == "warn"


def test_the_posture_does_not_call_a_zero_period_enforced(env) -> None:
    client, container = env
    _policy(container, retention_enforcement="enforce", document_retention_days=0)

    check = _retention_check(client)

    assert check["status"] == "warn"
    assert "document_retention_days" in check["detail"]


def test_trace_bundle_routes_are_audited_as_exports(env, tmp_path: Path) -> None:
    client, container = env
    container.orchestrator._last_trace_bundle = TraceBundle(
        query="q", answer="a", corpus_version="v", config_hash="h", retrieval_mode_flags=0,
    )

    assert client.get("/api/traces/last").status_code == 200
    assert client.get("/api/traces/download").status_code == 200
    assert client.get("/query/traces").status_code == 200

    kinds = [e["details"].get("kind") for e in _entries(tmp_path, AuditAction.EXPORT)]
    assert kinds == ["trace_bundle", "trace_bundle", "traces"]


# --- review round 2 --------------------------------------------------------------


def test_a_run_rereads_the_mode_after_waiting_for_an_index_build(env) -> None:
    """The policy is read after both locks are held, not while waiting for the index lock."""
    import threading

    from app.core import ingest

    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")

    ingest._INDEX_LOCK.acquire()
    try:
        waiting = threading.Thread(target=_retention().run_if_enforced, args=(container,))
        waiting.start()
        time.sleep(0.3)
        _policy(container, retention_enforcement="report")
    finally:
        ingest._INDEX_LOCK.release()
    waiting.join(timeout=30)

    assert not waiting.is_alive()
    assert container.document_store.get(old) is not None


def test_a_purge_that_starts_after_shutdown_began_deletes_nothing(env) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    retention = _retention()

    retention.stop_and_wait()
    try:
        assert retention.run_if_enforced(container) is None
        assert container.document_store.get(old) is not None
    finally:
        retention.resume()


def test_a_failed_trace_removal_is_audited_as_a_failure(env, tmp_path: Path, monkeypatch) -> None:
    from app.core import telemetry

    _, container = env
    _age_traces(container, days=20, count=2)
    _policy(container, retention_enforcement="enforce", trace_retention_days=14)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(telemetry.os, "replace", fail)
    with pytest.raises(OSError):
        _retention().purge(container)

    entries = _retention_entries(tmp_path)
    # The first entry says what was about to be removed; the second says it was not.
    assert [entry["details"]["stage"] for entry in entries] == ["before_delete", "failed"]
    assert entries[1]["success"] is False
    assert len(container.telemetry.list()) == 2
    assert (_retention().last_run(container) or {})["traces_deleted"] == 0


def test_a_failed_acl_cleanup_still_removes_the_artifact(env, monkeypatch) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    removed: list[str] = []
    monkeypatch.setattr(container.ingest, "remove_document_artifacts", lambda doc_id=None: removed.append(doc_id))

    def fail(doc_id: str) -> bool:
        raise OSError("acl file is read-only")

    monkeypatch.setattr(document_acl.get_acl_store(), "delete", fail)
    with pytest.raises(OSError):
        _retention().purge(container)

    assert removed == [old]


def test_the_posture_names_a_zero_period_when_the_other_store_is_overdue(env) -> None:
    client, container = env
    _policy(container, retention_enforcement="enforce", document_retention_days=0, trace_retention_days=14)
    _age_traces(container, days=20, count=1)

    check = _retention_check(client)

    assert check["status"] == "warn"
    assert "document_retention_days" in check["detail"]
    assert "retention_enforcement=enforce" not in (check.get("remediation") or "")


def test_a_failed_acl_write_does_not_leave_memory_ahead_of_the_file(tmp_path: Path, monkeypatch) -> None:
    from app.core.document_acl import DocumentACL

    store = ACLStore(tmp_path / "document_acls.json")
    store.set(DocumentACL.create_private("doc-1", owner="ann"))

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(document_acl.json, "dump", fail)
    with pytest.raises(OSError):
        store.set(DocumentACL.create_private("doc-2", owner="bo"))
    with pytest.raises(OSError):
        store.delete("doc-1")

    assert store.get("doc-2") is None
    assert store.get("doc-1") is not None


def test_the_purge_route_says_so_when_the_service_is_shutting_down(env) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _retention().stop_and_wait()
    try:
        resp = client.post("/retention/purge", params={"dry_run": "false"})
    finally:
        _retention().resume()

    assert resp.status_code == 503
    assert container.document_store.get(old) is not None


# --- review round 3 --------------------------------------------------------------


def test_a_dry_run_names_everything_a_purge_would_remove(env) -> None:
    client, container = env
    old = (datetime.now(UTC) - timedelta(days=20)).isoformat()
    container.orchestrator._last_trace_bundle = TraceBundle(
        query="q", answer="a", corpus_version="v", config_hash="h", retrieval_mode_flags=0, created_at=old,
    )
    _policy(container, trace_retention_days=14)

    plan = client.post("/retention/purge").json()["plan"]

    assert plan["trace_count"] == 0
    assert plan["trace_bundle"] is True
    assert plan["query_cache_rows"] == 0
    assert plan["training_log_files"] == 0


def test_a_purged_documents_acl_outlives_the_index_rebuild(env, monkeypatch) -> None:
    """Until the rebuild, the index still holds the text. Its ACL must still say private."""
    from app.core.document_acl import DocumentACL

    client, container = env
    old = _ingest(client, "Old memo")
    document_acl.get_acl_store().set(DocumentACL.create_private(old, owner="ann"))
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    acl_at_rebuild: list[bool] = []
    real_build = container.retrieval_engine.build

    def build(*args: Any, **kwargs: Any) -> None:
        acl_at_rebuild.append(document_acl.get_acl_store().get(old) is not None)
        real_build(*args, **kwargs)

    monkeypatch.setattr(container.retrieval_engine, "build", build)
    _retention().run_if_enforced(container)

    assert acl_at_rebuild == [True]
    assert document_acl.get_acl_store().get(old) is None


def test_a_failed_rebuild_still_clears_cached_answers(env, monkeypatch) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    cleared: list[str] = []
    monkeypatch.setattr(container.memory, "clear_all", lambda: cleared.append("memory"))

    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("index build failed")

    monkeypatch.setattr(container.retrieval_engine, "build", fail)
    with pytest.raises(RuntimeError):
        _retention().purge(container)

    assert cleared == ["memory"]


def test_a_list_does_not_return_a_private_document_deleted_while_it_ran(env, monkeypatch) -> None:
    """Row and ACL go together. A reader that already holds the row must not read "no ACL" as public."""
    from app.core.document_acl import DocumentACL

    client, container = env
    private = _ingest(client, "Private memo")
    document_acl.get_acl_store().set(DocumentACL.create_private(private, owner="ann"))
    auth = APIKeyAuth(enabled=True)
    read_key, _ = auth.generate_key("reader", scopes=["read"])
    monkeypatch.setattr(auth_module, "_auth_instance", auth)
    store = container.document_store
    real_list = store.list
    calls: list[int] = []

    def list_then_delete() -> list[Document]:
        docs = real_list()
        if not calls:
            # The delete lands after the request read the rows and before it checks access.
            store.delete(private)
            document_acl.get_acl_store().delete(private)
        calls.append(1)
        return docs

    monkeypatch.setattr(store, "list", list_then_delete)
    resp = client.get("/documents", headers={"X-API-Key": read_key})

    assert resp.status_code == 200
    assert private not in {doc["id"] for doc in resp.json()}


# --- review round 4 --------------------------------------------------------------


def test_reading_the_policy_does_not_open_the_query_cache_or_the_training_logs(env, monkeypatch) -> None:
    """Status is read on every posture and install report. It must work when those stores do not."""
    client, _ = env

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("query cache is unreadable")

    monkeypatch.setattr(_retention(), "get_disk_query_cache", broken)
    monkeypatch.setattr(_retention(), "get_decision_logger", broken)

    resp = client.get("/config/policy")

    assert resp.status_code == 200
    assert resp.json()["retention"]["enforcement"] == "report"


def test_a_scheduled_run_in_report_mode_reads_nothing_but_the_mode(env, monkeypatch) -> None:
    _, container = env

    def planned(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("report mode must not plan a purge")

    monkeypatch.setattr(_retention(), "plan", planned)

    assert _retention().run_if_enforced(container) is None


def test_a_dry_run_says_a_document_purge_clears_the_query_cache(env) -> None:
    client, container = env
    _backdate(container.document_store, _ingest(client, "Old memo"), 40)

    assert client.post("/retention/purge").json()["plan"]["clears_query_cache"] is True


def test_the_install_report_does_not_copy_the_text_of_a_retention_error(env, monkeypatch) -> None:
    """The report is handed to a client. An error string can hold a local path."""
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("cannot remove /Users/someone/data/extractions/x.json")

    monkeypatch.setattr(container.retrieval_engine, "build", fail)
    with pytest.raises(OSError):
        _retention().purge(container)

    report = client.get("/install/report").text
    assert "/Users/someone" not in report
    assert client.get("/install/report").json()["policy"]["retention"]["last_run_failed"] is True


# --- review round 5 --------------------------------------------------------------


def test_a_run_uses_one_reading_of_the_policy(env) -> None:
    """The mode it checks and the periods it deletes by come from the same read."""
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    real_read = container.config_store.read
    reads: list[int] = []

    def read_then_switch():
        config = real_read()
        if not reads:
            # Switched back to report right after the run read "enforce".
            raw = config.model_dump(mode="json")
            raw["data_policy"]["retention_enforcement"] = "report"
            container.config_store.write(AppConfig.model_validate(raw))
        reads.append(1)
        return config

    container.config_store.read = read_then_switch
    try:
        result = _retention().run_if_enforced(container)
    finally:
        container.config_store.read = real_read

    # It ran on the policy it read. It did not read a second, different one.
    assert result is not None and result["plan"]["enforcement"] == "enforce"
    assert len(reads) == 1


def test_only_the_decision_loggers_own_files_are_removed(env) -> None:
    from app.core.decision_logger import get_decision_logger

    _, container = env
    log_dir = get_decision_logger().log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = (datetime.now(UTC) - timedelta(days=20)).strftime("%Y%m%d_%H%M%S")
    own = log_dir / f"gate_decisions_{stamp}.jsonl"
    other = log_dir / f"my_notes_{stamp}.jsonl"
    own.write_text("{}\n")
    other.write_text("{}\n")
    _policy(container, retention_enforcement="enforce", trace_retention_days=14)

    _retention().run_if_enforced(container)

    assert not own.exists()
    assert other.exists()


def test_a_period_longer_than_time_itself_does_not_break_the_policy_endpoint(env) -> None:
    client, container = env
    _policy(container, document_retention_days=2147483647, trace_retention_days=2147483647)

    resp = client.get("/config/policy")

    assert resp.status_code == 200
    assert resp.json()["retention"]["overdue"] == {
        "documents": 0, "traces": 0, "oldest_document_age_days": None, "oldest_trace": None,
    }


def test_a_document_period_too_large_for_a_float_does_not_break_status_reads(env) -> None:
    client, container = env
    _ingest(client, "Memo")
    _policy(container, document_retention_days=10 ** 310)

    for route in ("/config/policy", "/security/posture"):
        resp = client.get(route)
        assert resp.status_code == 200, (route, resp.text)
    assert client.get("/config/policy").json()["retention"]["overdue"]["documents"] == 0


def test_a_failed_mutation_marker_after_the_delete_still_cleans_up(env, monkeypatch) -> None:
    client, container = env
    old = _ingest(client, "Old memo")
    _backdate(container.document_store, old, 40)
    _policy(container, retention_enforcement="enforce")
    removed: list[str] = []
    monkeypatch.setattr(container.ingest, "remove_document_artifacts", lambda doc_id=None: removed.append(doc_id))
    acl_deleted: list[str] = []
    monkeypatch.setattr(document_acl.get_acl_store(), "delete", lambda doc_id: acl_deleted.append(doc_id) or True)

    def fail() -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(container.document_store, "_touch_mutation", fail)
    result = _retention().purge(container)

    assert result["documents_deleted"] == 1
    assert removed == [old]
    assert acl_deleted == [old]
    assert container.document_store.get(old) is None


def test_two_processes_adding_the_age_column_at_once_do_not_fail(tmp_path: Path) -> None:
    """The second one finds the column already there and carries on."""
    import sqlite3

    path = tmp_path / "documents.db"
    DocumentStore(path).add(title="Memo", text="Shelving rules.")
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE documents DROP COLUMN text_stored_at")
    conn.commit()
    conn.close()

    class LosesTheRace(DocumentStore):
        def _ensure_schema(self) -> None:
            # The other process adds the column after this one looked and before it adds it.
            real_execute = self._conn.execute

            class Conn:
                def __getattr__(inner, name):
                    return getattr(self._conn_real, name)

                def execute(inner, sql, *args):
                    if sql.startswith("ALTER TABLE documents ADD COLUMN text_stored_at"):
                        real_execute(sql)
                    return real_execute(sql, *args)

            self._conn_real = self._conn
            self._conn = Conn()
            try:
                super()._ensure_schema()
            finally:
                self._conn = self._conn_real

    store = LosesTheRace(path)

    assert [doc.title for doc in store.list()] == ["Memo"]
