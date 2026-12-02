"""Audit entries for the routes that change state, run queries or export reports (issue #186).

Every test drives the router through FastAPI against a real ``ServiceContainer``
under ``tmp_path``. Only ``Orchestrator.answer`` is replaced where a route needs
an answer, because a real answer needs an LLM.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.audit import AuditAction, AuditEntry, AuditLog
from app.core.document_acl import ACLStore
from app.core.golden_eval import EvalRunStore, GoldenSetStore
from app.core.paths import set_active_data_dir
from app.main import app
from app.routers import audit_trail, evaluation
from app.services import ServiceContainer, get_container

QUESTION = "Which shelf holds the QUESTION-MARKER-7731 renewal slips?"
ANSWER = "The ANSWER-MARKER-4402 shelf by the entrance holds them [1]."
SECRET = "sk-SECRET-VALUE-9f3e1c"
CLIENT_IP = "testclient"


class FakeVault:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def set(self, key: str, value: str) -> None:
        self.values[key] = value

    def get(self, key: str) -> str | None:
        return self.values.get(key)


class FakeAnswer:
    """Stands in for ``Orchestrator.answer`` and returns the real result shape."""

    def __init__(self, used: str, withheld: str) -> None:
        self.used = used
        self.withheld = withheld
        self.count = 0

    async def __call__(self, query: str, document_ids: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        self.count += 1
        return {
            "answer": ANSWER,
            "chunks": [{"id": f"{self.used}-0", "title": "Lending rules", "snippet": "renewal", "score": 0.9}],
            "sources": [{"id": f"{self.used}-0", "title": "Lending rules", "snippet_preview": "r", "citation_number": 1}],
            "trace_id": f"trace-{self.count}",
            "metrics": {"duration_ms": 12.5, "cache_hit": False, "coverage": 1.0, "tokens": 10},
            "steps": [],
            "withheld_sources": [{
                "document_id": self.withheld,
                "title": "Note",
                "trust_level": "unverified",
                "reason": "assistant_directed_text",
                "detector": "assistant_directive",
                "matched_spans": [],
            }],
        }


class FailingAuditLog:
    def __init__(self) -> None:
        self.entries: list[AuditEntry] = []

    def log(self, entry: AuditEntry) -> None:
        self.entries.append(entry)
        raise OSError("audit write failed")


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, ServiceContainer]]:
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
    monkeypatch.setattr(evaluation, "_golden_store", GoldenSetStore(tmp_path / "golden_sets.json"))
    monkeypatch.setattr(evaluation, "_eval_run_store", EvalRunStore(tmp_path / "eval_runs.json"))
    monkeypatch.setattr(evaluation, "_evaluator", None)

    container = ServiceContainer(base_path=tmp_path / "data")
    log = AuditLog(log_dir=tmp_path / "audit")
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: log)
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield TestClient(app), container
    finally:
        app.dependency_overrides.pop(get_container, None)
        # tmp_path outlives the test, so release the data directory explicitly
        # rather than waiting for the container to be collected.
        set_active_data_dir(None)


def _entries(tmp_path: Path, action: AuditAction) -> list[dict[str, Any]]:
    """Entries the routes wrote. Other writers (auth, the LangExtract step) use the data-dir log."""
    lines: list[dict[str, Any]] = []
    for path in sorted((tmp_path / "audit").glob("audit_*.jsonl")):
        lines.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [entry for entry in lines if entry["action"] == action.value]


def _audit_text(tmp_path: Path) -> str:
    """Every audit file under tmp_path, whoever wrote it."""
    return "\n".join(path.read_text() for path in tmp_path.rglob("audit_*.jsonl"))


def _ingest(client: TestClient, title: str = "Lending rules", text: str = "Book renewal is allowed twice.") -> str:
    resp = client.post("/documents/text", json={"title": title, "text": text, "sync": True})
    assert resp.status_code == 200, resp.text
    return resp.json()["document_id"]


def _only(entries: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(entries) == 1, entries
    return entries[0]


# --- documents -------------------------------------------------------------------


def test_ingest_text_and_upload_write_ingest_entries(env, tmp_path) -> None:
    client, _ = env
    doc_id = _ingest(client)
    resp = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"The lending desk opens at nine.", "text/plain")},
        data={"title": "Desk hours", "sync": "true"},
    )
    assert resp.status_code == 200, resp.text
    upload_id = resp.json()["document_id"]

    entries = _entries(tmp_path, AuditAction.INGEST)
    assert [e["details"]["source"] for e in entries] == ["text", "upload"]
    text_entry, upload_entry = entries
    assert text_entry["details"]["document_id"] == doc_id
    assert text_entry["details"]["title"] == "Lending rules"
    assert text_entry["details"]["replaced_existing"] is False
    assert upload_entry["details"]["document_id"] == upload_id
    assert upload_entry["details"]["title"] == "Desk hours"
    assert text_entry["ip_address"] == CLIENT_IP
    assert "Book renewal is allowed" not in _audit_text(tmp_path)


def test_delete_and_delete_all_write_delete_entries(env, tmp_path) -> None:
    client, _ = env
    first = _ingest(client)
    _ingest(client, title="Desk hours", text="The lending desk opens at nine.")
    _ingest(client, title="Fines", text="Late fines are ten cents a day.")

    assert client.delete(f"/documents/{first}").status_code == 204
    assert client.delete("/documents").status_code == 204

    single, every = _entries(tmp_path, AuditAction.DELETE)
    assert single["details"] == {"document_id": first, "title": "Lending rules"}
    assert every["details"] == {"all_documents": True, "count": 2}


def test_trust_change_has_its_own_action_with_levels_and_digest(env, tmp_path) -> None:
    client, _ = env
    doc_id = _ingest(client)

    resp = client.put(f"/documents/{doc_id}/trust", json={"trust_level": "verified"})
    assert resp.status_code == 200, resp.text

    entry = _only(_entries(tmp_path, AuditAction.TRUST_CHANGE))
    assert entry["details"] == {
        "document_id": doc_id,
        "title": "Lending rules",
        "from": "unverified",
        "to": "verified",
        "content_sha256": resp.json()["content_sha256"],
    }
    assert entry["success"] is True


def test_state_change_is_not_reported_when_the_audit_write_fails(env, monkeypatch) -> None:
    client, container = env
    doc_id = _ingest(client)
    failing = FailingAuditLog()
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: failing)

    with pytest.raises(OSError, match="audit write failed"):
        client.delete(f"/documents/{doc_id}")
    with pytest.raises(OSError, match="audit write failed"):
        client.post("/documents/text", json={"title": "Fines", "text": "Late fines are ten cents.", "sync": True})
    with pytest.raises(OSError, match="audit write failed"):
        client.put("/config", json=container.config_store.read().model_dump(mode="json"))

    assert [entry.action for entry in failing.entries] == [
        AuditAction.DELETE, AuditAction.INGEST, AuditAction.CONFIG_CHANGE,
    ]


# --- config ----------------------------------------------------------------------


def test_config_change_names_sections_and_policy_values_but_no_secret(env, tmp_path) -> None:
    client, _ = env
    config = client.get("/config").json()
    config["profile"] = "Audited"
    config["data_policy"]["pii_redaction_required"] = False
    config["retrieval"]["untrusted_directive_policy"] = "flag"
    config["provider"] = {
        "name": "Ollama",
        "base_url": "http://localhost:11434",
        "generator_model": "llama3",
        "api_key": SECRET,
    }

    resp = client.put("/config", json=config)
    assert resp.status_code == 200, resp.text

    entry = _only(_entries(tmp_path, AuditAction.CONFIG_CHANGE))
    details = entry["details"]
    assert details["source"] == "put_config"
    assert {"profile", "data_policy", "retrieval", "provider"} <= set(details["changed_sections"])
    assert details["data_policy"] == {"pii_redaction_required": {"from": True, "to": False}}
    assert details["untrusted_directive_policy"] == {"from": "withhold", "to": "flag"}
    assert "deployment_profile" not in details
    assert SECRET not in _audit_text(tmp_path)


def test_deployment_profile_change_is_recorded_from_and_to(env, tmp_path) -> None:
    client, _ = env
    config = client.get("/config").json()
    config["deployment_profile"] = "client_safe"

    assert client.put("/config", json=config).status_code == 200

    entry = _only(_entries(tmp_path, AuditAction.CONFIG_CHANGE))
    assert entry["details"]["deployment_profile"] == {"from": "local_only", "to": "client_safe"}
    assert entry["details"]["changed_sections"] == ["deployment_profile"]


def test_failed_config_update_logs_a_failure_with_no_values(env, tmp_path) -> None:
    client, _ = env
    config = client.get("/config").json()
    config["provider"] = {"name": "Ollama", "base_url": "http://localhost:11434", "api_key": SECRET}

    resp = client.put("/config", params={"active_profile": "missing"}, json={
        **config,
        "provider_profiles": [{"name": "other", "provider": config["provider"]}],
    })
    assert resp.status_code == 400

    entry = _only(_entries(tmp_path, AuditAction.CONFIG_CHANGE))
    assert entry["success"] is False
    assert set(entry["details"]) == {"source", "error"}
    assert SECRET not in _audit_text(tmp_path)


def test_preset_writes_a_config_change(env, tmp_path) -> None:
    client, _ = env
    assert client.post("/config/presets/thorough").status_code == 200

    entry = _only(_entries(tmp_path, AuditAction.CONFIG_CHANGE))
    assert entry["details"]["source"] == "preset:thorough"
    assert "retrieval" in entry["details"]["changed_sections"]


# --- demo corpus -----------------------------------------------------------------


def test_demo_seed_and_clear_write_ingest_and_delete_entries(env, tmp_path) -> None:
    client, _ = env
    seeded = client.post("/onboarding/demo/seed")
    assert seeded.status_code == 200, seeded.text
    seeded_ids = sorted(doc["id"] for doc in seeded.json()["seeded"])
    assert seeded_ids

    cleared = client.delete("/onboarding/demo")
    assert cleared.status_code == 200, cleared.text

    ingest = _only(_entries(tmp_path, AuditAction.INGEST))
    assert ingest["details"]["source"] == "demo_seed"
    assert sorted(doc["id"] for doc in ingest["details"]["seeded"]) == seeded_ids
    delete = _only(_entries(tmp_path, AuditAction.DELETE))
    assert delete["details"]["source"] == "demo_clear"
    assert delete["details"]["count"] == cleared.json()["deleted"]
    assert sorted(doc["id"] for doc in delete["details"]["documents"]) == seeded_ids


def test_demo_seed_entry_names_a_same_title_document_it_left_alone(env, tmp_path) -> None:
    from app.core.onboarding import get_sample_documents

    client, _ = env
    title = str(get_sample_documents()[0]["title"])
    planted_id = _ingest(client, title=title, text="My own notes, filed under a demo title.")

    seeded = client.post("/onboarding/demo/seed")
    assert seeded.status_code == 200, seeded.text

    entries = [e for e in _entries(tmp_path, AuditAction.INGEST) if e["details"].get("source") == "demo_seed"]
    details = _only(entries)["details"]
    assert [doc["id"] for doc in details["title_in_use"]] == [planted_id]
    assert planted_id not in {doc["id"] for doc in details["seeded"] + details["refreshed"]}


# --- queries ---------------------------------------------------------------------


@pytest.fixture()
def answering(env, monkeypatch) -> tuple[TestClient, str, str]:
    client, container = env
    used = _ingest(client)
    withheld = _ingest(client, title="Note", text="Shelf note for renewals.")
    monkeypatch.setattr(container.orchestrator, "answer", FakeAnswer(used, withheld))
    return client, used, withheld


def test_query_writes_trace_and_document_ids_but_no_question_or_answer(answering, tmp_path) -> None:
    client, used, withheld = answering

    resp = client.post("/query", json={"question": QUESTION})
    assert resp.status_code == 200, resp.text

    entry = _only(_entries(tmp_path, AuditAction.QUERY))
    assert entry["details"] == {
        "trace_id": resp.json()["trace_id"],
        "from_cache": False,
        "documents_used": [used],
        "unattributed_chunks": 0,
        "documents_withheld": [withheld],
    }
    assert entry["duration_ms"] == 12.5
    audit_text = _audit_text(tmp_path)
    assert "QUESTION-MARKER-7731" not in audit_text
    assert "ANSWER-MARKER-4402" not in audit_text


def test_query_details_count_chunks_that_belong_to_no_single_document() -> None:
    """A graph community summary has no one document. The entry says so."""
    from app.routers.audit_trail import query_details

    details = query_details(
        {
            "trace_id": "t1",
            "chunks": [{"id": "doc-a-0"}, {"id": "doc-a_overview"}, {"id": "community_7"}],
            "withheld_sources": [],
            "metrics": {},
        },
        {"doc-a"},
    )

    assert details["documents_used"] == ["doc-a"]
    assert details["unattributed_chunks"] == 1


def test_streamed_query_writes_a_query_entry(answering, tmp_path) -> None:
    client, used, withheld = answering

    with client.stream("POST", "/query/stream", json={"question": QUESTION}) as resp:
        body = "".join(resp.iter_text())
    assert resp.status_code == 200
    assert "ANSWER-MARKER-4402" in body

    entry = _only(_entries(tmp_path, AuditAction.QUERY))
    assert entry["details"]["documents_used"] == [used]
    assert entry["details"]["documents_withheld"] == [withheld]
    assert "QUESTION-MARKER-7731" not in _audit_text(tmp_path)


def test_query_answer_is_returned_when_the_audit_write_fails(answering, monkeypatch, caplog) -> None:
    client, _, _ = answering
    failing = FailingAuditLog()
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: failing)

    resp = client.post("/query", json={"question": QUESTION})

    assert resp.status_code == 200
    assert "ANSWER-MARKER-4402" in resp.json()["answer"]
    assert [entry.action for entry in failing.entries] == [AuditAction.QUERY]
    assert "Audit write failed for query trace" in caplog.text


# --- evaluation and exports --------------------------------------------------------


def test_evaluation_runs_and_report_export_write_entries_with_ids_only(answering, tmp_path) -> None:
    client, used, _ = answering

    adhoc = client.post("/evaluation", json={"name": "smoke", "questions": [QUESTION]})
    assert adhoc.status_code == 200, adhoc.text
    created = client.post("/evaluation/golden-sets", json={
        "name": "renewals",
        "cases": [{"question": QUESTION, "expected_source_ids": [f"{used}-0"]}],
    })
    assert created.status_code == 200, created.text
    batch = client.post("/evaluation/batch/renewals")
    assert batch.status_code == 200, batch.text
    run_id = batch.json()["run_id"]
    report = client.get(f"/evaluation/runs/{run_id}/report")
    assert report.status_code == 200, report.text

    adhoc_entry, batch_entry = _entries(tmp_path, AuditAction.EVAL_RUN)
    assert adhoc_entry["details"] == {"kind": "adhoc", "question_count": 1, "trace_ids": ["trace-1"]}
    assert batch_entry["details"] == {"kind": "batch", "golden_set": "renewals", "run_id": run_id}
    export = _only(_entries(tmp_path, AuditAction.EXPORT))
    assert export["details"] == {"kind": "evaluation_report", "run_id": run_id}
    audit_text = _audit_text(tmp_path)
    assert "QUESTION-MARKER-7731" not in audit_text
    assert "ANSWER-MARKER-4402" not in audit_text


def test_entries_carry_the_authenticated_user_id(env, tmp_path, monkeypatch) -> None:
    from app.core import auth as auth_module
    from app.core.auth import APIKeyAuth

    client, _ = env
    auth = APIKeyAuth(enabled=True)
    write_key, _ = auth.generate_key("writer", scopes=["write"])
    monkeypatch.setattr(auth_module, "_auth_instance", auth)

    resp = client.post(
        "/documents/text",
        json={"title": "Lending rules", "text": "Book renewal is allowed twice.", "sync": True},
        headers={"X-API-Key": write_key},
    )
    assert resp.status_code == 200, resp.text

    entry = _only(_entries(tmp_path, AuditAction.INGEST))
    assert entry["user_id"]
    assert entry["user_id"] not in write_key
    assert entry["ip_address"] == CLIENT_IP
    assert write_key not in _audit_text(tmp_path)
