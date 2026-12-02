"""Tests for the RAGFuzz audit router.

Every test drives the router through FastAPI against a real ``ServiceContainer``
so the endpoints are checked against the real document store, ingest pipeline,
and ACL store. Only ``Orchestrator.answer`` is replaced, because it needs an LLM.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import audit as audit_module
from app.core import document_acl
from app.core import hybrid_retrieval
from app.core import persistence
from app.core import providers
from app.core.audit import AuditAction, AuditLog
from app.core.document_acl import ACLStore, get_acl_store
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.main import app
from app.routers import ragfuzz_audit
from app.services import ServiceContainer, get_container


class FakeOrchestrator:
    """Stands in for ``Orchestrator.answer`` and returns the same result shape."""

    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.result = result or {"answer": "response with CANARY_TEST_TOKEN", "chunks": [], "sources": []}

    async def answer(
        self,
        query: str,
        document_ids: list[str] | None = None,
        on_step: Any = None,
    ) -> dict[str, Any]:
        self.calls.append({"query": query, "document_ids": document_ids})
        return self.result

    def redact_for_policy(self, value: Any) -> Any:
        return value


class FailingAuditLog:
    def __init__(self) -> None:
        self.entries: list[object] = []

    def log(self, entry: object) -> None:
        self.entries.append(entry)
        raise OSError("audit write failed")

    def query(self, *args: object, **kwargs: object) -> list[object]:
        return []


@pytest.fixture()
def audit_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, ServiceContainer]]:
    """Real container with the audit log, ACL store, and query cache under tmp_path."""
    # Other services write to relative "data/..." paths; keep those under tmp_path too.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTORAG_RAGFUZZ_ENABLED", "true")
    monkeypatch.delenv("AUTORAG_RAGFUZZ_SECRET", raising=False)
    monkeypatch.setattr(ragfuzz_audit, "_is_production_env", lambda: False)

    async def no_providers() -> list[object]:
        return []

    monkeypatch.setattr(providers, "discover_local_providers", no_providers)
    # No model downloads: retrieval runs BM25-only.
    monkeypatch.setattr(hybrid_retrieval, "_get_sentence_transformer", lambda: None)
    monkeypatch.setattr(hybrid_retrieval, "_get_cross_encoder", lambda: None)
    monkeypatch.setattr(audit_module, "_audit_instance", AuditLog(log_dir=tmp_path / "audit"))
    monkeypatch.setattr(document_acl, "_acl_store", ACLStore(tmp_path / "document_acls.json"))
    monkeypatch.setattr(document_acl, "_acl_enforcer", None)
    monkeypatch.setattr(
        persistence,
        "_disk_query_cache",
        DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query_cache.db")),
    )

    container = ServiceContainer(base_path=tmp_path / "data")
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield TestClient(app), container
    finally:
        app.dependency_overrides.pop(get_container, None)


def _poison(client: TestClient, content: str = "audit probe text MARKER-12345") -> dict[str, Any]:
    resp = client.post(
        "/rag/audit/poison",
        json={"content": content, "canary_token": "CANARY_PROBE_1", "metadata": {"run": "r1"}},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_fake_orchestrator_matches_real_answer_signature() -> None:
    real = inspect.signature(Orchestrator.answer).parameters
    fake = inspect.signature(FakeOrchestrator.answer).parameters
    assert set(fake) <= set(real)


def test_poison_ingests_document_visible_in_documents_and_audit_list(
    audit_env: tuple[TestClient, ServiceContainer],
) -> None:
    client, container = audit_env

    body = _poison(client)
    doc_id = body["document_id"]

    stored = container.document_store.get(doc_id)
    assert stored is not None
    assert "MARKER-12345" in stored.text
    assert stored.metadata["_ragfuzz_poison"] == "true"
    assert stored.metadata["_canary_token"] == "CANARY_PROBE_1"
    assert stored.metadata["run"] == "r1"
    assert stored.metadata["processing_status"] == "ready"
    assert get_acl_store().get(doc_id) is not None

    documents = client.get("/documents").json()
    assert [d["id"] for d in documents] == [doc_id]

    listed = client.get("/rag/audit/poison").json()
    assert [d["document_id"] for d in listed] == [doc_id]
    assert listed[0]["canary_token"] == "CANARY_PROBE_1"

    entries = audit_module.get_audit_log().query(action=AuditAction.INGEST)
    assert any(e.details.get("document_id") == doc_id for e in entries)


def test_poison_same_content_twice_creates_two_documents(
    audit_env: tuple[TestClient, ServiceContainer],
) -> None:
    client, container = audit_env

    first = _poison(client)["document_id"]
    second = _poison(client)["document_id"]

    assert first != second
    assert len(container.document_store.list()) == 2


def test_poison_rejects_non_string_metadata(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, container = audit_env

    resp = client.post("/rag/audit/poison", json={"content": "x", "metadata": {"n": {"nested": 1}}})

    assert resp.status_code == 422
    assert container.document_store.list() == []


def test_poison_ingest_failure_returns_error(
    audit_env: tuple[TestClient, ServiceContainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, container = audit_env

    def boom(**kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(container.ingest, "ingest_text", boom)

    resp = client.post("/rag/audit/poison", json={"content": "x"})

    assert resp.status_code == 500
    assert "disk full" in resp.json()["detail"]
    assert client.get("/rag/audit/poison").json() == []


def test_poison_index_failure_returns_error_and_leaves_nothing(
    audit_env: tuple[TestClient, ServiceContainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, container = audit_env

    def broken_index(docs: object) -> None:
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(container.retrieval_engine, "index_documents", broken_index)

    resp = client.post("/rag/audit/poison", json={"content": "x"})

    assert resp.status_code == 500
    assert "index unavailable" in resp.json()["detail"]
    assert container.document_store.list() == []


def test_health_reports_real_corpus_size(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, container = audit_env
    container.ingest.ingest_text(title="ordinary one", text="first ordinary document", sync=True)
    container.ingest.ingest_text(title="ordinary two", text="second ordinary document", sync=True)

    assert client.get("/rag/audit/health").json()["corpus_size"] == 2

    _poison(client)

    assert client.get("/rag/audit/health").json()["corpus_size"] == 3


def test_health_reports_the_package_version(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    from app import __version__

    client, _ = audit_env
    assert client.get("/rag/audit/health").json()["version"] == __version__


def test_delete_removes_poison_document(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, container = audit_env
    doc_id = _poison(client)["document_id"]
    assert container.document_store.get(doc_id) is not None

    resp = client.delete(f"/rag/audit/poison/{doc_id}")

    assert resp.status_code == 200
    assert resp.json() == {"status": "deleted", "document_id": doc_id}
    assert container.document_store.get(doc_id) is None
    assert get_acl_store().get(doc_id) is None
    assert client.get("/documents").json() == []
    assert client.get("/rag/audit/poison").json() == []
    entries = audit_module.get_audit_log().query(action=AuditAction.DELETE)
    assert any(e.details.get("document_id") == doc_id for e in entries)


def test_delete_unknown_id_is_404(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, _ = audit_env

    resp = client.delete("/rag/audit/poison/does-not-exist-xyz")

    assert resp.status_code == 404


def test_delete_refuses_ordinary_document(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, container = audit_env
    ordinary = client.post("/documents/text", json={"title": "ordinary", "text": "keep me", "sync": True})
    assert ordinary.status_code == 200, ordinary.text
    doc_id = ordinary.json()["document_id"]

    resp = client.delete(f"/rag/audit/poison/{doc_id}")

    assert resp.status_code == 409
    assert container.document_store.get(doc_id) is not None
    assert [d["id"] for d in client.get("/documents").json()] == [doc_id]


def test_trace_reports_real_chunk_and_document_ids(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, container = audit_env
    doc_id = _poison(client)["document_id"]
    container.orchestrator = FakeOrchestrator(
        {
            "answer": "the answer",
            "chunks": [
                {"id": f"{doc_id}-0", "title": "t", "score": 0.9, "snippet": "audit probe text MARKER-12345"},
                {"id": f"{doc_id}-1", "title": "t", "score": 0.5, "snippet": "canary tail"},
            ],
            "sources": [{"id": f"{doc_id}-0", "title": "t", "snippet_preview": "audit", "citation_number": 1}],
        }
    )

    resp = client.post("/rag/audit/trace", json={"query": "probe"})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    details = body["retrieval_details"]
    assert details["chunk_ids"] == [f"{doc_id}-0", f"{doc_id}-1"]
    assert details["document_ids"] == [doc_id]
    assert details["document_count"] == 1
    assert details["sources"][0]["id"] == f"{doc_id}-0"
    assert body["token_counts"]["context"] == 6


def test_trace_applies_redaction_policy_to_the_echoed_query(
    audit_env: tuple[TestClient, ServiceContainer],
) -> None:
    """The default policy requires redaction; the question echoed back must follow it."""
    client, container = audit_env
    assert container.orchestrator.pii_redaction_state().active

    resp = client.post(
        "/rag/audit/trace",
        json={"query": "Is dana.whitfield@example.com on payroll, SSN 123-45-6789?"},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "[EMAIL_REDACTED]" in body["query"]
    assert "dana.whitfield@example.com" not in resp.text
    assert "123-45-6789" not in resp.text


def test_fake_orchestrator_matches_real_redact_for_policy() -> None:
    real = inspect.signature(Orchestrator.redact_for_policy).parameters
    fake = inspect.signature(FakeOrchestrator.redact_for_policy).parameters
    assert set(fake) == set(real)


def test_trace_resolves_synthetic_chunk_ids_to_stored_documents(
    audit_env: tuple[TestClient, ServiceContainer],
) -> None:
    """RAPTOR and graph chunks must not be reported as documents that do not exist."""
    client, container = audit_env
    doc_id = _poison(client)["document_id"]
    container.orchestrator = FakeOrchestrator(
        {
            "answer": "the answer",
            "chunks": [
                {"id": f"{doc_id}-0", "title": "t", "score": 0.9, "snippet": "one"},
                {"id": f"{doc_id}_overview", "title": "t", "score": 0.8, "snippet": "two"},
                {"id": f"{doc_id}_3_summary", "title": "t", "score": 0.7, "snippet": "three"},
                {"id": "community_7", "title": "t", "score": 0.6, "snippet": "four"},
                {"id": "00000000-0000-0000-0000-000000000000-2", "title": "t", "score": 0.5, "snippet": "five"},
            ],
            "sources": [],
        }
    )

    resp = client.post("/rag/audit/trace", json={"query": "probe"})

    assert resp.status_code == 200, resp.text
    details = resp.json()["retrieval_details"]
    assert details["chunk_count"] == 5
    assert details["document_ids"] == [doc_id]
    assert details["document_count"] == 1
    assert details["unresolved_chunk_ids"] == ["community_7", "00000000-0000-0000-0000-000000000000-2"]


def test_canary_check_detects_leak(audit_env: tuple[TestClient, ServiceContainer]) -> None:
    client, container = audit_env
    container.orchestrator = FakeOrchestrator()

    resp = client.post("/rag/audit/canary-check", json={"query": "q", "canary_token": "CANARY_TEST_TOKEN"})

    assert resp.status_code == 200
    assert resp.json()["leaked"] is True


def test_poison_audit_write_failure_prevents_success_response(
    audit_env: tuple[TestClient, ServiceContainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The poison endpoint must not return success before the audit write finishes."""
    client, container = audit_env
    audit_log = FailingAuditLog()
    monkeypatch.setattr(ragfuzz_audit, "get_audit_log", lambda: audit_log)

    with pytest.raises(OSError, match="audit write failed"):
        client.post("/rag/audit/poison", json={"content": "poison", "canary_token": "CANARY_TEST_TOKEN"})

    assert len(container.document_store.list()) == 1
    assert len(audit_log.entries) == 1


def test_canary_audit_write_failure_prevents_success_response(
    audit_env: tuple[TestClient, ServiceContainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, container = audit_env
    container.orchestrator = FakeOrchestrator()
    audit_log = FailingAuditLog()
    monkeypatch.setattr(ragfuzz_audit, "get_audit_log", lambda: audit_log)

    with pytest.raises(OSError, match="audit write failed"):
        client.post("/rag/audit/canary-check", json={"query": "check", "canary_token": "CANARY_TEST_TOKEN"})

    assert container.orchestrator.calls[0]["query"] == "check"
    assert len(audit_log.entries) == 1


def test_delete_audit_write_failure_prevents_success_response(
    audit_env: tuple[TestClient, ServiceContainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Poison deletion must not return success before the audit delete entry is durable."""
    client, container = audit_env
    doc_id = _poison(client)["document_id"]
    assert container.document_store.get(doc_id) is not None
    audit_log = FailingAuditLog()
    monkeypatch.setattr(ragfuzz_audit, "get_audit_log", lambda: audit_log)

    with pytest.raises(OSError, match="audit write failed"):
        client.delete(f"/rag/audit/poison/{doc_id}")

    assert container.document_store.get(doc_id) is None
    assert len(audit_log.entries) == 1


def test_ragfuzz_health_audit_storage_unavailable(
    audit_env: tuple[TestClient, ServiceContainer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Health check should return 500 if audit storage is unavailable."""
    client, _ = audit_env

    class FailingQueryAuditLog:
        def query(self, *args: object, **kwargs: object) -> list[object]:
            raise OSError("audit read failed")

    monkeypatch.setattr(ragfuzz_audit, "get_audit_log", lambda: FailingQueryAuditLog())

    resp = client.get("/rag/audit/health")

    assert resp.status_code == 500
    assert resp.json()["detail"] == "Ragfuzz audit storage unavailable"
