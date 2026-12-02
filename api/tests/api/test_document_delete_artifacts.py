"""Deleting a document removes its LangExtract artifact (#173)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.document_acl import ACLStore
from app.core.paths import set_active_data_dir
from app.main import app
from app.services import ServiceContainer, get_container

MARKER = "DELETED-MARKER-5521"


class FakeVault:
    def set(self, key: str, value: str) -> None:
        pass

    def get(self, key: str) -> str | None:
        return None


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
    container = ServiceContainer(base_path=tmp_path / "data")
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield TestClient(app), container
    finally:
        app.dependency_overrides.pop(get_container, None)
        set_active_data_dir(None)


def _ingest_with_artifact(client: TestClient, container: ServiceContainer, title: str) -> tuple[str, Path]:
    resp = client.post("/documents/text", json={"title": title, "text": "Shelving rules.", "sync": True})
    assert resp.status_code == 200, resp.text
    doc_id = resp.json()["document_id"]
    # What ingest writes when LangExtract runs: the extracted facts, by document id.
    artifact = container.ingest._langextract.persist_artifact(
        doc_id, {"document_id": doc_id, "synthetic_sections": [MARKER]},
    )
    assert artifact.exists()
    return doc_id, artifact


def test_deleting_a_document_removes_its_langextract_artifact(env) -> None:
    client, container = env
    doc_id, artifact = _ingest_with_artifact(client, container, "Extracted")

    assert client.delete(f"/documents/{doc_id}").status_code == 204

    assert not artifact.exists()


def test_deleting_all_documents_removes_every_langextract_artifact(env) -> None:
    client, container = env
    _, first = _ingest_with_artifact(client, container, "First")
    _, second = _ingest_with_artifact(client, container, "Second")

    assert client.delete("/documents").status_code == 204

    assert not first.exists()
    assert not second.exists()


def test_clearing_the_demo_corpus_removes_its_langextract_artifacts(env) -> None:
    client, container = env
    assert client.post("/onboarding/demo/seed").status_code == 200
    demo = [doc for doc in container.document_store.list() if doc.metadata.get("demo_corpus") == "true"]
    artifacts = [
        container.ingest._langextract.persist_artifact(doc.id, {"document_id": doc.id, "raw": MARKER})
        for doc in demo
    ]

    assert client.delete("/onboarding/demo").status_code == 200

    assert [path for path in artifacts if path.exists()] == []


def test_an_id_with_path_parts_cannot_delete_a_file_outside_the_artifact_directory(tmp_path: Path) -> None:
    from app.core.langextract_enricher import LangExtractEnricher

    enricher = LangExtractEnricher(data_dir=tmp_path / "data")
    outside = tmp_path / "data" / "keep.json"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_text("{}")

    enricher.delete_artifact("../keep")

    assert outside.exists()


def test_a_failed_acl_write_leaves_the_stored_acls_readable(tmp_path: Path, monkeypatch) -> None:
    """The ACL file decides who may read a document, so a write never truncates it first."""
    from app.core import document_acl
    from app.core.document_acl import ACLStore, DocumentACL

    path = tmp_path / "document_acls.json"
    store = ACLStore(path)
    store.set(DocumentACL.create_private("doc-1", owner="ann"))

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(document_acl.json, "dump", fail)
    try:
        store.set(DocumentACL.create_private("doc-2", owner="bo"))
    except OSError:
        pass
    monkeypatch.undo()

    assert ACLStore(path).get("doc-1") is not None


@pytest.mark.parametrize("route", ["one", "all", "demo"])
def test_a_failed_artifact_removal_does_not_leave_the_text_indexed(env, monkeypatch, route) -> None:
    """The index is rebuilt before the artifact is removed, so a failure there cannot skip it.

    Until the rebuild the index still holds the deleted text, and its ACL is gone.
    """
    client, container = env
    if route == "demo":
        assert client.post("/onboarding/demo/seed").status_code == 200
    else:
        _ingest_with_artifact(client, container, "Shelf memo")
    doc_id = container.document_store.list()[0].id
    rebuilt: list[int] = []
    real_build = container.retrieval_engine.build
    monkeypatch.setattr(container.retrieval_engine, "build", lambda *a, **k: (rebuilt.append(1), real_build(*a, **k))[1])

    def fail(doc_id: str | None = None) -> None:
        assert rebuilt, "the artifact was removed before the index was rebuilt"
        raise OSError("artifact file is read-only")

    monkeypatch.setattr(container.ingest, "remove_document_artifacts", fail)
    path = {"one": f"/documents/{doc_id}", "all": "/documents", "demo": "/onboarding/demo"}[route]
    with pytest.raises(OSError):
        client.delete(path)

    assert rebuilt == [1]
    assert container.document_store.list() == []


@pytest.mark.parametrize("route", ["one", "all", "demo"])
def test_a_failed_index_rebuild_still_removes_the_artifact(env, monkeypatch, route) -> None:
    """The row is gone by then, so nothing would come back for the artifact later."""
    client, container = env
    if route == "demo":
        assert client.post("/onboarding/demo/seed").status_code == 200
    else:
        _ingest_with_artifact(client, container, "Shelf memo")
    removed: list[str | None] = []
    monkeypatch.setattr(container.ingest, "remove_document_artifacts", lambda doc_id=None: removed.append(doc_id))

    def fail(*args, **kwargs) -> None:
        raise RuntimeError("index build failed")

    monkeypatch.setattr(container.retrieval_engine, "build", fail)
    doc_id = container.document_store.list()[0].id
    path = {"one": f"/documents/{doc_id}", "all": "/documents", "demo": "/onboarding/demo"}[route]
    with pytest.raises(RuntimeError):
        client.delete(path)

    assert removed


def test_clearing_the_demo_tries_every_artifact_when_one_cannot_be_removed(env, monkeypatch) -> None:
    client, container = env
    assert client.post("/onboarding/demo/seed").status_code == 200
    demo_ids = [doc.id for doc in container.document_store.list()]
    assert len(demo_ids) > 1
    tried: list[str | None] = []

    def fail_first(doc_id: str | None = None) -> None:
        tried.append(doc_id)
        if len(tried) == 1:
            raise OSError("artifact file is read-only")

    monkeypatch.setattr(container.ingest, "remove_document_artifacts", fail_first)
    with pytest.raises(OSError):
        client.delete("/onboarding/demo")

    assert sorted(tried) == sorted(demo_ids)
