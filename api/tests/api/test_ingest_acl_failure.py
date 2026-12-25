"""A document is never stored without its ACL, also when the ACL can't be saved.

With auth on and the default AUTORAG_ACL_DEFAULT_PUBLIC, a row with no ACL
reads as public.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import auth as auth_module
from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.auth import APIKeyAuth
from app.core.document_acl import ACLStore
from app.core.paths import set_active_data_dir
from app.main import app
from app.services import ServiceContainer, get_container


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
        yield TestClient(app, raise_server_exceptions=False), container
    finally:
        app.dependency_overrides.pop(get_container, None)
        set_active_data_dir(None)


def _fail_acl_saves(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(acls) -> None:
        raise OSError("acl file is read-only")

    monkeypatch.setattr(document_acl.get_acl_store(), "_save", fail)


def _keys(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    auth = APIKeyAuth(enabled=True)
    ann, _ = auth.generate_key("ann", scopes=["read", "write"])
    bob, _ = auth.generate_key("bob", scopes=["read"])
    monkeypatch.setattr(auth_module, "_auth_instance", auth)
    return ann, bob


@pytest.mark.parametrize("sync", [True, False])
def test_a_new_text_document_whose_acl_failed_is_removed(env, monkeypatch, sync: bool) -> None:
    client, container = env
    ann, bob = _keys(monkeypatch)
    _fail_acl_saves(monkeypatch)

    resp = client.post(
        "/documents/text",
        json={"title": "Ann's notes", "text": "Ann's private salary notes.", "sync": sync},
        headers={"X-API-Key": ann},
    )

    assert resp.status_code == 400
    listed = client.get("/documents", headers={"X-API-Key": bob}).json()
    assert [doc["title"] for doc in listed] == []
    assert container.document_store.get_by_title("Ann's notes") is None


def test_a_new_uploaded_document_whose_acl_failed_is_removed(env, monkeypatch) -> None:
    client, container = env
    ann, bob = _keys(monkeypatch)
    _fail_acl_saves(monkeypatch)

    resp = client.post(
        "/documents/upload",
        data={"title": "Ann's upload", "sync": "true"},
        files={"file": ("notes.txt", b"Ann's private salary notes.", "text/plain")},
        headers={"X-API-Key": ann},
    )

    assert resp.status_code == 400
    listed = client.get("/documents", headers={"X-API-Key": bob}).json()
    assert [doc["title"] for doc in listed] == []
    assert container.document_store.get_by_title("Ann's upload") is None


def test_a_replaced_document_whose_acl_failed_is_kept(env, monkeypatch) -> None:
    client, container = env
    resp = client.post("/documents/text", json={"title": "Memo", "text": "First text.", "sync": True})
    doc_id = resp.json()["document_id"]
    # Stored before ACLs existed: the replacement tries to give it one.
    document_acl.get_acl_store().delete(doc_id)
    _fail_acl_saves(monkeypatch)

    resp = client.post("/documents/text", json={"title": "Memo", "text": "Second text.", "sync": True})

    assert resp.status_code == 400
    assert container.document_store.get(doc_id) is not None


def test_the_access_rule_is_there_before_the_document_is(env, monkeypatch) -> None:
    client, container = env
    ann, _ = _keys(monkeypatch)
    rules = []
    write = container.document_store._write_doc

    def recording(doc, **kwargs):
        rules.append((doc.title, document_acl.get_acl_store().get(doc.id)))
        write(doc, **kwargs)

    monkeypatch.setattr(container.document_store, "_write_doc", recording)
    headers = {"X-API-Key": ann}
    text = client.post("/documents/text", json={"title": "Typed", "text": "Salary notes.", "sync": True}, headers=headers)
    upload = client.post(
        "/documents/upload", data={"title": "Uploaded", "sync": "true"},
        files={"file": ("notes.txt", b"Salary notes.", "text/plain")}, headers=headers,
    )
    assert (text.status_code, upload.status_code) == (200, 200)
    assert {title for title, _ in rules} == {"Typed", "Uploaded"}
    for title, rule in rules:
        assert rule is not None and not rule.is_public, title


def test_every_start_says_how_many_documents_any_key_can_read(env, monkeypatch, tmp_path, caplog) -> None:
    client, container = env
    add = {"title": "Memo", "text": "First text.", "sync": True}
    client.post("/documents/text", json=add)
    ann, _ = _keys(monkeypatch)
    ServiceContainer(base_path=tmp_path / "data")
    assert "every key can read them" not in caplog.text

    document_acl.get_acl_store()._path.unlink()
    monkeypatch.setattr(document_acl, "_acl_store", ACLStore(tmp_path / "document_acls.json"))
    monkeypatch.setattr(document_acl, "_acl_enforcer", None)
    # Adding a document makes a new access file. The first document is still open to all.
    client.post("/documents/text", json={**add, "title": "Later"}, headers={"X-API-Key": ann})
    assert document_acl.get_acl_store()._path.exists()
    ServiceContainer(base_path=tmp_path / "data")
    assert "1 stored documents have no access rule, so every key can read them" in caplog.text


def test_a_document_added_during_delete_all_keeps_its_rule(env, monkeypatch) -> None:
    client, container = env
    client.post("/documents/text", json={"title": "Old", "text": "Old text.", "sync": True})
    old_id = container.document_store.get_by_title("Old").id
    ann, bob = _keys(monkeypatch)
    admin, _ = auth_module._auth_instance.generate_key("owner", scopes=["read", "write", "admin"])
    clear = container.document_store.clear

    def clear_then_ann_uploads():
        deleted = clear()
        added = client.post(
            "/documents/text", json={"title": "Ann's notes", "text": "Ann's private salary notes.", "sync": True},
            headers={"X-API-Key": ann},
        )
        assert added.status_code == 200
        return deleted

    monkeypatch.setattr(container.document_store, "clear", clear_then_ann_uploads)
    assert client.delete("/documents", headers={"X-API-Key": admin}).status_code == 204

    titles = {key: [doc["title"] for doc in client.get("/documents", headers={"X-API-Key": key}).json()] for key in (ann, bob)}
    assert titles == {ann: ["Ann's notes"], bob: []}
    assert document_acl.get_acl_store().get(old_id) is None
