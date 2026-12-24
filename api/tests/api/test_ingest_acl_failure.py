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


def test_a_start_with_keys_and_documents_but_no_access_file_says_so(env, monkeypatch, tmp_path, caplog) -> None:
    client, container = env
    client.post("/documents/text", json={"title": "Memo", "text": "First text.", "sync": True})
    _keys(monkeypatch)
    ServiceContainer(base_path=tmp_path / "data")
    assert "no access file" not in caplog.text
    document_acl.get_acl_store()._path.unlink()
    ServiceContainer(base_path=tmp_path / "data")
    assert "every key can read every document already here" in caplog.text
