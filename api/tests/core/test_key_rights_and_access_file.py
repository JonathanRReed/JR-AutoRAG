"""What each kind of API key may do, and what a damaged access file does."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.core import document_acl
from app.core.auth import APIKeyAuth
from app.core.document_acl import (
    ACLEnforcer,
    ACLStore,
    DamagedACLFileError,
    DocumentACL,
    get_acl_enforcer,
    get_acl_store,
)
from app.core.security_middleware import PUBLIC_PATHS, _resolve_required_scope
from app.main import app
from app.routers import query
from app.schemas.query import QueryRequest


@pytest.fixture
def keys(monkeypatch):
    def build(**settings: str) -> APIKeyAuth:
        for name in ("AUTORAG_API_KEYS", "AUTORAG_WRITE_KEYS", "AUTORAG_READ_KEYS"):
            monkeypatch.delenv(name, raising=False)
        for name, value in settings.items():
            monkeypatch.setenv(name, value)
        return APIKeyAuth(enabled=True)
    return build


def _rights(auth: APIKeyAuth, key: str) -> list[str]:
    return [scope for scope in ("read", "write", "eval", "admin") if auth.verify(key, required_scope=scope)]


def test_the_setting_a_key_is_in_decides_its_rights(keys) -> None:
    auth = keys(AUTORAG_API_KEYS="owner", AUTORAG_WRITE_KEYS="editor", AUTORAG_READ_KEYS="guest, second")
    assert _rights(auth, "owner") == ["read", "write", "eval", "admin"]
    assert _rights(auth, "editor") == ["read", "write"]
    assert _rights(auth, "guest") == _rights(auth, "second") == ["read"]
    assert _rights(auth, "") == _rights(auth, "stranger") == []


def test_existing_keys_keep_working_whatever_characters_they_hold(keys) -> None:
    auth = keys(AUTORAG_API_KEYS="abc:read,x=y;admin")
    assert "admin" in _rights(auth, "abc:read")
    assert "admin" in _rights(auth, "x=y;admin")
    assert _rights(auth, "abc") == []


def test_a_key_in_two_settings_gets_the_smaller_rights_and_the_log_does_not_name_it(keys, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        auth = keys(AUTORAG_API_KEYS="moved-key", AUTORAG_WRITE_KEYS="moved-key", AUTORAG_READ_KEYS="moved-key")
    assert _rights(auth, "moved-key") == ["read"]
    assert "AUTORAG_READ_KEYS" in caplog.text
    assert "moved-key" not in caplog.text


# Every route a read-only key reaches. Before adding one here, check that it
# holds back documents the key may not read, or shows nothing from documents.
READ_ONLY_KEY_REACHES = {
    "GET /api/artifacts/status",
    "GET /api/cache/status",
    "GET /api/metrics/models/recommendations",
    "GET /api/metrics/presets/estimates",
    "GET /api/metrics/presets/estimates/{preset}",
    "GET /api/metrics/quality/gates",
    "GET /documents",
    "GET /documents/{document_id}/page",
    "GET /documents/{document_id}/preview",
    "GET /documents/{document_id}/span",
    "GET /documents/reading",  # only the files this key sent
    "GET /documents/reading/{upload_id}",  # only to the key that sent the file
    "GET /documents/preparing",  # only how many documents are ready, of all
    "GET /documents/unread",  # only documents this key may read
    "POST /documents/{document_id}/page-search",
    "GET /evaluation/golden-sets",
    "GET /evaluation/runs",
    "GET /evaluation/runs/{run_id}/compare/{other_run_id}",
    "GET /monitoring/cache",
    "GET /monitoring/metrics",
    "GET /monitoring/metrics/quality",
    "GET /monitoring/metrics/retrieval",
    "GET /monitoring/metrics/stages",
    "GET /onboarding",
    "POST /query",
    "POST /query/stream",
    "GET /security/posture",
}


def test_a_read_only_key_reaches_only_the_listed_routes() -> None:
    reached = {
        f"{method.upper()} {path}"
        for path, operations in app.openapi()["paths"].items()
        if path not in PUBLIC_PATHS
        for method in operations
        if _resolve_required_scope(path, method) == "read"
    }
    assert reached == READ_ONLY_KEY_REACHES


def test_a_read_only_key_asks_only_about_documents_open_to_it(keys, monkeypatch, tmp_path) -> None:
    auth = keys(AUTORAG_API_KEYS="owner", AUTORAG_READ_KEYS="guest")
    store = ACLStore(tmp_path / "document_acls.json")
    store.set(DocumentACL.create_private("secret", "owner-id"))
    store.set(DocumentACL.create_public("open", "owner-id"))
    monkeypatch.setattr(query, "get_auth", lambda: auth)
    monkeypatch.setattr(query, "get_acl_enforcer", lambda default_public: ACLEnforcer(store, default_public))
    container = SimpleNamespace(
        document_store=SimpleNamespace(list=lambda: [SimpleNamespace(id="secret"), SimpleNamespace(id="open")])
    )

    def scope_of(key: str, document_ids: list[str] | None = None):
        request = SimpleNamespace(state=SimpleNamespace(user_id=f"{key}-id", scopes=auth.get_scopes(key)))
        payload = QueryRequest(question="What does it say?", document_ids=document_ids)
        return query._resolve_query_access(payload, request, container)[0]

    assert scope_of("guest") == ["open"]
    assert scope_of("owner") is None  # Every document.
    with pytest.raises(HTTPException) as refused:
        scope_of("guest", ["secret"])
    assert refused.value.status_code == 403
    # When it may read them all they are still named, so one added meanwhile is not searched.
    store.set(DocumentACL.create_public("secret", "owner-id"))
    assert scope_of("guest") == ["secret", "open"]


def _entry(**changes) -> dict:
    return {**DocumentACL.create_private("doc", "owner-id").to_dict(), **changes}


@pytest.mark.parametrize("content", [
    "",
    '{"doc": {"document_id": "doc", "own',
    "[]",
    json.dumps({"other": {"document_id": "other"}, "doc": _entry()}),
    json.dumps({"doc": _entry(owner=None)}),
    json.dumps({"doc": _entry(readers="a*b")}),
    json.dumps({"doc": _entry(writers=None)}),
    json.dumps({"doc": _entry(created_at="yesterday")}),
], ids=["empty", "cut-off", "list", "one-entry-without-owner", "no-owner", "readers-text", "writers-null", "date"])
def test_a_damaged_access_file_closes_access_and_stays_as_it_is(tmp_path, monkeypatch, content) -> None:
    path = tmp_path / "document_acls.json"
    path.write_text(content)
    monkeypatch.setattr(document_acl, "migrate_legacy_file", lambda name: path)
    monkeypatch.setattr(document_acl, "_acl_store", None)
    monkeypatch.setattr(document_acl, "_acl_enforcer", None)

    # Asked again and again, as requests would, it never hands out an empty store.
    for _ in range(2):
        with pytest.raises(DamagedACLFileError, match="document_acls.json"):
            get_acl_enforcer(default_public=True)
        with pytest.raises(DamagedACLFileError):
            get_acl_store()
    assert path.read_text() == content
    assert [file.name for file in tmp_path.iterdir()] == ["document_acls.json"]


def test_an_access_file_that_cannot_be_opened_closes_access(tmp_path) -> None:
    (tmp_path / "folder.json").mkdir()
    with pytest.raises(DamagedACLFileError):
        ACLStore(tmp_path / "folder.json")
    link = tmp_path / "link.json"
    link.symlink_to(tmp_path / "unplugged-disk" / "document_acls.json")
    with pytest.raises(DamagedACLFileError):
        ACLStore(link)


def test_a_new_data_folder_and_a_good_file_still_load(tmp_path) -> None:
    path = tmp_path / "document_acls.json"
    store = ACLStore(path)
    assert store.get("doc") is None
    store.set(DocumentACL.create_private("doc", "owner-id"))
    again = ACLStore(path)
    assert again.get("doc").can_read("owner-id")
    assert not again.get("doc").can_read("guest-id")


def test_the_access_file_is_on_the_disk_before_it_replaces_the_old_one(tmp_path, monkeypatch) -> None:
    steps = []
    fsync, replace = document_acl.os.fsync, document_acl.os.replace
    monkeypatch.setattr(document_acl.os, "fsync", lambda fd: (steps.append("fsync"), fsync(fd)))
    monkeypatch.setattr(document_acl.os, "replace", lambda a, b: (steps.append("replace"), replace(a, b)))
    ACLStore(tmp_path / "document_acls.json").set(DocumentACL.create_private("doc", "ann"))
    assert steps == ["fsync", "replace"]
