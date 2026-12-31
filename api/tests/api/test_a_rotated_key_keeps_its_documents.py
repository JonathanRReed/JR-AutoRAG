"""A writer whose key is replaced keeps the private documents it added."""
from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from app.core import auth, document_acl
from app.main import app
from app.services import ServiceContainer, get_container


def hand_over_command():
    """The module that hands a key's documents to its replacement, or None if there is none."""
    try:
        return importlib.import_module("app.rotate_key")
    except ModuleNotFoundError:
        return None


OLD, NEW, ADMIN = "synthetic-writer-old-1", "synthetic-writer-new-1", "synthetic-admin-key-1"


def use_keys(monkeypatch, writer: str) -> None:
    monkeypatch.setenv("AUTORAG_API_KEYS", ADMIN)
    monkeypatch.setenv("AUTORAG_WRITE_KEYS", writer)
    monkeypatch.setattr(auth, "_auth_instance", auth.APIKeyAuth(enabled=True))


@pytest.fixture()
def container(tmp_path, monkeypatch):
    use_keys(monkeypatch, OLD)
    world = ServiceContainer(base_path=tmp_path)
    app.dependency_overrides[get_container] = lambda: world
    yield world
    app.dependency_overrides.pop(get_container, None)
    world.close()


def titles(client: TestClient, key: str) -> list[str]:
    return [doc["title"] for doc in client.get("/documents", headers={"X-API-Key": key}).json()]


@pytest.mark.parametrize("rotated", [False, True])
def test_a_new_key_reads_what_the_old_one_added_once_it_is_handed_over(container, monkeypatch, rotated) -> None:
    client = TestClient(app)
    made = client.post("/documents/text", json={"title": "Plan", "text": "The crane stands on the north quay.", "sync": True},
                       headers={"X-API-Key": OLD})
    assert made.status_code == 200, made.text
    assert titles(client, OLD) == ["Plan"]
    if rotated:
        monkeypatch.setenv("AUTORAG_OLD_KEY", OLD)
        monkeypatch.setenv("AUTORAG_NEW_KEY", NEW)
        command = hand_over_command()
        assert command is not None, "there is no command to hand the documents to the new key"
        assert command.main() == 0
    use_keys(monkeypatch, NEW)
    assert titles(client, NEW) == (["Plan"] if rotated else [])
    assert titles(client, ADMIN) == ["Plan"]
    acl = document_acl.get_acl_store().get(made.json()["document_id"])
    assert acl is not None and not acl.is_public


def test_the_same_key_twice_is_refused(monkeypatch, capsys) -> None:
    monkeypatch.setenv("AUTORAG_OLD_KEY", OLD)
    monkeypatch.setenv("AUTORAG_NEW_KEY", OLD)
    command = hand_over_command()
    assert command is not None, "there is no command to hand the documents to the new key"
    assert command.main() == 2
