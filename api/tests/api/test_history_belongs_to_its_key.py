"""An answer the server proved for one API key is not taken as model history for another key.

Synthetic data only. Two write keys, each with a private memo the other may not read.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.main import app
from app.services import ServiceContainer, get_container

FIRST, SECOND = "synthetic-writer-key-a1", "synthetic-writer-key-b1"
QUESTION = "Where does the crane stand?"


def use_keys(monkeypatch, enabled: bool) -> None:
    monkeypatch.delenv("AUTORAG_API_KEYS", raising=False)
    monkeypatch.delenv("AUTORAG_READ_KEYS", raising=False)
    monkeypatch.setenv("AUTORAG_WRITE_KEYS", f"{FIRST},{SECOND}")
    monkeypatch.setattr(auth, "_auth_instance", auth.APIKeyAuth(enabled=enabled))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    def start(enabled: bool) -> TestClient:
        use_keys(monkeypatch, enabled)
        world = ServiceContainer(base_path=tmp_path)
        app.dependency_overrides[get_container] = lambda: world
        started.append(world)
        return TestClient(app)

    started: list[ServiceContainer] = []
    yield start
    app.dependency_overrides.pop(get_container, None)
    for world in started:
        world.close()


class Recorder:
    """A language model that keeps what it is sent."""

    base_url, default_model = "http://127.0.0.1:9", "test"

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def chat(self, messages: Any, **_: Any) -> str:
        self.sent.append("\n".join(str(message.get("content")) for message in messages))
        return "The bell hangs in the south tower [1]."

    async def complete(self, prompt: str, **_: Any) -> str:
        return await self.chat([{"content": prompt}])

    async def chat_stream(self, messages: Any, **_: Any) -> Any:
        yield await self.chat(messages)


def post(client: TestClient, key: str | None, path: str, body: dict) -> dict:
    reply = client.post(path, json=body, headers={"X-API-Key": key} if key else {})
    assert reply.status_code == 200, reply.text
    return reply.json()


def first_exchange(client: TestClient, key: str | None) -> list[dict]:
    post(
        client,
        key,
        "/documents/text",
        {"title": "Memo", "text": "The crane stands on the north quay.", "sync": True},
    )
    answer = post(client, key, "/query", {"question": QUESTION})
    assert answer["screening_proof"]
    return [
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "content": answer["answer"],
            "screening_proof": answer["screening_proof"],
        },
    ]


def test_an_answer_proven_for_one_key_is_withheld_from_another(client) -> None:
    api = client(True)
    history = first_exchange(api, FIRST)
    # The second key has a memo of its own, and may not read the first key's memo the answer came from.
    post(
        api,
        SECOND,
        "/documents/text",
        {"title": "Note", "text": "The bell hangs in the south tower.", "sync": True},
    )
    assert [
        doc["title"]
        for doc in api.get("/documents", headers={"X-API-Key": SECOND}).json()
    ] == ["Note"]
    assert post(api, SECOND, "/query", {"question": "Which quay?", "history": history})[
        "history_turns_withheld"
    ] == [1]


def test_the_same_key_keeps_its_own_history(client) -> None:
    api = client(True)
    history = first_exchange(api, FIRST)
    assert (
        post(api, FIRST, "/query", {"question": "Which quay?", "history": history})[
            "history_turns_withheld"
        ]
        == []
    )


def test_without_keys_history_is_kept_as_before(client) -> None:
    api = client(False)
    history = first_exchange(api, None)
    assert (
        post(api, None, "/query", {"question": "Which quay?", "history": history})[
            "history_turns_withheld"
        ]
        == []
    )


def test_the_model_is_not_sent_another_keys_answer(client) -> None:
    api = client(True)
    history = first_exchange(api, FIRST)
    assert "north quay" in history[1]["content"]
    post(
        api,
        SECOND,
        "/documents/text",
        {"title": "Note", "text": "The bell hangs in the south tower.", "sync": True},
    )
    model = app.dependency_overrides[get_container]().orchestrator._provider = (
        Recorder()
    )
    post(
        api,
        SECOND,
        "/query",
        {"question": "Where does the bell hang?", "history": history},
    )
    assert model.sent, "the request reached the model"
    assert not any("north quay" in prompt for prompt in model.sent)
