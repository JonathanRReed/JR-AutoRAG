"""The streaming query route binds chat history to the API key the same way the plain route does.

Synthetic data only. Two write keys, each with a private memo the other may not read.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.main import app
from app.services import ServiceContainer, get_container

FIRST, SECOND = "synthetic-writer-key-a1", "synthetic-writer-key-b1"
QUESTION = "Where does the crane stand?"
ROUTES = ["/query", "/query/stream"]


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


def stream_result(response) -> dict:
    events = [
        json.loads(line[len("data: ") :])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    return next(event["data"] for event in events if event["type"] == "result")


def ask(api, key: str | None, route: str, body: dict) -> dict:
    reply = api.post(route, json=body, headers={"X-API-Key": key} if key else {})
    assert reply.status_code == 200, reply.text
    return stream_result(reply) if route.endswith("/stream") else reply.json()


def give_second_key_its_own_note(api) -> None:
    post(
        api,
        SECOND,
        "/documents/text",
        {"title": "Note", "text": "The bell hangs in the south tower.", "sync": True},
    )


@pytest.mark.parametrize("route", ROUTES)
def test_same_key_history_is_kept(client, route) -> None:
    api = client(True)
    history = first_exchange(api, FIRST)
    assert (
        ask(api, FIRST, route, {"question": "Which quay?", "history": history})[
            "history_turns_withheld"
        ]
        == []
    )


@pytest.mark.parametrize("route", ROUTES)
def test_another_keys_history_is_withheld(client, route) -> None:
    api = client(True)
    history = first_exchange(api, FIRST)
    give_second_key_its_own_note(api)
    assert ask(api, SECOND, route, {"question": "Which quay?", "history": history})[
        "history_turns_withheld"
    ] == [1]


@pytest.mark.parametrize("route", ROUTES)
def test_no_auth_mode_keeps_history(client, route) -> None:
    api = client(False)
    history = first_exchange(api, None)
    assert (
        ask(api, None, route, {"question": "Which quay?", "history": history})[
            "history_turns_withheld"
        ]
        == []
    )


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("key", [FIRST, SECOND])
def test_authenticated_request_carries_a_nonempty_principal(
    client, monkeypatch, route, key
) -> None:
    api = client(True)
    orchestrator = app.dependency_overrides[get_container]().orchestrator
    original = orchestrator.answer
    seen: list[object] = []

    async def spy(*args, **kwargs):
        seen.append(kwargs.get("principal"))
        return await original(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "answer", spy)
    ask(api, key, route, {"question": QUESTION})
    expected = hashlib.sha256(key.encode()).hexdigest()[:16]
    assert seen == [expected]
    assert isinstance(seen[0], str) and len(seen[0]) == 16


@pytest.mark.parametrize("route", ROUTES)
def test_authenticated_request_without_a_valid_key_never_reaches_the_answer(
    client, route
) -> None:
    api = client(True)
    for headers in ({}, {"X-API-Key": "synthetic-not-a-key"}):
        assert api.post(
            route, json={"question": QUESTION}, headers=headers
        ).status_code in (401, 403)


@pytest.mark.parametrize("route", ROUTES)
def test_history_proven_on_one_route_is_bound_on_the_other(client, route) -> None:
    """A proof issued by the stream route is still bound to its key on the plain route, and back."""
    api = client(True)
    other = "/query" if route.endswith("/stream") else "/query/stream"
    post(
        api,
        FIRST,
        "/documents/text",
        {"title": "Memo", "text": "The crane stands on the north quay.", "sync": True},
    )
    answer = ask(api, FIRST, route, {"question": QUESTION})
    history = [
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "content": answer["answer"],
            "screening_proof": answer["screening_proof"],
        },
    ]
    give_second_key_its_own_note(api)
    assert (
        ask(api, FIRST, other, {"question": "Which quay?", "history": history})[
            "history_turns_withheld"
        ]
        == []
    )
    assert ask(api, SECOND, other, {"question": "Which quay?", "history": history})[
        "history_turns_withheld"
    ] == [1]
