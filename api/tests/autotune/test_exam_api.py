"""The /exam routes, and every way a document can be deleted."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from exam_world import add, fill, finish, made_up

from app.core import retention
from app.core.security_middleware import ROUTE_TIMEOUTS, _resolve_required_scope


def test_from_nothing_to_a_result_through_the_api(container, model, client, tmp_path):
    assert client.post("/exam/build", json={}).status_code == 409
    fill(container, 24)
    assert client.get("/exam").json()["counts"]["active"] == 0
    assert client.post("/exam/run", json={"kind": "check"}).status_code == 409

    started = client.post("/exam/build", json={"target": 60, "minutes": 5})
    assert started.status_code == 202 and started.json()["kind"] == "build"
    finish(container.exam.job)
    job = client.get("/exam/job").json()
    assert job["status"] == "finished" and job["model_calls"] > 0

    exam = client.get("/exam").json()
    assert exam["counts"]["active"] >= 60 and exam["sealed"]["uses_left"] == 3 and exam["model_calls_per_question"] > 0
    assert "not as your accuracy" in exam["note"]

    page = client.get("/exam/questions", params={"split": "sealed", "limit": 5}).json()
    assert len(page["questions"]) == 5 < page["total"]
    one = next(q for q in page["questions"] if q["answerable"])
    assert one["places"][0]["quote"] and one["places"][0]["title"].startswith("Record")

    for kind in ("check", "tune"):
        assert client.post("/exam/run", json={"kind": kind}).status_code == 202
        finish(container.exam.job)
    runs = client.get("/exam/runs").json()
    assert [r["kind"] for r in runs] == ["tune", "check"]
    for run in runs:
        full = client.get(f"/exam/runs/{run['id']}").json()
        assert full["reason"] and "not as your accuracy" in full["note"]
    assert client.post(f"/exam/runs/{runs[0]['id']}/apply").status_code == 409
    assert client.get("/exam/runs/none").status_code == 404

    entries = "".join(p.read_text() for p in (tmp_path / "audit").glob("*.jsonl"))
    assert "exam_build" in entries and "exam_tune" in entries
    assert not any(q.text in entries for q in container.exam.store.questions(status=None))


def test_questions_can_be_added_edited_and_deleted(container, model, client):
    fill(container, 2)
    quote = made_up(0).split(". ")[0] + "."
    body = {"text": "Who was the first engineer?", "answer": quote.split()[-1].rstrip("."), "document_id": "doc000", "quote": quote}
    made = client.post("/exam/questions", json=body)
    assert made.status_code == 201 and made.json()["source"] == "user"
    where = f"/exam/questions/{made.json()['id']}"
    assert client.patch(where, json={"text": "Who led the first project?"}).json()["text"] == "Who led the first project?"
    assert client.post("/exam/questions", json={**body, "quote": "Never said."}).status_code == 409
    assert client.patch(where, json={"split": "practice"}).status_code == 422, "nobody moves a question between halves"
    assert client.delete(where).status_code == 204 and client.delete(where).status_code == 404
    assert client.patch(where, json={"dropped": True}).status_code == 404


def test_private_data_the_user_typed_is_hidden_in_responses(container, client, monkeypatch):
    fill(container, 1)
    monkeypatch.setattr(container.orchestrator, "redact_for_policy", lambda v: v.replace("Anna", "[NAME]"))
    made = client.post("/exam/questions", json={"text": "What did Anna pay for it?", "answerable": False}).json()
    assert made["text"] == "What did [NAME] pay for it?" and made["redacted"] is True


def test_settings_round_trip(container, client):
    chosen = {"check_on_change": False, "write_on_change": True}
    assert client.put("/exam/settings", json=chosen).json() == chosen
    assert client.get("/exam").json()["settings"] == chosen


def test_the_exam_is_for_admins():
    for path in ("/exam", "/exam/questions", "/exam/runs/x/apply"):
        assert _resolve_required_scope(path, "GET") == _resolve_required_scope(path, "POST") == "admin"
    assert ROUTE_TIMEOUTS["/exam"] >= 600


def _api(container, client, ids):
    assert client.delete(f"/documents/{ids[0]}").status_code == 204


def _api_all(container, client, ids):
    assert client.delete("/documents").status_code in (200, 204)


def _retention(container, client, ids):
    raw = container.config_store.read()
    raw.data_policy.document_retention_days = 1
    container.config_store.write(raw)
    container.document_store._conn.execute("UPDATE documents SET text_stored_at = ? WHERE id = ?", (1.0, ids[0]))
    container.document_store._conn.commit()
    retention.resume()
    assert retention.purge(container)


def _watcher(container, client, ids):
    from app.core.folder_watcher import FolderWatcher, FolderWatcherConfig

    container.document_store.delete(ids[0])
    FolderWatcher(container, FolderWatcherConfig())._clear_post_delete_state_sync([ids[0]])


@pytest.mark.parametrize("delete", [_api, _api_all, _retention, _watcher])
def test_every_way_of_deleting_a_document_removes_its_questions_and_quotes(container, client, delete):
    secret = "The Quimbolt archive was sealed in 1874 by the notary Pellworth."
    victim = add(container, "Sealed archive", f"{secret} Local records describe the weather that winter and the timber.")
    add(container, "Other", made_up(5))
    made = client.post("/exam/questions", json={
        "text": "Who sealed the Quimbolt archive?", "answer": "Pellworth", "document_id": victim, "quote": secret})
    assert made.status_code == 201, made.text

    def on_disk() -> bytes:
        return b"".join(p.read_bytes() for p in container.data_dir.glob("exam.db*"))

    assert b"Pellworth" in on_disk()
    delete(container, client, [victim])
    assert container.exam.store.questions(status=None) == []
    assert b"Pellworth" not in on_disk() and b"Quimbolt" not in on_disk()


def test_a_question_deleted_after_a_run_leaves_only_numbers_in_it(container, client):
    now = datetime.now(UTC).timestamp()
    container.exam.store.save_run({
        "id": "r", "kind": "tune", "status": "finished", "created_at": now, "trigger": "you", "seconds": 1.0,
        "model_calls": 0, "basis": {"machine": 1, "approved": 0, "user": 0}, "verdict": "not_proven", "reason": "No.",
        "changed_questions": [{"question_id": "gone", "before": 1.0, "after": 0.5}]})
    shown = client.get("/exam/runs/r").json()["changed_questions"]
    assert shown == [{"question_id": "gone", "text": "", "split": None, "before": 1.0, "after": 0.5}]
    assert "text" not in json.dumps(container.exam.store.run("r")["changed_questions"])
