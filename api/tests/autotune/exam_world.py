"""A real service container over made-up documents, and a stand-in for the local model."""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core import audit as audit_module
from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.audit import AuditLog
from app.core.document_acl import ACLStore
from app.core.paths import set_active_data_dir
from app.main import app
from app.routers import audit_trail
from app.schemas.config import AppConfig
from app.services import ServiceContainer, get_container

_START = "Var Tol Kes Mur Bel Dro Fen Gri Hal Jor Lin Nev Ost Pra Quen Ros Sil Tam Ulm Wex".split()
_END = "holt mere dale wick stad burg ford ness fjord haven".split()
_THINGS = "bridge mill library lighthouse theatre tunnel chapel harbour".split()
_PEOPLE = "Almeida Brandt Castellan Dvorak Eriksen Farkas Grimaldi Haugen Ibsen Jankowski".split()
_FACT = re.compile(r"The (\w+ \w+) was completed in (\d{4}) by the engineer (\w+)\.")
_NOTES = (
    "Local records describe the weather that winter, the price of timber and the long wait for permits.",
    "Visitors still remark on the carved stonework, the narrow stairs and the smell of the river below.",
    "The council kept careful minutes, although several pages were lost when the archive cellar flooded.",
    "Repairs in later decades replaced the iron fittings but left the original foundations undisturbed.",
)


def made_up(number: int, facts: int = 3) -> str:
    """One document. Every fact in the collection has its own name, so nothing answers a question twice."""
    rng = random.Random(number)
    paragraphs = []
    for i in range(facts):
        serial = number * facts + i
        name = _START[serial % 20] + _END[serial // 20 % 10] + ("en" if serial >= 200 else "")
        paragraphs.append(
            f"The {name} {rng.choice(_THINGS)} was completed in {1800 + serial % 200} by the engineer "
            f"{rng.choice(_PEOPLE)}. {' '.join(rng.sample(_NOTES, 3))}"
        )
    return "\n\n".join(paragraphs)


class FakeModel:
    """Does what a careful small model would, by reading the same prompt."""

    default_model = "fake"

    def __init__(self) -> None:
        self.prompts: list[list[dict[str, str]]] = []

    async def chat(self, messages: list[dict[str, str]], **options: Any) -> str:
        self.prompts.append(messages)
        fields = set(options["format"]["properties"])
        return json.dumps(self.reply(fields, messages[-1]["content"]))

    def reply(self, fields: set[str], prompt: str) -> dict[str, Any]:
        facts = {name: (year, person, m.group()) for m in _FACT.finditer(prompt) for name, year, person in [m.groups()]}
        if "natural" in fields:
            if not facts:
                return {}
            name, (_, person, sentence) = next(iter(facts.items()))
            return {
                "quote": sentence, "answer": person,
                "natural": f"Which engineer completed the {name}?",
                "reworded": f"Who was in charge of building the {name}?",
                "keyword": f"{name} engineer",
                "missing": f"What did the {name} cost to paint?",
            }
        if fields == {"answer"}:
            return {"answer": "NOT FOUND"}
        if "found" in fields:
            question = prompt.split("Question: ")[-1].split("\n")[0]
            bodies = re.split(r"SOURCE \[\d+\][^\n]*\n", prompt)[1:]
            return {"found": [{"passage": n, "answer": m.group(3)} for n, body in enumerate(bodies, 1)
                              for m in _FACT.finditer(body) if m.group(1) in question]}
        if "answers" in fields:
            asked = re.findall(r"^\d+\. (.+)$", prompt.split("Questions:\n")[1], re.M)
            return {"answers": [
                next((f[1] for name, f in facts.items() if name in q and "cost" not in q), "NOT FOUND") for q in asked
            ]}
        if "supports" in fields:
            question = prompt.split("Question: ")[-1].split("\n")[0]
            bodies = re.split(r"SOURCE \[\d+\][^\n]*\n", prompt)[1:]
            return {"supports": [
                {"passage": n, "quote": m.group()}
                for n, body in enumerate(bodies, 1) for m in _FACT.finditer(body)
                if m.group(1) in question and "cost" not in question
            ]}
        return {}


class _Vault:
    def set(self, key: str, value: str) -> None: ...

    def get(self, key: str) -> str | None:
        return None


@pytest.fixture()
def container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ServiceContainer]:
    monkeypatch.chdir(tmp_path)

    async def none_found() -> list[object]:
        return []

    monkeypatch.setattr(providers, "discover_local_providers", none_found)
    monkeypatch.setattr(hybrid_retrieval, "_get_sentence_transformer", lambda: None)
    monkeypatch.setattr(hybrid_retrieval, "_get_cross_encoder", lambda: None)
    monkeypatch.setattr(secrets_vault, "get_secrets_vault", lambda: _Vault())
    monkeypatch.setattr(document_acl, "_acl_store", ACLStore(tmp_path / "document_acls.json"))
    monkeypatch.setattr(document_acl, "_acl_enforcer", None)
    monkeypatch.setattr(persistence, "_disk_query_cache", persistence.DiskQueryCache(
        persistence.QueryCacheConfig(db_path=tmp_path / "query_cache.db")))
    log = AuditLog(log_dir=tmp_path / "audit")
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: log)
    monkeypatch.setattr(audit_module, "get_audit_log", lambda: log)
    world = ServiceContainer(base_path=tmp_path / "data")
    try:
        yield world
    finally:
        world.exam.close()
        set_active_data_dir(None)


@pytest.fixture()
def model(container: ServiceContainer, monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """The configured local model, played by ``FakeModel``."""
    fake = FakeModel()
    use_provider(container, "http://localhost:11434")
    monkeypatch.setattr(container.orchestrator, "build_provider", lambda config: fake)
    return fake


def use_provider(container: ServiceContainer, url: str, profile: str = "local_only") -> None:
    raw = container.config_store.read().model_dump(mode="json")
    raw["deployment_profile"] = profile
    raw["provider"] = {"name": "ollama", "base_url": url, "generator_model": "fake"}
    container.config_store.write(AppConfig.model_validate(raw))


@pytest.fixture()
def client(container: ServiceContainer) -> Iterator[TestClient]:
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_container, None)


def add(container: ServiceContainer, title: str, text: str) -> str:
    document_id = container.ingest.ingest_text(title, text).document_id
    until = time.monotonic() + 30
    # Indexing and reading run in the background, one after the other. The exam uses a document once both are done.
    while (status := container.document_store.get(document_id).metadata["processing_status"]) != "ready":
        assert status != "error" and time.monotonic() < until, f"{title} is still {status}"
        time.sleep(0.005)
    return document_id


def fill(container: ServiceContainer, documents: int, facts: int = 3) -> list[str]:
    from app.core.documents import Document

    ids = []
    for n in range(documents):
        doc = Document(id=f"doc{n:03d}", title=f"Record {n}", text=made_up(n, facts), metadata={})
        container.document_store.upsert(doc)
        ids.append(doc.id)
    container.retrieval_engine.build()
    return ids


def wait(job: Any, seconds: float = 60) -> Any:
    """Wait for a job to end, however it ends, but never for longer than ``seconds``."""
    until = time.monotonic() + seconds
    while job.running and time.monotonic() < until:
        time.sleep(0.01)
    assert not job.running, f"still at: {job.stage}"
    return job


def finish(job: Any, seconds: float = 60) -> Any:
    """Wait for a job and insist that it ended well."""
    wait(job, seconds)
    assert job.status == "finished", job.message
    return job
