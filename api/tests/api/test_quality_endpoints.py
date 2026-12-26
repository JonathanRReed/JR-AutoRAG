from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.core.config_store import ConfigStore
from app.core.documents import DocumentStore
from app.core.experiments import ExperimentRunStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.schemas.experiments import ExperimentConfig, ExperimentRun
from app.core.auth import APIKeyAuth
from app.core.ingest import IngestPipeline
from app.core.security_middleware import _resolve_required_scope
from app.main import app
from app.routers.config import quality_recommendations
from app.services import get_container


class FakeContainer:
    def __init__(self, tmp_path: Path) -> None:
        self.config_store = ConfigStore(tmp_path / "config.json")
        self.document_store = DocumentStore(tmp_path / "documents.db")
        self.applied = False

    def apply_config(self, _cfg, persist):
        self.applied = True
        return persist()


class FakeRetrieval:
    def __init__(self) -> None:
        self.indexed = False

    def has_vectors(self, _doc_id) -> bool:
        return True

    def index_documents(self, _docs, vectors=True) -> None:
        self.indexed = True


def test_quality_endpoints_without_retrieval_startup(tmp_path: Path) -> None:
    container = FakeContainer(tmp_path)
    doc = container.document_store.add(
        title="Quality Notes",
        text="# Quality\n\nThis corpus tests structured parsing.",
        metadata={
            "parser_provider": "native",
            "parser_engine": "test",
            "parser_confidence": "0.92",
            "processing_status": "ready",
        },
    )

    def override_container() -> FakeContainer:
        return container

    app.dependency_overrides[get_container] = override_container
    try:
        client = TestClient(app)

        preview = client.get(f"/documents/{doc.id}/preview")
        assert preview.status_code == 200
        preview_data = preview.json()
        assert preview_data["document_id"] == doc.id
        assert preview_data["block_count"] >= 1

        recommendations = client.get("/config/recommendations")
        assert recommendations.status_code == 200
        assert recommendations.json()["document_count"] == 1

        experiment = client.post("/experiments", json={"name": "Quality Matrix"})
        assert experiment.status_code == 422
        legacy = legacy_run("anonymous")
        ExperimentRunStore(tmp_path / "experiments.json").save(legacy)
        promoted = client.post(f"/experiments/{legacy.id}/promote")
        assert promoted.status_code == 409
        assert container.applied is False
    finally:
        app.dependency_overrides.clear()


def test_experiments_endpoints_require_admin_scope() -> None:
    auth = APIKeyAuth(enabled=True)
    read_key, _ = auth.generate_key("reader", scopes=["read"])
    admin_key, _ = auth.generate_key("admin", scopes=["admin"])

    assert _resolve_required_scope("/experiments", "GET") == "admin"
    assert _resolve_required_scope("/experiments", "POST") == "admin"
    assert _resolve_required_scope("/experiments/run-1", "GET") == "admin"
    assert _resolve_required_scope("/experiments/run-1/promote", "POST") == "admin"
    assert auth.verify(read_key, required_scope=_resolve_required_scope("/experiments/run-1/promote", "POST")) is False
    assert auth.verify(admin_key, required_scope=_resolve_required_scope("/experiments/run-1/promote", "POST")) is True


def test_binary_parser_fallback_does_not_replace_extracted_pdf_text(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "documents.db")
    retrieval = FakeRetrieval()
    pipeline = IngestPipeline(store, retrieval, data_dir=tmp_path)

    result = pipeline.ingest_file(
        title="Broken PDF",
        content=b"%PDF-1.4\nnot a valid body",
        metadata={"filename": "broken.pdf", "content_type": "application/pdf"},
        sync=True,
    )

    doc = store.get(result.document_id)
    assert doc is not None
    assert "PDF extraction failed" in doc.text
    assert "%PDF-1.4" not in doc.text
    assert doc.metadata["parser_engine"] in {"none", "pypdf", "pdftotext"}


def test_recommendations_filter_documents_by_acl(monkeypatch, tmp_path: Path) -> None:
    container = FakeContainer(tmp_path)
    visible = container.document_store.add("Visible", "text", {"parser_provider": "native"})
    hidden = container.document_store.add("Hidden", "text", {"parser_provider": "docling"})

    class FakeAuth:
        def require_auth(self) -> bool:
            return True

    class FakeEnforcer:
        def check_access(self, document_id: str, _user_id: str, _action: str):
            return document_id == visible.id, "test"

    monkeypatch.setattr("app.routers.config.get_auth", lambda: FakeAuth())
    monkeypatch.setattr("app.routers.config.get_acl_enforcer", lambda default_public=True: FakeEnforcer())

    request = SimpleNamespace(state=SimpleNamespace(scopes=["read"], user_id="user-a"))
    payload = quality_recommendations(request=request, container=container)

    assert payload["document_count"] == 1
    assert payload["parser_counts"] == {"native": 1}
    assert hidden.id != visible.id


def test_experiment_runs_are_owner_scoped(tmp_path: Path) -> None:
    store = ExperimentRunStore(tmp_path / "experiments.json")
    run = store.save(legacy_run("owner-a"))

    assert store.get(str(run["id"]), owner_id="owner-a") is not None
    assert store.get(str(run["id"]), owner_id="owner-b") is None
    assert store.list(owner_id="owner-b") == []


def legacy_run(owner):
    return ExperimentRun(id="old", owner_id=owner, status="completed", created_at="2026-01-01",
                         winning_preset="ultra_accurate", config=ExperimentConfig())


def examples(first, second):
    return {"examples": [
        {"question": "Orion invoice", "document_id": first},
        {"question": "Pluto receipt", "document_id": second},
        {"question": "Orion subscription", "document_id": first, "validation": True},
        {"question": "Pluto renewal", "document_id": second, "validation": True},
    ]}


def test_measured_search_tie_uses_real_index_and_never_promotes(tmp_path):
    container = FakeContainer(tmp_path)
    first = container.document_store.add(title="A", text="Orion invoice subscription.")
    second = container.document_store.add(title="B", text="Pluto receipt renewal.")
    engine = HybridRetrievalEngine(container.document_store, HybridConfig(
        embedding_model="", use_reranking=False), persist_path=None)
    engine.build()
    container.retrieval_engine = engine
    container.gatherer = Gatherer(engine)
    app.dependency_overrides[get_container] = lambda: container
    try:
        client = TestClient(app)
        cases = examples(first.id, second.id)
        response = client.post("/experiments", json=cases)
        assert response.status_code == 200, response.text
        run = response.json()
        assert len(run["trials"]) == 2
        assert run["trials"][0]["validation_ranks"] == [1, 1]
        assert run["trials"][1]["validation_ranks"] == []
        assert run["eligible"] is False
        assert "Orion invoice" not in (tmp_path / "experiments.json").read_text()
        assert client.post(f"/experiments/{run['id']}/promote").status_code == 409
        cases["examples"][2]["question"] = "  ORION   invoice? "
        assert client.post("/experiments", json=cases).status_code == 422
        assert not container.applied
    finally:
        app.dependency_overrides.clear()


def test_promotion_and_rollback_are_bound_to_measured_run(tmp_path, monkeypatch):
    container = FakeContainer(tmp_path)
    first = container.document_store.add(title="A", text="Orion")
    second = container.document_store.add(title="B", text="Pluto")
    calls = []

    async def gather(query, top_k, routing_params):
        assert top_k == 5
        calls.append(query)
        correct = first if "Orion" in query else second
        other = second if correct == first else first
        order = [correct, other] if routing_params["fusion_mode"] == "cc_dbsf" else [other, correct]
        return SimpleNamespace(chunks=[SimpleNamespace(doc_id=doc.id) for doc in order])

    container.retrieval_engine = SimpleNamespace(model_status=lambda: {"dense_enabled": True})
    container.gatherer = SimpleNamespace(gather=gather)
    app.dependency_overrides[get_container] = lambda: container
    try:
        client = TestClient(app)
        original = container.config_store.read()
        cases = examples(first.id, second.id)
        run = client.post("/experiments", json=cases).json()
        assert run["eligible"] and len(run["trials"]) == 6
        assert calls.count("Orion subscription") == 2
        assert calls.count("Orion invoice") == 6
        assert container.config_store.read() == original
        container.document_store.add(title="Third", text="New evidence")
        assert client.post(f"/experiments/{run['id']}/promote").status_code == 409
        run = client.post("/experiments", json=cases).json()
        url = f"/experiments/{run['id']}"
        with monkeypatch.context() as patch:
            patch.setattr(ExperimentRunStore, "mark_applied", lambda *_: None)
            assert client.post(url + "/promote").status_code == 409
            assert container.config_store.read() == original
        assert client.post(url + "/promote").status_code == 200
        expected = original.model_copy(deep=True)
        expected.retrieval.fusion_mode = "cc_dbsf"
        assert container.config_store.read() == expected
        assert client.post(url + "/promote").status_code == 409
        assert client.post(url + "/rollback").status_code == 200
        assert container.config_store.read() == original
        assert client.post(url + "/rollback").status_code == 409
    finally:
        app.dependency_overrides.clear()


def test_ranking_gate_rejects_ties_and_hidden_regressions():
    from app.core.experiments import improves

    assert improves([None, 2], [4, 2])
    assert not improves([1, None], [1, None])
    assert not improves([2, 3], [1, 4])
    assert not improves([2, 3], [1, None])
    assert not improves([], [])
