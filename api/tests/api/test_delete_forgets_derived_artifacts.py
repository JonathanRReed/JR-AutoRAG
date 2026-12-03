"""Deleting a document forgets the graph and tree text built from it (#201).

Entity descriptions, community summaries and tree summaries are written from
document text. After a delete, by any route, none of it is served by the
artifact endpoints, and the saved graph and tree files are gone.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import audit as audit_module
from app.core import document_acl, hybrid_retrieval, persistence, providers, secrets_vault
from app.core.artifact_builder import ArtifactStatus
from app.core.audit import AuditLog
from app.core.document_acl import ACLStore
from app.core.documents import Document
from app.core.graph_rag import Community, Entity, EntityType, GraphRAG, Relationship
from app.core.hierarchy import HierarchyBuilder
from app.core.paths import set_active_data_dir
from app.main import app
from app.routers import audit_trail
from app.schemas.config import AppConfig
from app.services import ServiceContainer, get_container

GONE_MARKER = "GONE-MARKER-7731"
KEPT_MARKER = "KEPT-MARKER-4410"
DAY = 86400.0
ROUTES = ["one", "all", "demo", "retention"]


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
    log = AuditLog(log_dir=tmp_path / "audit")
    monkeypatch.setattr(audit_trail, "get_audit_log", lambda: log)
    monkeypatch.setattr(audit_module, "get_audit_log", lambda: log)
    container = ServiceContainer(base_path=tmp_path / "data")
    # A reset removes the files in the builder's directory; it must be this test's.
    assert tmp_path in container.orchestrator._artifact_builder._persist_path.parents
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield TestClient(app), container
    finally:
        app.dependency_overrides.pop(get_container, None)
        set_active_data_dir(None)


def _ingest(client: TestClient, title: str, text: str) -> str:
    resp = client.post("/documents/text", json={"title": title, "text": text, "sync": True})
    assert resp.status_code == 200, resp.text
    return resp.json()["document_id"]


def _derive(container: ServiceContainer) -> None:
    """Build graph and tree text from every stored document, as a graph or tree build would.

    The orchestrator and the artifact builder both hold a copy, and the
    builder's files are on disk.
    """
    orchestrator = container.orchestrator
    retriever = container.retrieval_engine
    records = retriever.get_chunk_records()
    orchestrator._chunk_records = records
    orchestrator._artifact_source_digests = dict(retriever._indexed_source_hashes)

    texts = {doc.id: doc.text for doc in container.document_store.list()}
    graph = GraphRAG()
    for doc_id, chunk in records:
        chunk_id = f"{doc_id}-{chunk.index}"
        graph.chunk_documents[chunk_id] = doc_id
        name = f"entity {chunk_id}"
        graph.entities[name] = Entity(
            name=name, type=EntityType.CONCEPT, description=texts[doc_id][:200], mentions=[chunk_id],
        )
        graph.relationships.append(Relationship(
            source=name, target=name, relation="mentions", chunk_ids=[chunk_id], description=texts[doc_id][:200],
        ))
        graph.communities.append(Community(id=len(graph.communities), entities=[name], summary=texts[doc_id][:200]))
    trees = {
        doc.id: HierarchyBuilder().build(doc.text, document_id=doc.id, title=doc.title)
        for doc in container.document_store.list()
    }
    orchestrator._graph_rag = graph
    orchestrator._graph_ready = True
    orchestrator._document_trees = trees
    orchestrator._hierarchy_ready = True

    builder = orchestrator._artifact_builder
    builder._graph = graph
    builder._trees = dict(trees)
    builder.set_status("graph_rag", ArtifactStatus.READY, "v1")
    builder.set_status("raptor", ArtifactStatus.READY, "v1")
    (builder._persist_path / "graph_v1.json").write_text(json.dumps(graph.to_dict()))
    (builder._persist_path / "hierarchy_v1.json").write_text(json.dumps({doc_id: {} for doc_id in trees}))


def _served(client: TestClient) -> tuple[dict, dict]:
    graph = client.get("/api/artifacts/graph")
    raptor = client.get("/api/artifacts/raptor")
    assert graph.status_code == 200, graph.text
    assert raptor.status_code == 200, raptor.text
    return graph.json(), raptor.json()


def _artifact_files(container: ServiceContainer) -> list[str]:
    directory = container.orchestrator._artifact_builder._persist_path
    return sorted(path.name for path in directory.glob("*.json"))


@pytest.mark.parametrize("route", ["one", "all", "demo"])
def test_a_graph_file_that_cannot_be_removed_does_not_stop_the_rest_of_the_cleanup(env, monkeypatch, route) -> None:
    """The row is gone, so cached answers and stored turns that quote it must go too."""
    client, container = env
    _setup(client, container, route)
    builder = container.orchestrator._artifact_builder
    reset = builder.reset
    done: list[str] = []

    def reset_then_fail() -> None:
        reset()
        raise OSError("graph file is read-only")

    def note(name, original):
        def run(*args, **kwargs):
            done.append(name)
            return original(*args, **kwargs)
        return run

    monkeypatch.setattr(builder, "reset", reset_then_fail)
    monkeypatch.setattr(container.memory, "clear_all", note("turns", container.memory.clear_all))
    disk_cache = persistence.get_disk_query_cache()
    monkeypatch.setattr(disk_cache, "clear", note("cache", disk_cache.clear))
    monkeypatch.setattr(
        container.ingest, "remove_document_artifacts", note("files", container.ingest.remove_document_artifacts),
    )
    with pytest.raises(OSError):
        _delete(client, container, route)

    assert {"turns", "cache", "files"} <= set(done)
    assert done.index("turns") < done.index("files")


@pytest.mark.parametrize("route", ROUTES)
def test_derived_text_is_forgotten_before_any_other_cleanup_runs(env, monkeypatch, route) -> None:
    """A build that began before the delete must be stopped before slow cleanup starts.

    The ACL removal (the cache clearing, for the retention purge) is the first
    cleanup step after the row is gone. By the time it runs, the builder's
    generation has moved and nothing derived is held or on disk.
    """
    client, container = env
    _setup(client, container, route)
    orchestrator = container.orchestrator
    builder = orchestrator._artifact_builder
    generation_before = builder.generation
    seen: list[dict] = []

    def spy(original):
        def run(*args, **kwargs):
            seen.append({
                "generation_moved": builder.generation > generation_before,
                "graph": orchestrator._graph_rag,
                "trees": dict(orchestrator._document_trees),
                "chunks": list(orchestrator._chunk_records),
                "builder_graph": builder.get_graph(),
                "files": [n for n in _artifact_files(container) if n.startswith(("graph_", "hierarchy_"))],
            })
            return original(*args, **kwargs)
        return run

    if route == "retention":
        monkeypatch.setattr(container.memory, "clear_all", spy(container.memory.clear_all))
    else:
        store = document_acl._acl_store
        monkeypatch.setattr(store, "delete", spy(store.delete))
        monkeypatch.setattr(store, "clear", spy(store.clear))
    _delete(client, container, route)

    assert seen, "fixture: the first cleanup step ran"
    assert seen[0] == {
        "generation_moved": True, "graph": None, "trees": {}, "chunks": [], "builder_graph": None, "files": [],
    }


def _setup(client: TestClient, container: ServiceContainer, route: str) -> str:
    """Store the document to delete and one to keep, derive text from both, and return the marker."""
    _ingest(client, "Kept memo", f"{KEPT_MARKER} The kept memo covers the reading room hours.")
    if route == "demo":
        assert client.post("/onboarding/demo/seed").status_code == 200
        demo = [doc for doc in container.document_store.list() if doc.metadata.get("demo_corpus") == "true"]
        assert demo
        # A demo document's own opening line is its marker.
        marker = demo[0].text.strip().splitlines()[0][:40]
    else:
        gone = _ingest(client, "Gone memo", f"{GONE_MARKER} The gone memo covers the archive keys.")
        if route == "retention":
            store = container.document_store
            store._conn.execute(
                "UPDATE documents SET text_stored_at = ? WHERE id = ?", (time.time() - 40 * DAY, gone),
            )
            store._conn.commit()
            raw = container.config_store.read().model_dump(mode="json")
            raw["data_policy"].update(retention_enforcement="enforce", document_retention_days=30)
            container.config_store.write(AppConfig.model_validate(raw))
        marker = GONE_MARKER
    _derive(container)
    graph, raptor = _served(client)
    assert marker in json.dumps(graph) and marker in json.dumps(raptor), "fixture: the derived text is served"
    assert any(name.startswith("graph_") for name in _artifact_files(container))
    return marker


def _delete(client: TestClient, container: ServiceContainer, route: str) -> None:
    if route == "one":
        doc = next(doc for doc in container.document_store.list() if doc.title == "Gone memo")
        assert client.delete(f"/documents/{doc.id}").status_code == 204
    elif route == "all":
        assert client.delete("/documents").status_code == 204
    elif route == "demo":
        assert client.delete("/onboarding/demo").status_code == 200
    else:
        from app.core import retention

        result = retention.purge(container)
        assert result["documents_deleted"] == 1


@pytest.mark.parametrize("route", ROUTES)
def test_a_delete_forgets_graph_and_tree_text_built_from_the_document(env, route) -> None:
    client, container = env
    marker = _setup(client, container, route)

    _delete(client, container, route)

    graph, raptor = _served(client)
    assert marker not in json.dumps(graph)
    assert marker not in json.dumps(raptor)
    assert [name for name in _artifact_files(container) if name.startswith(("graph_", "hierarchy_"))] == []
    builder = container.orchestrator._artifact_builder
    assert builder.get_graph() is None and builder.get_trees() == {}


@pytest.mark.parametrize("route", ["one", "demo", "retention"])
def test_trees_for_the_documents_that_remain_are_still_served(env, route) -> None:
    client, container = env
    _setup(client, container, route)

    _delete(client, container, route)

    _, raptor = _served(client)
    assert KEPT_MARKER in json.dumps(raptor)
    # The status the console reads agrees: the trees the rebuild brought back are ready.
    assert container.orchestrator._artifact_builder.progress.raptor.status == ArtifactStatus.READY


@pytest.mark.parametrize("route", ROUTES)
def test_a_failed_index_rebuild_still_forgets_the_derived_text(env, monkeypatch, route) -> None:
    client, container = env
    marker = _setup(client, container, route)

    def fail(*args, **kwargs) -> None:
        raise RuntimeError("index build failed")

    monkeypatch.setattr(container.retrieval_engine, "build", fail)
    with pytest.raises(RuntimeError):
        _delete(client, container, route)

    graph, raptor = _served(client)
    assert marker not in json.dumps(graph)
    assert marker not in json.dumps(raptor)
    assert [name for name in _artifact_files(container) if name.startswith(("graph_", "hierarchy_"))] == []
    orchestrator = container.orchestrator
    assert orchestrator._graph_rag is None
    assert orchestrator._document_trees == {}
    assert orchestrator._chunk_records == []


@pytest.mark.parametrize("route", ["one", "all", "demo"])
def test_a_failed_acl_removal_still_forgets_the_derived_text(env, monkeypatch, route) -> None:
    """The row is deleted before its ACL. If the ACL cannot be removed, the cleanup still runs."""
    client, container = env
    marker = _setup(client, container, route)

    def fail(*args, **kwargs) -> None:
        raise OSError("acl file is read-only")

    monkeypatch.setattr(document_acl._acl_store, "delete", fail)
    monkeypatch.setattr(document_acl._acl_store, "clear", fail)
    with pytest.raises(OSError):
        _delete(client, container, route)

    graph, raptor = _served(client)
    assert marker not in json.dumps(graph)
    assert marker not in json.dumps(raptor)
    assert [name for name in _artifact_files(container) if name.startswith(("graph_", "hierarchy_"))] == []
    assert marker not in json.dumps([str(chunk) for _, chunk in container.retrieval_engine.get_chunk_records()])


def test_text_replaced_by_a_new_ingest_is_not_served(env) -> None:
    """The endpoints check each document's text at read time; nothing was deleted here."""
    client, container = env
    _setup(client, container, "one")
    gone = next(doc for doc in container.document_store.list() if doc.title == "Gone memo")

    container.document_store.upsert(
        Document(id=gone.id, title="Gone memo", text="New text about the archive keys.", metadata={}),
    )

    graph, raptor = _served(client)
    assert GONE_MARKER not in json.dumps(graph)
    assert graph.get("stale") is True
    assert GONE_MARKER not in json.dumps(raptor)
    assert KEPT_MARKER in json.dumps(raptor)
    # The stale graph is dropped, not kept for the next read.
    assert container.orchestrator._graph_rag is None
