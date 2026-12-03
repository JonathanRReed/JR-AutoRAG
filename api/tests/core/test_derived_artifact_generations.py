"""A graph or tree build publishes only into the corpus its input came from (#201).

A delete forgets everything derived from documents and moves a generation
counter. A build that took its input before that discards its result, stops
sending text to the model, and leaves the status alone.
"""

from __future__ import annotations

import asyncio

import pytest

from app.core.artifact_builder import ArtifactBuilder, ArtifactStatus
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import Document, DocumentStore
from app.core.gatherer import EvidenceChunk, Gatherer
from app.core.graph_rag import Community, Entity, EntityType, GraphRAG
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.planner import Planner
from app.core.providers import ProviderFactory
from app.core.telemetry import TelemetryStore
from app.schemas.config import AppConfig, RetrievalDefaults

MARKER = "SNAPSHOT-MARKER-3390"
DOCS = [
    ("lending", "Lending rules",
     f"{MARKER} Book renewal is allowed twice per loan. The lending desk handles book renewal requests."),
    # Enough documents that more chunks wait than the graph build runs at once.
    *[
        (f"desk-{n}", f"Desk note {n}", f"The lending desk opens at {n}. Book renewal slips go to desk {n}.")
        for n in range(7)
    ],
]
EXTRACTION = (
    '{"entities": ['
    '{"name": "Lending desk", "type": "ORGANIZATION", "description": "Handles renewals"},'
    '{"name": "Book renewal", "type": "CONCEPT", "description": "Extends a loan"}],'
    ' "relationships": [{"source": "Lending desk", "target": "Book renewal", "relation": "handles"}]}'
)


class GatedProvider:
    """Records every message list; graph calls wait until the gate opens."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []
        self.started = asyncio.Event()
        self.gate = asyncio.Event()

    async def chat(self, messages, **kwargs):
        messages = [dict(m) for m in messages]
        self.calls.append(messages)
        system = str(messages[0].get("content", "")) if messages else ""
        self.started.set()
        await self.gate.wait()
        if "knowledge graph extractor" in system:
            return EXTRACTION
        return "The lending desk handles book renewals."


def build_orchestrator(tmp_path, monkeypatch, **retrieval_overrides) -> Orchestrator:
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)
    store = DocumentStore(tmp_path / "documents.db")
    for doc_id, title, text in DOCS:
        store.upsert(Document(id=doc_id, title=title, text=text, metadata={}))
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, chunk_size=12, chunk_overlap=0, rerank_top_k=10,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    settings = dict(
        embedding_model="", use_reranking=False, dense_k=6, sparse_k=6,
        rerank_pool=10, top_n=6, planner_mode="simple", multi_resolution=False,
        enforce_evidence_contract=False, flare_generation=False,
    )
    settings.update(retrieval_overrides)
    config = AppConfig(retrieval=RetrievalDefaults(**settings))
    orchestrator = Orchestrator(Planner(config), engine, Gatherer(engine),
                                ProviderFactory(), TelemetryStore(tmp_path / "traces.json"))
    # Never the shared builder: a reset removes the files in its directory.
    orchestrator._artifact_builder = ArtifactBuilder(persist_path=tmp_path / "artifacts")
    orchestrator.rebuild(config)
    return orchestrator


async def _settle() -> None:
    """Wait for every task the test started, including the builder's own."""
    current = asyncio.current_task()
    while True:
        pending = [task for task in asyncio.all_tasks() if task is not current and not task.done()]
        if not pending:
            return
        await asyncio.gather(*pending, return_exceptions=True)


def _sent(provider: GatedProvider) -> str:
    return " ".join(str(m.get("content", "")) for call in provider.calls for m in call)


def _assert_nothing_published(orchestrator: Orchestrator) -> None:
    builder = orchestrator._artifact_builder
    assert builder.get_graph() is None
    assert builder.get_trees() == {}
    assert builder._graph is None and builder._trees == {}
    assert list(builder._persist_path.glob("*.json")) == []
    # A superseded build leaves the status where the reset put it.
    assert builder.progress.graph_rag.status == ArtifactStatus.NOT_BUILT
    assert builder.progress.raptor.status == ArtifactStatus.NOT_BUILT
    assert orchestrator.get_graph_data()["entities"] == []
    assert orchestrator.get_raptor_data() == {"trees": {}}


@pytest.mark.asyncio
async def test_a_background_build_overtaken_by_a_delete_does_not_publish_or_keep_calling_the_model(
    tmp_path, monkeypatch,
):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    provider = GatedProvider()
    orchestrator._provider = provider
    assert len(orchestrator._chunk_records) > 6, "fixture: more chunks than calls run at once"

    assert orchestrator.trigger_artifact_build(force=True)["status"] == "triggered"
    await asyncio.wait_for(provider.started.wait(), 5)
    assert MARKER in _sent(provider), "fixture: the deleted text was on its way to the model"
    # A delete runs in a worker thread.
    await asyncio.to_thread(orchestrator.forget_derived_artifacts)
    calls_at_delete = len(provider.calls)

    provider.gate.set()
    await _settle()

    assert len(provider.calls) == calls_at_delete
    _assert_nothing_published(orchestrator)


@pytest.mark.asyncio
async def test_a_delete_between_the_snapshot_and_the_build_task_starting_is_honoured(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    provider = GatedProvider()
    provider.gate.set()
    orchestrator._provider = provider

    # The chunks are snapshotted here; the build task has not run yet.
    assert orchestrator.trigger_artifact_build(force=True)["status"] == "triggered"
    orchestrator.forget_derived_artifacts()
    await _settle()

    assert provider.calls == []
    _assert_nothing_published(orchestrator)


@pytest.mark.asyncio
async def test_an_in_request_graph_build_overtaken_by_a_delete_is_not_kept(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch, graph=True)
    provider = GatedProvider()
    orchestrator._provider = provider

    build = asyncio.create_task(orchestrator._ensure_graph_context(force=True))
    await asyncio.wait_for(provider.started.wait(), 5)
    await asyncio.to_thread(orchestrator.forget_derived_artifacts)
    calls_at_delete = len(provider.calls)
    provider.gate.set()
    await build

    assert orchestrator._graph_rag is None
    assert orchestrator._graph_ready is False
    assert len(provider.calls) == calls_at_delete


@pytest.mark.asyncio
async def test_an_in_request_tree_build_overtaken_by_a_delete_is_not_kept(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch, raptor=True)
    orchestrator._document_trees = {}
    orchestrator._hierarchy_ready = False
    real_build = orchestrator._hierarchy_builder.build
    deleted: list[bool] = []

    def build_then_delete(*args, **kwargs):
        tree = real_build(*args, **kwargs)
        if not deleted:
            # The delete lands from another thread while the trees are built.
            orchestrator.forget_derived_artifacts()
            deleted.append(True)
        return tree

    monkeypatch.setattr(orchestrator._hierarchy_builder, "build", build_then_delete)
    await orchestrator._ensure_hierarchy_context(force=True)

    assert deleted
    assert orchestrator._document_trees == {}
    assert orchestrator._hierarchy_ready is False


@pytest.mark.asyncio
async def test_a_tree_build_that_fails_after_a_reset_does_not_report_failed(tmp_path, monkeypatch):
    builder = ArtifactBuilder(persist_path=tmp_path / "artifacts")
    generation = builder.generation
    chunk = EvidenceChunk(id="lending-0", title="t", snippet="Book renewal rules.", score=1.0, doc_id="lending")

    def reset_then_fail(*args, **kwargs):
        builder.reset()
        raise RuntimeError("tree build failed")

    monkeypatch.setattr("app.core.hierarchy.HierarchyBuilder.build", reset_then_fail)
    await builder._build_hierarchy_async([chunk], None, "v1", generation)

    assert builder.progress.raptor.status == ArtifactStatus.NOT_BUILT
    assert builder.progress.raptor.error is None


@pytest.mark.asyncio
async def test_a_retry_does_not_send_the_chunk_again_after_a_delete():
    """Extraction retries a reply it cannot parse. A delete in between ends the retries."""
    calls: list[list[dict]] = []
    current = {"value": True}

    class Provider:
        async def chat(self, messages, **kwargs):
            calls.append(messages)
            current["value"] = False  # the delete lands while this call is out
            return "not json"

    entities, relationships = await GraphRAG().extract_knowledge_from_chunk(
        f"{MARKER} text", "doc-0", Provider(), should_continue=lambda: current["value"],
    )

    assert len(calls) == 1
    assert entities == [] and relationships == []


def _graph(chunk_documents: dict[str, str], mentions: list[str]) -> GraphRAG:
    graph = GraphRAG()
    graph.chunk_documents = dict(chunk_documents)
    graph.entities["renewal"] = Entity(
        name="renewal", type=EntityType.CONCEPT, description=f"{MARKER} renewal", mentions=mentions,
    )
    graph.communities.append(Community(id=0, entities=["renewal"], summary=f"{MARKER} summary"))
    return graph


@pytest.mark.parametrize(
    "chunk_documents, mentions",
    [
        ({}, ["lending-0"]),  # no chunk table at all
        ({"lending-0": "lending"}, ["lending-0", "unknown-9"]),  # one mention not in the table
        ({"lending-0": "lending"}, []),  # an entity with no mention
        ({"lending-0": "removed"}, ["lending-0"]),  # a document with no recorded digest
    ],
)
def test_the_graph_endpoint_fails_closed_without_provenance(tmp_path, monkeypatch, chunk_documents, mentions):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    orchestrator._graph_rag = _graph(chunk_documents, mentions)
    orchestrator._graph_ready = True

    data = orchestrator.get_graph_data()

    assert MARKER not in str(data)
    assert data["stale"] is True
    assert orchestrator._graph_rag is None


def test_the_graph_endpoint_serves_a_graph_whose_documents_are_current(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    orchestrator._graph_rag = _graph({"lending-0": "lending"}, ["lending-0"])

    data = orchestrator.get_graph_data()

    assert MARKER in str(data)
    assert "stale" not in data


@pytest.mark.parametrize("text_replaced", [False, True])
def test_a_graph_kept_across_a_config_change_is_dropped_if_its_document_changed(
    tmp_path, monkeypatch, text_replaced,
):
    """A config change refreshes the recorded digests. A graph kept across it is checked first."""
    orchestrator = build_orchestrator(tmp_path, monkeypatch, graph=True)
    orchestrator._graph_rag = _graph({"lending-0": "lending"}, ["lending-0"])
    orchestrator._graph_ready = True
    # The background builder holds a graph and a tree from the same text.
    builder = orchestrator._artifact_builder
    builder._graph = _graph({"lending-0": "lending"}, ["lending-0"])
    builder.set_status("graph_rag", ArtifactStatus.READY, "v1")
    builder._trees = {"lending": orchestrator._hierarchy_builder.build(MARKER, document_id="lending")}
    builder.set_status("raptor", ArtifactStatus.READY, "v1")
    engine = orchestrator._retrieval
    if text_replaced:
        engine._docs.upsert(Document(id="lending", title="Lending rules", text="Renewals are closed.", metadata={}))
        engine.build()
        assert orchestrator.get_graph_data().get("stale") is True
        orchestrator._graph_rag = _graph({"lending-0": "lending"}, ["lending-0"])
        orchestrator._graph_ready = True

    # A change that does not rebuild the index.
    orchestrator.rebuild(orchestrator._config)

    data = orchestrator.get_graph_data()
    if text_replaced:
        assert orchestrator._graph_rag is None
        assert MARKER not in str(data)
        assert builder.get_graph() is None and builder.get_trees() == {}
        assert MARKER not in str(orchestrator.get_raptor_data())
    else:
        assert MARKER in str(data) and "stale" not in data
        assert builder.get_graph() is not None and set(builder.get_trees()) == {"lending"}


def test_a_take_overtaken_by_another_delete_takes_nothing(tmp_path, monkeypatch):
    """Delete 1 rebuilt, delete 2 forgot, and only then does delete 1 reach its take."""
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    orchestrator.forget_derived_artifacts()
    first_delete = orchestrator.derived_generation
    orchestrator.forget_derived_artifacts()

    # The retriever still holds every document, as delete 1's rebuild left it.
    orchestrator.take_derived_artifacts_after_rebuild(first_delete)
    assert orchestrator._chunk_records == [] and orchestrator._artifact_source_digests == {}

    orchestrator.take_derived_artifacts_after_rebuild(orchestrator.derived_generation)
    assert orchestrator._chunk_records and orchestrator._artifact_source_digests


def test_a_config_rollback_does_not_put_back_what_a_delete_forgot(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch, graph=True)
    orchestrator._graph_rag = _graph({"lending-0": "lending"}, ["lending-0"])
    orchestrator._graph_ready = True
    config = orchestrator._config
    state = orchestrator.config_state()

    orchestrator.forget_derived_artifacts()
    orchestrator.restore_config_state(state)

    assert orchestrator._graph_rag is None and orchestrator._graph_ready is False
    assert orchestrator._chunk_records == [] and orchestrator._document_trees == {}
    # The config itself is put back.
    assert orchestrator._config is config

    # With no delete in between, a rollback restores everything.
    orchestrator._graph_rag = _graph({"lending-0": "lending"}, ["lending-0"])
    state = orchestrator.config_state()
    orchestrator._graph_rag = None
    orchestrator.restore_config_state(state)
    assert orchestrator._graph_rag is not None


def test_a_builder_graph_is_served_after_the_check_and_not_adopted_by_a_read(tmp_path, monkeypatch):
    orchestrator = build_orchestrator(tmp_path, monkeypatch)
    builder = orchestrator._artifact_builder
    builder._graph = _graph({"lending-0": "lending"}, ["lending-0"])
    builder.set_status("graph_rag", ArtifactStatus.READY, "v1")
    builder._trees = {"removed": orchestrator._hierarchy_builder.build(MARKER, document_id="removed")}
    builder.set_status("raptor", ArtifactStatus.READY, "v1")

    assert MARKER in str(orchestrator.get_graph_data())
    assert orchestrator._graph_rag is None
    # A tree for a document with no recorded digest is not served.
    assert orchestrator.get_raptor_data() == {"trees": {}}
    assert orchestrator._document_trees == {}

    builder._graph = _graph({"lending-0": "removed"}, ["lending-0"])
    data = orchestrator.get_graph_data()
    assert MARKER not in str(data) and data["stale"] is True


def test_an_index_time_graph_build_overtaken_by_a_delete_sends_no_more_text_and_keeps_no_graph(
    tmp_path, monkeypatch,
) -> None:
    """A second delete commits while the first delete's index rebuild is building the graph."""
    store = DocumentStore(tmp_path / "documents.db")
    for doc_id, title, text in DOCS:
        store.upsert(Document(id=doc_id, title=title, text=text, metadata={}))

    class DeletingProvider:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def chat(self, messages, **kwargs):
            self.calls.append("\n".join(str(m.get("content", "")) for m in messages))
            if len(self.calls) == 1:
                # Another request deletes a document that is in this build's snapshot.
                store.delete("desk-6")
            if "knowledge graph extractor" in str(messages[0].get("content", "")):
                return EXTRACTION
            return "The lending desk handles book renewals."

    provider = DeletingProvider()
    monkeypatch.setattr(ProviderFactory, "get_default_provider", lambda self: provider)
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0, graph=True,
        chunking_strategy=ChunkingStrategy.FIXED, chunk_size=12, chunk_overlap=0,
    ), persist_path=None)
    engine._cache_manager = CacheManager()

    engine.build()

    assert len(provider.calls) == 1
    assert "desk 6" not in provider.calls[0]
    assert engine._graph_rag is None
    assert engine._graph_ready is False

    # The rebuild that the second delete runs builds the graph from what is left.
    engine.build()

    assert engine._graph_ready is True
    assert "desk-6" not in set(engine._graph_rag.chunk_documents.values())
    assert not any("desk 6" in call for call in provider.calls)
