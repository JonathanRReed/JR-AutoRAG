"""Uploading the same files again must not change what the reader sees."""

import asyncio

import pytest

from app.core.chunking import ChunkingStrategy
from app.core.compression import ContextCompressor
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.retrieval_evaluator import RetrievalEvaluator
from app.core.span_bridge import find_bridge_spans


def library(path, files):
    store = DocumentStore(path)
    for title, text in files:
        store.add(title=title, text=text)
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0,
        chunking_strategy=ChunkingStrategy.FIXED, rerank_top_k=8,
    ), persist_path=None, load_models=False)
    engine.build()
    return store, engine


@pytest.mark.asyncio
async def test_same_files_same_passages_and_context(tmp_path):
    files = [("Launch", "Orion launch schedule. Unrelated notes.")]
    files += [(f"Report {i}", f"The bypass valve is in bay {i}.") for i in range(9)]
    query = "Orion launch schedule"
    runs = []
    ids = []
    for run, order in enumerate([files, reversed(files)]):
        store, engine = library(tmp_path / f"{run}.db", order)
        try:
            ids.append({doc.id for doc in store.list()})
            chunks = (await Gatherer(engine).gather(query, top_k=1)).chunks
            RetrievalEvaluator().filter_relevant_sentences(query, chunks)
            extras = find_bridge_spans("bypass", chunks, store, allowed_doc_ids=ids[-1])
            chunks.extend(extras)
            context = ContextCompressor().compress(chunks, query)
            runs.append(([(c.title, c.start_char, c.end_char, c.score, c.snippet) for c in chunks], context.text))
        finally:
            store.close()
    assert ids[0].isdisjoint(ids[1])
    assert runs[0] == runs[1]
    assert [row[0] for row in runs[0][0]] == ["Launch", "Report 0", "Report 1", "Report 2"]
    assert "Orion launch schedule." in runs[0][1]


@pytest.mark.asyncio
async def test_bridge_uses_search_rank_before_both_cutoffs(tmp_path):
    files = [(f"Report {i}", f"The bypass valve is in bay {i}.") for i in range(7)]
    files += [("Zulu", "Orion bypass valve."), ("Launch", "Orion launch schedule.")]
    store, engine = library(tmp_path / "rank.db", files)
    try:
        bundle = await Gatherer(engine).gather("Orion launch schedule", top_k=1)
        assert [c.title for c in bundle.chunks] == ["Launch"]
        # Zulu ranked second. Alphabetical order alone would exclude it from the scan.
        extras = find_bridge_spans("bypass", bundle.chunks, store, candidate_ranks=bundle.candidate_ranks)
        assert [c.title for c in extras] == ["Zulu", "Report 0", "Report 1"]
    finally:
        store.close()


def test_graph_ties_follow_index_order():
    from app.core.graph_rag import Entity, EntityType, GraphRAG

    graph = GraphRAG()
    graph.entities["orion"] = Entity("Orion", EntityType.PRODUCT, mentions=["a", "z"])
    hits = graph.ppr_retrieve("Orion", top_k=1, indexed_chunks=["z", "a"])
    assert hits[0][0] == "z"


def test_missing_terms_keep_question_order():
    _, _, missing = RetrievalEvaluator().evaluate_coverage("launch schedule launch bypass pressure", [])
    assert missing == ["launch", "schedule", "bypass", "pressure"]


def test_equal_ranks_across_queries_use_title_then_position():
    from app.core.gatherer import EvidenceChunk, aggregate_evidence

    chunks = [
        EvidenceChunk("a", "Zulu", "First", 1, retrieval_rank=1),
        EvidenceChunk("b", "Alpha", "Last", 1, retrieval_rank=2),
        EvidenceChunk("c", "Alpha", "Earlier", 1, retrieval_rank=1, start_char=7),
        EvidenceChunk("d", "Alpha", "Start", 1, retrieval_rank=1, start_char=0),
    ]
    for order in [chunks, list(reversed(chunks))]:
        assert [c.snippet for c in aggregate_evidence(order)] == ["Start", "Earlier", "First", "Last"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [asyncio.CancelledError, RuntimeError])
async def test_interrupted_search_leaves_no_candidate_ranks(tmp_path, monkeypatch, error):
    store, engine = library(tmp_path / "interrupt.db", [("A", "Orion"), ("B", "Venus")])
    gatherer = Gatherer(engine)
    settings = {"recency_weight": 0}
    try:
        def interrupt(results, revision):
            assert results
            raise error()

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_sources_changed", interrupt)
            with pytest.raises(error):
                await gatherer.gather("Orion", top_k=1, routing_params=settings)

        bundle = await gatherer.gather("Venus", top_k=1, routing_params=settings)
        assert bundle.candidate_ranks == {store.get_by_title("B").id: 1}
        assert settings == {"recency_weight": 0}
    finally:
        store.close()
