"""Uploading the same files again must not change what the reader sees."""

import asyncio

import numpy as np
import pytest

from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.compression import ContextCompressor
from app.core.documents import DocumentStore
from app.core.gatherer import EvidenceChunk, Gatherer, aggregate_evidence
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


def test_first_search_keeps_its_place_at_equal_rank():
    first = EvidenceChunk("a", "Zulu", "Full question", 1, retrieval_rank=1)
    next_hit = EvidenceChunk("b", "Alpha", "Follow up", 10, retrieval_rank=1)
    assert aggregate_evidence([first, next_hit]) == [first, next_hit]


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


@pytest.mark.asyncio
async def test_near_tie_below_cutoff_is_stable_with_cached_and_concurrent_queries(tmp_path):
    query = "what is orion launch schedule date 'bypass'"
    letters = "ZYWVUACDEFGHIJK"
    files = [(letter, f"Orion launch schedule date {letter}.") for letter in letters[:5]]
    files += [(letter, f"bypass at station {letter}.") for letter in "AC"]
    files += [(letter, f"cabin room {letter}.") for letter in letters[7:]]
    store, engine = library(tmp_path / "near.db", files)
    vector = np.array([0.27, 0.38, 0.9, 0.19], dtype=np.float32)
    a = np.array([0.31, 0.21, 0.57, 0.4], dtype=np.float32)
    c = a.copy()
    c[1] = np.nextafter(c[1], np.float32(1))

    class Embedder:
        def encode(self, texts, **kwargs):
            return np.stack([vector] * len(texts))

    engine._cache_manager = CacheManager()
    engine._config.rerank_top_k = 10
    engine._embedder = Embedder()
    engine._embeddings = np.stack([vector] * 5 + [a, c] + [-vector] * 8)

    async def ask():
        bundle = await Gatherer(engine).gather(query, top_k=5)
        assert [chunk.title for chunk in bundle.chunks] == list(letters[:5])
        extras = find_bridge_spans(query, bundle.chunks, store, candidate_ranks=bundle.candidate_ranks)
        return [chunk.title for chunk in extras], bundle.cache_info["embedding_cache"]

    try:
        cold, warm = await ask(), await ask()
        engine._cache_manager.embeddings.clear()
        together = await asyncio.gather(ask(), ask())
        # Float32 rounding can vary by platform. Cache state must never change the winner.
        assert cold[0] in (["A"], ["C"]) and cold[1] == "miss"
        assert warm == (cold[0], "hit")
        assert [titles for titles, _ in together] == [cold[0], cold[0]]
    finally:
        store.close()


def test_selected_sentences_keep_offsets_and_mark_gaps_in_citations():
    from app.core.citation_verifier import CitationVerifier
    from app.core.evidence_contract import EvidenceContract
    from app.core.hallucination_firewall import HallucinationFirewall

    text = "Orion launch is approved. That statement was withdrawn. Orion launch is delayed."
    chunk = EvidenceChunk("id", "Flight", text, 1, novelty_text=text, start_char=0, end_char=len(text))
    query = "Orion launch delayed"
    RetrievalEvaluator().filter_relevant_sentences(query, [chunk])
    expected = "Orion launch is approved. … Orion launch is delayed."
    assert chunk.snippet == expected
    assert text[chunk.start_char:chunk.end_char] == chunk.novelty_text == text
    compressor = ContextCompressor()
    compressed = compressor.compress([chunk], query)
    plain, citations = compressor.format_passages([chunk])
    for passage, citation in [(plain[0], citations[0]), (compressed.passages[0], compressed.citations[0])]:
        assert passage["body"] == citation["snippet_preview"] == expected
    answer = "Orion launch is delayed [1]."
    assert CitationVerifier().verify(answer, [chunk]).all_valid
    contract = EvidenceContract().verify_answer(answer, [chunk])
    assert contract.verified_claims and contract.pass_threshold
    assert HallucinationFirewall().verify(answer, [chunk], query).verified_claims == 1


def test_compression_marks_a_gap_of_its_own():
    chunk = EvidenceChunk("id", "Flight", "Orion opens. A very long unrelated line about the weather. Orion closes.", 1)
    result = ContextCompressor().compress_extractive([chunk], "Orion", max_tokens=9)
    assert result.citations[0]["snippet_preview"] == "Orion opens. … Orion closes."


def test_reopened_answer_cache_skips_previously_labelled_passages(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from app.core import orchestrator
    from app.core.persistence import DiskQueryCache, QueryCacheConfig

    pipeline = orchestrator.Orchestrator.__new__(orchestrator.Orchestrator)
    pipeline._config = None

    def old_encoding(payload, **kwargs):
        payload.pop("passage_selection_version", None)
        return json.dumps(payload, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, "json", SimpleNamespace(dumps=old_encoding))
        old_scope = "test:" + pipeline._cache_config_hash(None, "test")
    config = QueryCacheConfig(db_path=tmp_path / "answers.db")
    cache = DiskQueryCache(config)
    cache.set("Orion", {"answer": "[old-id::s1] Orion."}, scope_key=old_scope)
    cache.close()
    reopened = DiskQueryCache(config)
    try:
        assert reopened.get("Orion", scope_key=old_scope)
        new_scope = "test:" + pipeline._cache_config_hash(None, "test")
        assert reopened.get("Orion", scope_key=new_scope) is None
    finally:
        reopened.close()


def test_adjacent_sentences_fit_without_a_gap_marker():
    text = "Orion rises. Orion sets."
    chunk = EvidenceChunk("id", "Sky", text, 1)
    result = ContextCompressor().compress_extractive([chunk], "Orion", max_tokens=6)
    assert result.passages[0]["body"] == text


def test_a_gap_marked_before_compression_is_counted_once():
    """Counting it twice left out a whole source that fits."""
    first = EvidenceChunk("a", "Flight", "Orion opens. Orion launch committee reviewed operations. Silence. Orion closes.", 1)
    RetrievalEvaluator().filter_relevant_sentences("Orion opens closes", [first])
    assert first.snippet.endswith("… Orion closes.")
    result = ContextCompressor().compress_extractive([first, EvidenceChunk("b", "Sky", "Orion flies.", 1)], "Orion opens closes", max_tokens=10)
    assert [p["body"] for p in result.passages] == ["Orion opens. … Orion closes.", "Orion flies."]


@pytest.mark.parametrize("before", ["", "- ", "* ", "**", "Weather was rainy. ", "Weather was rainy.\n- "])
@pytest.mark.parametrize("claim, denial", [
    ("Orion launch is approved today.", "Orion launch is not approved today."),
    ("Orion is approved.", "Orion is not approved."),
])
def test_a_chosen_sentence_reaches_the_search_for_contradictions(before, claim, denial):
    from app.core.conflict_detector import ConflictDetector

    chunks = [
        EvidenceChunk("a", "Flight", f"Venus returns on Friday. {before}{claim}", 1),
        EvidenceChunk("b", "Station", denial, 1),
    ]
    RetrievalEvaluator().filter_relevant_sentences("Is the Orion launch approved on Friday when Venus returns?", chunks)
    result = ConflictDetector().detect(chunks)
    assert result.has_conflicts and "\u2026" not in result.conflicts[0][0]


def test_an_untrimmed_price_list_is_no_contradiction():
    from app.core.conflict_detector import ConflictDetector

    assert not ConflictDetector().detect([
        EvidenceChunk("a", "Adults", "- Orion adult tickets cost $20 per person.", 1),
        EvidenceChunk("b", "Children", "- Orion child tickets cost $10 per person.", 1),
    ]).has_conflicts


def test_an_ellipsis_of_the_text_itself_hides_no_contradiction():
    from app.core.conflict_detector import ConflictDetector

    assert ConflictDetector().detect([
        EvidenceChunk("a", "Flight", "… Orion is approved.", 1),
        EvidenceChunk("b", "Station", "Orion is not approved.", 1),
    ]).has_conflicts


def test_packing_a_long_passage_stays_quick(monkeypatch):
    from app.core import compression

    joined = 0
    join = compression.join_selected_sentences

    def counting(selected):
        nonlocal joined
        selected = list(selected)
        joined += len(selected)
        return join(selected)

    monkeypatch.setattr(compression, "join_selected_sentences", counting)
    chunk = EvidenceChunk("id", "Log", " ".join(f"Orion {n} opens." for n in range(400)), 1)
    result = ContextCompressor().compress_extractive([chunk], "Orion", max_tokens=5000)
    assert result.passages[0]["body"] == chunk.snippet and joined < 400 * 6
