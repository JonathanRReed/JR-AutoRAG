"""Comprehensive tests for Workstream A retrieval, fusion, pruning & GraphRAG upgrades."""

from __future__ import annotations

import math
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from app.core import binary_vector_store
from app.core.binary_quantization import (
    BQConfig,
    batch_float32_to_binary,
    float32_to_binary,
)
from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
from app.core.bq_retrieval import BQRetrievalConfig, BQRetrievalService, RetrievalModeV2
from app.core.cache import CacheManager
from app.core.chunking import Chunk, ChunkingStrategy, SemanticChunker
from app.core.compression import ContextCompressor
from app.core.contextual_enrichment import ContextualEnricher, EnrichmentConfig
from app.core.documents import DocumentStore
from app.core.gatherer import EvidenceChunk
from app.core.graph_rag import Community, Entity, EntityType, GraphRAG, Relationship
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.plugins import Chunk as PluginChunk
from app.plugins.bm25_retriever import BM25RetrieverPlugin


def _build_engine(tmp_path, documents, **config_overrides):
    store = DocumentStore(tmp_path / f"docs-{len(list(tmp_path.iterdir()))}.db")
    docs = [store.add(title=t, text=txt, metadata=meta) for t, txt, meta in documents]
    config = HybridConfig(
        embedding_model="",
        use_reranking=False,
        chunking_strategy=ChunkingStrategy.FIXED,
        recency_weight=0.0,
        **config_overrides,
    )
    engine = HybridRetrievalEngine(store, config, persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    return engine, docs


# =============================================================================
# 1. Scoped Inverted-Postings Sparse Scorer (BM25S-style) & Lock Contention
# =============================================================================


def test_sparse_postings_exact_parity_with_bm25_okapi(tmp_path):
    documents = [
        ("Orion Mission", "Orion launch schedule uses liquid oxygen propellant.", {}),
        ("Propulsion Notes", "Liquid oxygen tanks require cryo cooling for launch.", {}),
        ("Botany", "Shade moss thrives on damp granite rocks.", {}),
        ("Orion Addendum", "Orion orion payload checklist for October launch.", {}),
        ("Emptyish", "Unrelated archive record 90210.", {}),
    ]
    engine, _ = _build_engine(tmp_path, documents)

    query = "orion launch orion"
    tokens = engine._tokenize(query)
    raw_bm25 = BM25Okapi(engine._tokenized_corpus).get_scores(tokens)

    # Pure BM25 (no boosts)
    got = engine._sparse_search(
        query, top_k=10, title_boost=0.0, heading_boost=0.0, proximity_weight=0.0
    )
    expected = sorted(
        [(i, float(s)) for i, s in enumerate(raw_bm25) if s > 0],
        key=lambda item: (-item[1], item[0]),
    )
    assert [i for i, _ in got] == [i for i, _ in expected]
    for (_, g_score), (_, e_score) in zip(got, expected, strict=True):
        assert g_score == pytest.approx(e_score, rel=1e-9, abs=1e-12)

    # Scoped parity
    allowed = {1, 3}
    got_scoped = engine._sparse_search(
        query,
        top_k=10,
        title_boost=0.6,
        heading_boost=0.4,
        proximity_weight=0.5,
        allowed_indices=allowed,
    )
    assert got_scoped
    assert all(idx in allowed for idx, _ in got_scoped)


def test_sparse_search_graceful_fallback_for_custom_bm25(tmp_path):
    engine, _ = _build_engine(
        tmp_path,
        [
            ("Doc A", "alpha beta gamma", {}),
            ("Doc B", "delta epsilon", {}),
        ],
    )

    class CustomBM25:
        def get_scores(self, query_tokens):
            return np.array([0.2, 5.5])

    engine._bm25 = CustomBM25()
    ranked = engine._sparse_search("alpha", top_k=2)
    assert ranked[0][0] == 1
    assert ranked[0][1] == pytest.approx(5.5)


def test_sparse_and_literal_release_index_lock_during_scoring(tmp_path, monkeypatch):
    engine, _ = _build_engine(
        tmp_path,
        [
            ("Orion", "Orion launch schedule confirmed.", {}),
            ("Other", "Botanical moss reference.", {}),
        ],
    )

    lock_acquired_by_other_thread = []
    original_proximity = engine._term_proximity

    def spy_proximity(*args, **kwargs):
        acquired = []

        def probe():
            got = engine._index_lock.acquire(blocking=False)
            if got:
                engine._index_lock.release()
            acquired.append(got)

        t = threading.Thread(target=probe)
        t.start()
        t.join(timeout=2)
        lock_acquired_by_other_thread.append(acquired[0])
        return original_proximity(*args, **kwargs)

    monkeypatch.setattr(engine, "_term_proximity", spy_proximity)
    engine._sparse_search("orion launch", top_k=5, title_boost=0.6, proximity_weight=0.5)
    assert lock_acquired_by_other_thread
    assert all(lock_acquired_by_other_thread), "_index_lock was held during sparse scoring"


# =============================================================================
# 2. Fast Dense Top-K (argpartition) & Targeted DocumentStore.get()
# =============================================================================


def test_dense_search_argpartition_matches_exact_top_k(tmp_path):
    engine, _ = _build_engine(tmp_path, [("Seed", "placeholder", {})])
    rng = np.random.default_rng(7)
    n_vecs = 250
    embeddings = rng.standard_normal((n_vecs, 16)).astype(np.float32)
    # Include a zero-norm vector to confirm safe handling
    embeddings[10] = 0.0
    query_vec = rng.standard_normal(16).astype(np.float32)

    class FixedEmbedder:
        def encode(self, texts, **kwargs):
            return np.array([query_vec for _ in texts], dtype=np.float32)

    engine._embedder = FixedEmbedder()
    engine._embeddings = embeddings

    top_k = 7
    got = engine._dense_search("test query", top_k=top_k)
    assert len(got) == top_k

    # Compute exact cosine similarities as ground truth
    norms = np.linalg.norm(embeddings, axis=1)
    qnorm = float(np.linalg.norm(query_vec))
    denom = norms * qnorm
    sims = np.divide(
        embeddings @ query_vec,
        denom,
        out=np.full(len(embeddings), -np.inf, dtype=np.float64),
        where=denom > 0,
    )
    expected_indices = np.argsort(-sims, kind="stable")[:top_k].tolist()
    assert [idx for idx, _ in got] == expected_indices
    for (idx, score), exp_idx in zip(got, expected_indices, strict=True):
        assert score == pytest.approx(float(sims[exp_idx]), rel=1e-5)


class _StrictTargetedDocumentStore(DocumentStore):
    """Subclass where list() fails once armed, proving queries only use get()."""

    def __init__(self, path):
        super().__init__(path)
        self.forbid_list = False
        self.get_calls: list[str] = []

    def list(self):
        if self.forbid_list:
            raise AssertionError("list() must not be called during query()")
        return super().list()

    def get(self, doc_id: str):
        self.get_calls.append(doc_id)
        return super().get(doc_id)


@pytest.mark.asyncio
async def test_hybrid_and_bq_query_use_targeted_get_instead_of_list(tmp_path):
    store = _StrictTargetedDocumentStore(tmp_path / "strict.db")
    target = store.add(title="Target", text="Quasar sapphire lens calibration spec.")
    for i in range(15):
        store.add(title=f"Noise {i}", text=f"Botanical moss entry {i}.")

    # HybridRetrievalEngine
    engine = HybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
            recency_weight=0.0,
        ),
        persist_path=None,
    )
    engine._cache_manager = CacheManager()
    engine.build()

    store.get_calls.clear()
    store.forbid_list = True
    results = await engine.query("quasar sapphire", top_k=1)
    assert len(results) == 1
    assert results[0].source_document_id == target.id
    assert store.get_calls == [target.id]

    # BQHybridRetrievalEngine (binary mode)
    store.forbid_list = False

    class SimpleEmbedder:
        def encode(self, texts, **kwargs):
            return np.array(
                [
                    [1.0] * 8 if "quasar" in t.lower() else [-1.0] * 8
                    for t in texts
                ],
                dtype=np.float32,
            )

    bq_engine = BQHybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
            recency_weight=0.0,
        ),
        BQRetrievalConfig(default_mode=RetrievalModeV2.BINARY, fallback_enabled=False),
        persist_path=None,
    )
    bq_engine._cache_manager = CacheManager()
    bq_engine._embedder = SimpleEmbedder()
    bq_engine.build()

    store.get_calls.clear()
    store.forbid_list = True
    bq_results = await bq_engine.query("quasar", top_k=1)
    assert len(bq_results) == 1
    assert bq_results[0].source_document_id == target.id
    assert store.get_calls == [target.id]


# =============================================================================
# 3. Recency Boost Negative-Logit Safety & Vectorized MMR Negative Cosine Fix
# =============================================================================


def test_recency_boost_does_not_invert_negative_logits(tmp_path):
    engine, docs = _build_engine(
        tmp_path,
        [
            ("Old", "Orion launch archive.", {}),
            ("New", "Orion launch update.", {}),
            ("Zero", "Orion launch zero.", {}),
        ],
    )
    now = datetime.now(UTC)
    engine._doc_timestamps = {
        docs[0].id: now - timedelta(days=3650),
        docs[1].id: now,
        docs[2].id: now,
    }
    boosted = dict(
        engine._apply_recency_boost(
            [(0, -2.0), (1, -2.0), (2, 0.0)],
            recency_weight=0.2,
            half_life_days=90.0,
        )
    )
    # Recent negative logit must move UPWARD toward 0, strictly above old doc
    assert boosted[1] > -2.0
    assert boosted[1] > boosted[0]
    assert boosted[2] > 0.0

    # Positive score keeps exact multiplicative behavior
    pos_boosted = dict(
        engine._apply_recency_boost([(1, 4.0)], recency_weight=0.2, half_life_days=90.0)
    )
    assert pos_boosted[1] == pytest.approx(4.0 * 1.2, rel=1e-3)


def test_mmr_preserves_negative_cosine_without_jaccard_fallback(tmp_path):
    # All three chunks have identical text (Jaccard == 1.0), so only cosine
    # similarity distinguishes candidate 1 (duplicate vector) from candidate 2
    # (antipodal vector with cosine == -1.0).
    engine, _ = _build_engine(
        tmp_path,
        [
            ("A", "identical text tokens here", {}),
            ("B", "identical text tokens here", {}),
            ("C", "identical text tokens here", {}),
        ],
    )
    engine._embeddings = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],   # cosine +1.0 with chunk 0
            [-1.0, 0.0],  # cosine -1.0 with chunk 0 (must NOT fall back to Jaccard!)
        ],
        dtype=np.float32,
    )
    candidates = [(0, 1.0), (1, 0.99), (2, 0.80)]
    selected = engine._apply_diversity_rerank(candidates, top_k=2, diversity=0.5)
    assert [idx for idx, _ in selected] == [0, 2]


# =============================================================================
# 4. Per-Query Reranking/ColBERT Routing, DBSF Fusion, Dominance Guard, Batched ColBERT
# =============================================================================


@pytest.mark.asyncio
async def test_per_query_use_reranking_and_use_colbert_do_not_mutate_config(tmp_path):
    engine, _ = _build_engine(
        tmp_path,
        [
            ("Alpha", "Orion launch date is October 11.", {}),
            ("Beta", "Orion launch crew training begins October 5.", {}),
        ],
    )

    class SpyReranker:
        def __init__(self):
            self.calls = 0

        def predict(self, pairs):
            self.calls += 1
            return np.array([float(i) for i in range(len(pairs))])

    reranker = SpyReranker()
    engine._reranker = reranker
    assert engine._config.use_reranking is False

    # Enable reranking for this query only
    await engine.query("Orion launch", top_k=2, routing_params={"use_reranking": True})
    assert reranker.calls == 1
    assert engine._config.use_reranking is False

    # Disable reranking per-query when config enables it
    engine._config.use_reranking = True
    await engine.query("Orion launch", top_k=2, routing_params={"use_reranking": False})
    assert reranker.calls == 1
    assert engine._config.use_reranking is True

    # Per-query use_colbert=False leaves config untouched
    engine._config.use_colbert = True
    await engine.query("Orion launch", top_k=2, routing_params={"use_colbert": False})
    assert engine._config.use_colbert is True


@pytest.mark.asyncio
async def test_dbsf_fusion_and_exact_identifier_dominance_guard(tmp_path):
    engine, docs = _build_engine(
        tmp_path,
        [
            ("General", "Error protocol overview and network timeout details.", {}),
            ("Exact", "ERR-418 means the thermal valve is locked.", {}),
            ("Other", "ERR-501 means another subsystem failed.", {}),
        ],
    )

    # Direct _dbsf_fusion unit check across mismatched score scales
    dense_list = [(0, 0.95), (1, 0.50), (2, 0.40)]
    sparse_list = [(1, 22.0), (0, 2.0), (2, 1.5)]
    fused_dbsf = engine._dbsf_fusion([dense_list, sparse_list], weights=[0.4, 0.6])
    assert fused_dbsf[0][0] == 1

    # Dominance guard protects unique exact identifier match even when dense prefers distractor
    class MisleadingDenseEmbedder:
        def encode(self, texts, **kwargs):
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    engine._embedder = MisleadingDenseEmbedder()
    engine._embeddings = np.array(
        [[1.0, 0.0], [0.1, 0.99], [0.9, 0.4]], dtype=np.float32
    )
    results_rrf = await engine.query("ERR-418", top_k=1)
    assert results_rrf[0].source_document_id == docs[1].id

    results_dbsf = await engine.query(
        "ERR-418", top_k=1, routing_params={"fusion_mode": "cc_dbsf"}
    )
    assert results_dbsf[0].source_document_id == docs[1].id


def test_batched_colbert_encoding_uses_single_forward_pass(tmp_path):
    torch = pytest.importorskip("torch")
    engine, _ = _build_engine(
        tmp_path,
        [
            ("Doc 0", "unrelated topic", {}),
            ("Doc 1", "exact target match", {}),
            ("Doc 2", "another passage here", {}),
        ],
    )

    class FakeTokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, texts, return_tensors="pt", padding=False, truncation=True, max_length=256):
            self.calls.append((texts, padding))
            is_batch = isinstance(texts, list)
            items = texts if is_batch else [texts]
            lengths = [max(1, len(t.split())) for t in items]
            max_len = max(lengths)
            input_ids = torch.zeros((len(items), max_len), dtype=torch.long)
            attention_mask = torch.zeros((len(items), max_len), dtype=torch.long)
            for row, text in enumerate(items):
                for col, tok in enumerate(text.split()[:max_len]):
                    input_ids[row, col] = 2 if "target" in tok else 1
                    attention_mask[row, col] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    class FakeModel:
        def __init__(self):
            self.forward_calls = 0

        def __call__(self, input_ids, attention_mask):
            self.forward_calls += 1
            # Map token id 2 -> [1, 0], id 1 -> [0, 1]
            bsz, seq = input_ids.shape
            hidden = torch.zeros((bsz, seq, 2), dtype=torch.float32)
            hidden[:, :, 0] = (input_ids == 2).float()
            hidden[:, :, 1] = (input_ids == 1).float()
            return SimpleNamespace(last_hidden_state=hidden)

    tok = FakeTokenizer()
    model = FakeModel()
    engine._colbert_tokenizer = tok
    engine._colbert_model = model

    ranked = engine._apply_colbert_rerank(
        "target", [(0, 0.9), (1, 0.1), (2, 0.5)], top_k=3, enabled=True
    )
    # 1 forward pass for query + 1 batched forward pass for all 3 passages = 2 total!
    assert model.forward_calls == 2
    assert tok.calls[1][1] is True
    assert ranked[0][0] == 1


def test_load_index_populates_keyword_graph_and_rebuilds_trees(tmp_path):
    store = DocumentStore(tmp_path / "docs.db")
    store.add(title="Alpha", text="# Section One\n\nQuantum telemetry calibration details.")
    store.add(title="Beta", text="# Section Two\n\nOrbital mechanics propulsion guide.")

    class StubEmbedder:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 8), dtype=np.float32)

    persist_dir = tmp_path / "idx"
    cfg = HybridConfig(
        embedding_model="",
        use_reranking=False,
        chunking_strategy=ChunkingStrategy.FIXED,
        raptor=True,
    )
    engine1 = HybridRetrievalEngine(store, cfg, persist_path=persist_dir)
    engine1._embedder = StubEmbedder()
    engine1.build()
    assert engine1.get_keyword_graph_index()
    assert len(engine1.get_document_trees()) == 2

    engine2 = HybridRetrievalEngine(store, cfg, persist_path=persist_dir)
    engine2._embedder = StubEmbedder()
    assert engine2.load_index() is True
    graph = engine2.get_keyword_graph_index()
    assert "quantum" in graph
    assert "telemetry" in graph
    assert "orbital" in graph


# =============================================================================
# 5. BQ Fixes, Vectorized Binary Quantization & Hoisted Popcount LUT
# =============================================================================


def test_bq_hybrid_clear_works_without_attribute_error(tmp_path):
    store = DocumentStore(tmp_path / "bq_clear.db")
    store.add(title="Doc", text="Orion launch schedule.")
    engine = BQHybridRetrievalEngine(
        store,
        HybridConfig(embedding_model="", use_reranking=False, chunking_strategy=ChunkingStrategy.FIXED),
        BQRetrievalConfig(default_mode=RetrievalModeV2.BINARY),
        persist_path=None,
    )

    class StubEmbedder:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 8), dtype=np.float32)

    engine._embedder = StubEmbedder()
    engine.build()
    assert engine._bq_ready is True

    assert engine.clear(include_disk=False) is True
    assert engine._chunks == []
    assert engine._bq_ready is False
    assert engine._bq_initialized is False


@pytest.mark.asyncio
async def test_bq_retrieval_service_float32_calls_hybrid_query(tmp_path):
    engine, docs = _build_engine(
        tmp_path,
        [
            ("Spec", "Thermal calibrator uses sapphire optics.", {}),
            ("Other", "Unrelated gardening guide.", {}),
        ],
    )
    service = BQRetrievalService(
        config=BQRetrievalConfig(default_mode=RetrievalModeV2.FLOAT32),
        float32_engine=engine,
        embed_fn=lambda _q: [0.1] * 8,
    )
    # Works even when called from inside a running asyncio event loop!
    chunks, debug = service.retrieve("sapphire optics", k=1, mode=RetrievalModeV2.FLOAT32)
    assert debug.mode == "float32"
    assert len(chunks) == 1
    assert chunks[0].doc_id == docs[0].id
    assert "sapphire optics" in chunks[0].text


def test_vectorized_batch_float32_to_binary_exact_parity():
    rng = np.random.default_rng(123)
    matrix = rng.standard_normal((64, 768)).astype(np.float32)
    # Include exact zeros to test >= 0 boundary parity
    matrix[0, :16] = 0.0

    for normalize in (False, True):
        cfg = BQConfig(normalize=normalize)
        batched = batch_float32_to_binary(matrix, cfg)
        singles = [float32_to_binary(row, cfg) for row in matrix]
        assert batched == singles

    assert batch_float32_to_binary([], BQConfig()) == []
    assert isinstance(binary_vector_store._POPCOUNT_LUT, np.ndarray)
    assert binary_vector_store._POPCOUNT_LUT.shape == (256,)
    assert int(binary_vector_store._POPCOUNT_LUT[0b10110101]) == 5


# =============================================================================
# 6. Extractive Compression, Contextual Enrichment, SemanticChunker, BM25 Plugin
# =============================================================================


def test_compression_preserves_alphanumeric_terms_and_sentence_order():
    compressor = ContextCompressor(max_tokens=200)
    chunk = EvidenceChunk(
        id="c1",
        title="Release Notes",
        snippet=(
            "Intro sentence mentions Q3 planning. "
            "Filler sentence about nothing relevant. "
            "Upgrade v2 shipped in 2024 with 401k export support."
        ),
        score=0.9,
        doc_id="d1",
    )
    # Budget allows ~2 sentences (keeps high-scoring sentence 2 and sentence 0, drops filler)
    compressed = compressor.compress_extractive(
        [chunk], query="What changed in v2 2024 Q3 401k?", max_tokens=25
    )
    assert "v2" in compressed.text
    assert "2024" in compressed.text
    assert "401k" in compressed.text
    assert compressed.citations[0]["title"] == "Release Notes"

    # When both sentence 0 and sentence 2 are selected, sentence 0 must precede sentence 2!
    compressed_ordered = compressor.compress_extractive(
        [chunk], query="v2 2024 Q3 401k", max_tokens=30
    )
    pos_intro = compressed_ordered.text.find("Intro sentence")
    pos_upgrade = compressed_ordered.text.find("Upgrade v2")
    assert pos_intro != -1 and pos_upgrade != -1
    assert pos_intro < pos_upgrade


@pytest.mark.asyncio
async def test_contextual_enrichment_bisect_headings_and_lru_cache_cap():
    doc = (
        "# Overview\n\nIntro paragraph.\n\n"
        "## Architecture\n\nCore engine design.\n\n"
        "## Deployment\n\nProduction checklist."
    )
    chunks = [
        Chunk(text="Intro paragraph.", index=0, start_char=doc.index("Intro"), end_char=doc.index("Intro") + 16),
        Chunk(text="Core engine design.", index=1, start_char=doc.index("Core"), end_char=doc.index("Core") + 19),
        Chunk(text="Production checklist.", index=2, start_char=doc.index("Production"), end_char=doc.index("Production") + 21),
    ]
    enricher = ContextualEnricher(EnrichmentConfig(max_cache_size=3))
    enriched = enricher.enrich_chunks_sync(chunks, doc)
    assert [c.context.section_header for c in enriched] == [
        "Overview",
        "Architecture",
        "Deployment",
    ]

    # Verify LRU eviction cap
    for i in range(6):
        await enricher.generate_chunk_summary(f"Unique chunk content number {i}.")
    assert len(enricher._cache) == 3


def test_semantic_chunker_handles_zero_norm_embeddings_without_nan():
    class ZeroNormEmbedder:
        def encode(self, sentences, convert_to_numpy=True):
            return np.array(
                [
                    [1.0, 0.0],
                    [0.0, 0.0],  # zero norm!
                    [1.0, 0.0],
                    [0.0, 1.0],
                ],
                dtype=np.float32,
            )

    chunker = SemanticChunker(
        embedder=ZeroNormEmbedder(), target_size=500, min_size=10, similarity_threshold=0.5
    )
    boundaries = chunker._find_semantic_boundaries(["S1.", "S2.", "S3.", "S4."])
    # Zero-norm pairs produce sim=0.0 < 0.5 -> clean boundary without NaN/ZeroDivisionError
    assert boundaries == [1, 2, 3]


def test_bm25_plugin_uses_log_idf_and_precomputed_term_freqs():
    plugin = BM25RetrieverPlugin(k1=1.5, b=0.75)
    chunks = [
        PluginChunk(id="c0", text="quasar lens calibration", metadata={}),
        PluginChunk(id="c1", text="botanical moss rock", metadata={}),
        PluginChunk(id="c2", text="granite shade forest", metadata={}),
    ]
    plugin.index(chunks)
    assert len(plugin._term_freqs) == 3
    results = plugin.retrieve("quasar", k=3)
    assert len(results) == 1
    assert results[0].chunk_id == "c0"
    # Verify exact Robertson-Sparck Jones log IDF formula:
    # n=3, df=1, dl=3, avgdl=3 -> tf_norm=1.0 -> score == log((3-1+0.5)/(1+0.5) + 1)
    expected_idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1.0)
    assert results[0].score == pytest.approx(expected_idf, rel=1e-9)

    plugin.clear_index()
    assert plugin._term_freqs == []


# =============================================================================
# 7. GraphRAG Fixes & Personalized PageRank (ppr_retrieve)
# =============================================================================


@pytest.mark.asyncio
async def test_graph_rag_summarize_filters_before_slice_and_roundtrips_description():
    graph = GraphRAG()
    graph.entities = {
        "alpha": Entity(name="Alpha", type=EntityType.CONCEPT, description="First", mentions=["c1"]),
        "beta": Entity(name="Beta", type=EntityType.CONCEPT, description="Second", mentions=["c2"]),
    }
    # Put 25 unrelated relationships BEFORE the community's own relationship!
    for i in range(25):
        graph.relationships.append(
            Relationship(source=f"noise_a_{i}", target=f"noise_b_{i}", relation="links", chunk_ids=["cx"])
        )
    graph.relationships.append(
        Relationship(
            source="Alpha",
            target="Beta",
            relation="powers",
            chunk_ids=["c1"],
            description="Alpha directly powers Beta subsystem.",
        )
    )
    graph.communities = [Community(id=0, entities=["alpha", "beta"])]

    captured_prompts: list[str] = []

    class CaptureProvider:
        async def chat(self, messages):
            captured_prompts.append(messages[-1]["content"])
            return "Alpha powers Beta."

    await graph.summarize_communities(CaptureProvider())
    assert captured_prompts
    assert "Alpha powers Beta" in captured_prompts[0]

    # Roundtrip preserves Relationship.description
    restored = GraphRAG.from_dict(graph.to_dict())
    assert restored.relationships[-1].description == "Alpha directly powers Beta subsystem."


def test_graph_rag_ppr_retrieve_multihop_and_scoping():
    graph = GraphRAG()
    graph.entities = {
        "orion": Entity(name="Orion", type=EntityType.PRODUCT, description="Launch vehicle", mentions=["d1-0"]),
        "raptor": Entity(name="Raptor", type=EntityType.TECHNOLOGY, description="Engine", mentions=["d1-1"]),
        "methalox": Entity(name="Methalox", type=EntityType.CONCEPT, description="Propellant", mentions=["d2-0"]),
        "orchid": Entity(name="Orchid", type=EntityType.OTHER, description="Flower", mentions=["d3-0"]),
    }
    graph.chunk_documents = {
        "d1-0": "d1",
        "d1-1": "d1",
        "d2-0": "d2",
        "d3-0": "d3",
    }
    graph.relationships = [
        Relationship(source="Orion", target="Raptor", relation="uses", weight=2.0, chunk_ids=["d1-0"]),
        Relationship(source="Raptor", target="Methalox", relation="burns", weight=1.5, chunk_ids=["d1-1"]),
    ]

    ranked = graph.ppr_retrieve("Orion launch", top_k=5)
    ranked_ids = [cid for cid, _ in ranked]
    # Direct chunk -> 1-hop chunk -> 2-hop chunk; disconnected orchid chunk excluded
    assert ranked_ids == ["d1-0", "d1-1", "d2-0"]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1] > 0.0

    # Determinism check
    assert graph.ppr_retrieve("Orion launch", top_k=5) == ranked

    # Strict allowed_doc_ids scoping
    scoped = graph.ppr_retrieve("Orion launch", top_k=5, allowed_doc_ids={"d1"})
    assert [cid for cid, _ in scoped] == ["d1-0", "d1-1"]
