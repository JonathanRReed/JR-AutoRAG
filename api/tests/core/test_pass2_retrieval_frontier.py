"""Pass 2 Workstream 1 tests: DiskEmbeddingCache batching, MRL/BQ rescoring, sparse PPR, ContextVar isolation."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.core import paths as core_paths
from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
from app.core.bq_retrieval import BQRetrievalConfig, RetrievalModeV2
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.graph_rag import Entity, EntityType, GraphRAG, Relationship
from app.core.hybrid_retrieval import (
    HybridConfig,
    HybridRetrievalEngine,
    RemoteEmbeddingClient,
    _ReconfigurationRejected,
)
from app.core.persistence import (
    CacheConfig,
    DiskEmbeddingCache,
    DiskQueryCache,
    QueryCacheConfig,
    _atomic_save_npy,
    _atomic_write_text,
    close_disk_caches,
    get_disk_embedding_cache,
    get_disk_query_cache,
)
from app.embedding_profiles import EMBEDDING_PROFILES, ProfiledEmbedder
from app.routers import cache_routes


# =============================================================================
# 1. Batched, Durable, Thread-Safe DiskEmbeddingCache
# =============================================================================


def test_disk_caches_create_created_at_indexes(tmp_path):
    emb_cache = DiskEmbeddingCache(CacheConfig(db_path=tmp_path / "emb.db"))
    query_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query.db"))
    try:
        emb_indexes = {
            row[0]
            for row in emb_cache._get_conn()
            .execute("SELECT name FROM sqlite_master WHERE type='index'")
            .fetchall()
        }
        query_indexes = {
            row[0]
            for row in query_cache._get_conn()
            .execute("SELECT name FROM sqlite_master WHERE type='index'")
            .fetchall()
        }
        assert "idx_embeddings_created_at" in emb_indexes
        assert "idx_query_cache_created_at" in query_indexes
    finally:
        emb_cache.close()
        query_cache.close()


def test_atomic_writers_fsync_before_replace(tmp_path):
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd):
        events.append("fsync")
        return real_fsync(fd)

    def spy_replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    with (
        patch("app.core.persistence.os.fsync", side_effect=spy_fsync),
        patch("app.core.persistence.os.replace", side_effect=spy_replace),
    ):
        _atomic_write_text(tmp_path / "meta.json", '{"ok": true}')
        _atomic_save_npy(tmp_path / "vecs.npy", np.ones((2, 4), dtype=np.float32))

    assert events == ["fsync", "replace", "fsync", "replace"]
    assert json.loads((tmp_path / "meta.json").read_text(encoding="utf-8")) == {"ok": True}
    np.testing.assert_array_equal(
        np.load(tmp_path / "vecs.npy", allow_pickle=False),
        np.ones((2, 4), dtype=np.float32),
    )


def test_global_disk_cache_singletons_are_thread_safe(tmp_path, monkeypatch):
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    close_disk_caches()
    emb_instances = []
    query_instances = []
    errors = []
    barrier = threading.Barrier(8)

    def worker():
        try:
            barrier.wait(timeout=5)
            emb_instances.append(get_disk_embedding_cache())
            query_instances.append(get_disk_query_cache())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    try:
        assert not errors
        assert len({id(inst) for inst in emb_instances}) == 1
        assert len({id(inst) for inst in query_instances}) == 1
    finally:
        close_disk_caches()


def test_disk_embedding_cache_batched_get_many_and_set_many(tmp_path):
    cache = DiskEmbeddingCache(
        CacheConfig(db_path=tmp_path / "emb.db", max_entries=1000, ttl_days=30)
    )
    try:
        # Exceed 500-key SQLite batch size to exercise multi-batch IN queries
        texts = [f"chunk-{i}" for i in range(620)]
        vecs = np.arange(620 * 4, dtype=np.float32).reshape(620, 4) / 100.0

        written = cache.set_many(texts, vecs, model="ns-a")
        assert written == 620

        # JSON format preserved for single-item compatibility
        row = cache._get_conn().execute("SELECT embedding FROM embeddings LIMIT 1").fetchone()
        assert isinstance(json.loads(row[0]), list)

        # track_hits=False performs zero hit_count writes
        hits = cache.get_many(texts + ["missing-chunk"], model="ns-a", expected_dim=4, track_hits=False)
        assert len(hits) == 620
        assert "missing-chunk" not in hits
        assert hits["chunk-0"].dtype == np.float32
        np.testing.assert_allclose(hits["chunk-619"], vecs[619], rtol=1e-5)
        assert cache.stats()["total_hits"] == 0

        # Dimension mismatch treated as miss
        assert cache.get_many(["chunk-0", "chunk-1"], model="ns-a", expected_dim=8) == {}

        # track_hits=True increments hit counts
        tracked = cache.get_many(["chunk-0", "chunk-1"], model="ns-a", expected_dim=4, track_hits=True)
        assert set(tracked.keys()) == {"chunk-0", "chunk-1"}
        assert cache.stats()["total_hits"] == 2

        # Corrupt / non-finite stored entry treated as miss
        bad_key, _ = cache._make_key("chunk-5", "ns-a")
        cache._get_conn().execute(
            "UPDATE embeddings SET embedding = ? WHERE key = ?",
            (b"[1.0, NaN, 2.0, 3.0]", bad_key),
        )
        # Expired entry treated as miss and deleted
        exp_key, _ = cache._make_key("chunk-6", "ns-a")
        cache._get_conn().execute(
            "UPDATE embeddings SET created_at = ? WHERE key = ?",
            (time.time() - 40 * 86400, exp_key),
        )
        cache._get_conn().commit()

        checked = cache.get_many(["chunk-4", "chunk-5", "chunk-6"], model="ns-a", expected_dim=4)
        assert set(checked.keys()) == {"chunk-4"}

        # Upfront validation rejects invalid batch before writing anything
        with pytest.raises(ValueError):
            cache.set_many(
                ["valid-new", "invalid-new"],
                [[1.0, 2.0, 3.0, 4.0], [1.0, float("nan"), 3.0, 4.0]],
                model="ns-a",
            )
        assert cache.get_many(["valid-new"], model="ns-a") == {}
    finally:
        cache.close()


def test_disk_embedding_cache_set_many_single_eviction_check(tmp_path):
    cache = DiskEmbeddingCache(CacheConfig(db_path=tmp_path / "evict.db", max_entries=10))
    try:
        cache.set_many([f"old-{i}" for i in range(8)], [[float(i), 1.0] for i in range(8)], model="m")
        cache.set_many([f"new-{i}" for i in range(5)], [[float(i), 2.0] for i in range(5)], model="m")
        assert cache.stats()["total_entries"] <= 10
    finally:
        cache.close()


# =============================================================================
# 2. DiskEmbeddingCache Reuse, ContextVar _last_cache, and Two-Stage MRL
# =============================================================================


class _CountingEmbedder:
    def __init__(self, dim: int = 8, scale: float = 1.0) -> None:
        self.dimension = dim
        self.scale = scale
        self.calls: list[list[str]] = []

    def encode(self, texts, **kwargs):
        items = [texts] if isinstance(texts, str) else list(texts)
        self.calls.append(items)
        out = []
        for text in items:
            seed = sum(ord(ch) for ch in text) % 97 + 1
            vec = np.linspace(1.0, float(self.dimension), self.dimension, dtype=np.float32) * (
                seed * 0.01 * self.scale
            )
            out.append(vec)
        return np.vstack(out)


def test_embedding_namespace_separates_contract_dimensions(tmp_path):
    store = DocumentStore(tmp_path / "ns.db")
    engine = HybridRetrievalEngine(
        store,
        HybridConfig(embedding_model="custom-a", use_reranking=False),
        persist_path=None,
    )
    engine._embedder = _CountingEmbedder(dim=8)
    ns_doc = engine._embedding_namespace("document")
    ns_query = engine._embedding_namespace("query")
    assert ns_doc != ns_query

    engine._config.deployment_profile = "hybrid"
    assert engine._embedding_namespace("document") != ns_doc

    engine._config.deployment_profile = "local_only"
    engine._config.backend_map = {"embedding": "ollama"}
    assert engine._embedding_namespace("document") != ns_doc

    engine._config.backend_map = {}
    engine._embedder = RemoteEmbeddingClient(model="custom-a", api_key="k", base_url="https://api-a.example/v1")
    ns_remote_a = engine._embedding_namespace("document")
    engine._embedder = RemoteEmbeddingClient(model="custom-a", api_key="k", base_url="https://api-b.example/v1")
    assert engine._embedding_namespace("document") != ns_remote_a

    # ProfiledEmbedder sets normalization="l2"
    profile = EMBEDDING_PROFILES["google/embeddinggemma-2"]
    engine._config.embedding_model = profile.model_id
    engine._embedder = _CountingEmbedder(dim=profile.dimensions)
    ns_plain = engine._embedding_namespace("document")
    engine._embedder = ProfiledEmbedder(MagicMock(), profile)
    assert engine._embedding_namespace("document") != ns_plain


def test_build_and_incremental_reuse_disk_embedding_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(core_paths, "_active_dir", None)
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    close_disk_caches()
    try:
        store = DocumentStore(tmp_path / "docs.db")
        store.add(title="Doc 1", text="Orion telemetry calibration document.")
        store.add(title="Doc 2", text="Orion telemetry calibration document.")  # duplicate text!
        store.add(title="Doc 3", text="Sapphire thermal lens guide.")

        cfg = HybridConfig(
            embedding_model="synthetic-cache-model",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
        )
        embedder = _CountingEmbedder(dim=8)
        engine = HybridRetrievalEngine(store, cfg, persist_path=tmp_path / "indexes")
        engine._embedder = embedder
        engine.build()

        # Duplicate chunk text only encoded once!
        assert sum(len(batch) for batch in embedder.calls) == 2
        assert engine._embeddings is not None and engine._embeddings.shape == (3, 8)
        np.testing.assert_array_equal(engine._embeddings[0], engine._embeddings[1])

        # Rebuild from scratch with a fresh engine -> 100% cache hit, zero encode calls!
        embedder2 = _CountingEmbedder(dim=8)
        engine2 = HybridRetrievalEngine(store, cfg, persist_path=tmp_path / "indexes2")
        engine2._embedder = embedder2
        engine2.build()
        assert embedder2.calls == []
        np.testing.assert_allclose(engine2._embeddings, engine._embeddings, rtol=1e-5)

        # Incremental index of a new doc + unchanged text -> only the new text is encoded!
        doc4 = store.add(title="Doc 4", text="Cryogenic propellant tank safety.")
        engine2.index_documents([doc4])
        assert embedder2.calls == [["Cryogenic propellant tank safety."]]
        assert engine2._embeddings.shape == (4, 8)

        # Ephemeral engine (persist_path=None) does NOT consult disk cache
        ephemeral_embedder = _CountingEmbedder(dim=8)
        ephemeral = HybridRetrievalEngine(store, cfg, persist_path=None)
        ephemeral._embedder = ephemeral_embedder
        ephemeral.build()
        assert sum(len(batch) for batch in ephemeral_embedder.calls) == 3

        # clear_cache(include_disk=True) clears DiskEmbeddingCache too
        assert get_disk_embedding_cache().stats()["total_entries"] > 0
        engine2.clear_cache(include_disk=True)
        assert get_disk_embedding_cache().stats()["total_entries"] == 0
    finally:
        close_disk_caches()


def test_encode_documents_cached_recovers_from_hit_miss_dim_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(core_paths, "_active_dir", None)
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    close_disk_caches()
    try:
        store = DocumentStore(tmp_path / "docs.db")
        cfg = HybridConfig(embedding_model="dim-shift-model", use_reranking=False)
        engine = HybridRetrievalEngine(store, cfg, persist_path=tmp_path / "idx")

        class NoDimAttrEmbedder:
            def __init__(self, dim: int):
                self._dim = dim
                self.encoded: list[str] = []

            def encode(self, texts, **kwargs):
                self.encoded.extend(texts)
                return np.ones((len(texts), self._dim), dtype=np.float32)

        # Seed disk cache with a 4-dim vector under same namespace
        engine._embedder = NoDimAttrEmbedder(4)
        ns = engine._embedding_namespace("document")
        get_disk_embedding_cache().set_many(["cached text"], [[1.0, 2.0, 3.0, 4.0]], model=ns)

        # Live embedder now returns 8-dim vectors -> mismatch detected & healed
        live = NoDimAttrEmbedder(8)
        engine._embedder = live
        mat = engine._encode_documents_cached(["cached text", "fresh text"])
        assert mat is not None and mat.shape == (2, 8)
        assert set(live.encoded) == {"cached text", "fresh text"}
    finally:
        close_disk_caches()


@pytest.mark.asyncio
async def test_cache_routes_clear_clears_disk_embedding_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(core_paths, "_active_dir", None)
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    close_disk_caches()
    try:
        emb_cache = get_disk_embedding_cache()
        emb_cache.set("hello", [0.5, 0.5], model="m")
        assert emb_cache.stats()["total_entries"] == 1

        fake_engine = MagicMock()
        container = SimpleNamespace(retrieval_engine=fake_engine)
        monkeypatch.setattr(cache_routes.audit_trail, "record", lambda *a, **kw: None)

        response = await cache_routes.clear_cache(
            request=MagicMock(),
            include_disk=True,
            container=container,
        )
        assert response["status"] == "cleared"
        assert emb_cache.stats()["total_entries"] == 0
        fake_engine.clear_cache.assert_called_once_with(include_disk=True)
    finally:
        close_disk_caches()


@pytest.mark.asyncio
async def test_last_cache_contextvar_isolated_across_concurrent_queries(tmp_path):
    store = DocumentStore(tmp_path / "ctx.db")
    store.add(title="Alpha", text="Orion launch pad alpha.")
    store.add(title="Beta", text="Botanical moss specimen beta.")

    class SlowEmbedder:
        def encode(self, texts, **kwargs):
            time.sleep(0.05)
            return np.ones((len(texts), 8), dtype=np.float32)

    engine = HybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="ctx-model",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
            recency_weight=0.0,
        ),
        persist_path=None,
    )
    engine._cache_manager = CacheManager()
    engine._embedder = SlowEmbedder()
    engine.build()

    # Pre-warm query "orion launch" so it is an embedding_cache hit; "moss" is a miss.
    await engine.query("orion launch", top_k=1)
    assert engine.get_last_cache_info()["embedding_cache"] == "miss"

    async def run_and_capture(query_text: str) -> dict:
        await engine.query(query_text, top_k=1)
        return engine.get_last_cache_info()

    hit_info, miss_info = await asyncio.gather(
        run_and_capture("orion launch"),
        run_and_capture("botanical moss"),
    )
    assert hit_info["embedding_cache"] == "hit"
    assert miss_info["embedding_cache"] == "miss"
    # Direct property access still works for backwards compatibility
    engine._last_cache = {"custom": 1}
    assert engine._last_cache == {"custom": 1}


def test_two_stage_matryoshka_shortlist_and_exact_full_dim_rescore(tmp_path):
    store = DocumentStore(tmp_path / "mrl.db")
    store.add(title="Seed", text="placeholder")
    engine = HybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="",
            use_reranking=False,
            matryoshka_dim=16,
        ),
        persist_path=None,
    )
    engine._cache_manager = CacheManager()

    rng = np.random.default_rng(42)
    n_vecs = 200
    full_dim = 64
    embeddings = rng.standard_normal((n_vecs, full_dim)).astype(np.float32)
    query_vec = rng.standard_normal(full_dim).astype(np.float32)
    query_vec /= np.linalg.norm(query_vec)

    # Craft two candidates with identical prefix (top prefix similarity),
    # where idx 11 has exact tail match and idx 10 has opposite tail!
    prefix = query_vec[:16].copy()
    embeddings[10, :16] = prefix
    embeddings[10, 16:] = -query_vec[16:]
    embeddings[11, :16] = prefix
    embeddings[11, 16:] = query_vec[16:]

    class FixedEmbedder:
        def encode(self, texts, **kwargs):
            return np.array([query_vec for _ in texts], dtype=np.float32)

    engine._embedder = FixedEmbedder()
    engine._embeddings = embeddings

    results = engine._dense_search("query one", top_k=3)
    # Full-dim embeddings untouched
    assert engine._embeddings.shape == (n_vecs, full_dim)
    # MRL prefix cache populated and reused on next query
    assert engine._mrl_embeddings is not None
    assert engine._mrl_embeddings.shape == (n_vecs, 16)
    cached_ref = engine._mrl_embeddings

    # Exact full-dim rescoring puts idx 11 at rank 0 with cosine ~ 1.0!
    assert results[0][0] == 11
    assert results[0][1] == pytest.approx(1.0, abs=1e-5)

    # Second query reuses cached prefix matrix
    results2 = engine._dense_search("query two", top_k=3)
    assert engine._mrl_embeddings is cached_ref
    assert results2[0][0] == 11

    # Scoped search honors allowed_indices
    scoped = engine._dense_search("query three", top_k=2, allowed_indices={10, 12, 13})
    assert all(idx in {10, 12, 13} for idx, _ in scoped)

    # Mutation invalidates cached MRL matrix
    with engine._mutating_index():
        engine._embeddings = embeddings.copy()
    engine._dense_search("query four", top_k=3)
    assert engine._mrl_embeddings is not cached_ref


# =============================================================================
# 3. Two-Stage BQ Hybrid Shortlist, Outer-Loop Fallback, Reconfigure Sync
# =============================================================================


@pytest.mark.asyncio
async def test_bq_hybrid_shortlist_routes_through_hybrid_fusion_and_rescores(tmp_path):
    store = DocumentStore(tmp_path / "bq_hybrid.db")
    docs = [
        store.add(title="Target", text="ERR-418 thermal valve calibration protocol."),
        store.add(title="Near", text="Thermal valve general overview document."),
    ]
    for i in range(80):
        store.add(title=f"Noise {i}", text=f"Botanical archive entry number {i}.")

    rng = np.random.default_rng(99)
    dim = 64
    q_vec = rng.standard_normal(dim).astype(np.float32)
    q_vec /= np.linalg.norm(q_vec)

    class DeterministicEmbedder:
        def encode(self, texts, **kwargs):
            rows = []
            for text in texts:
                if "err-418" in text.lower():
                    rows.append(q_vec.copy())
                elif "thermal valve" in text.lower():
                    # Same signs on most bits, slightly lower float32 cosine
                    v = q_vec.copy()
                    v[0:8] *= 0.2
                    rows.append(v)
                else:
                    rows.append(-q_vec.copy())
            return np.vstack(rows).astype(np.float32)

    # Mode A: bq_hybrid_shortlist=True
    engine = BQHybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="bq-hybrid-model",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
            recency_weight=0.0,
        ),
        BQRetrievalConfig(
            default_mode=RetrievalModeV2.BINARY,
            bq_hybrid_shortlist=True,
            stage1_candidates=16,
            embedding_dim=dim,
        ),
        persist_path=None,
    )
    engine._cache_manager = CacheManager()
    engine._embedder = DeterministicEmbedder()
    engine.build()

    results = await engine.query("ERR-418 thermal valve", top_k=2)
    assert results
    assert results[0].source_document_id == docs[0].id
    # Full hybrid pipeline ran (not pure binary-only retrieval_method)
    assert results[0].retrieval_method == "hybrid"
    assert engine.get_last_bq_debug()["mode"] == "binary_hybrid"
    assert engine._bq_bits_matrix is not None
    assert engine._bq_bits_matrix.dtype == np.uint8
    assert engine._bq_bits_matrix.shape == (len(engine._chunks), dim // 8)
    bits_ref = engine._bq_bits_matrix

    # Second query reuses cached packed uint8 bit-matrix
    await engine.query("thermal valve", top_k=2)
    assert engine._bq_bits_matrix is bits_ref

    # Mode B: bq_hybrid_shortlist=False, per-query retrieval_mode="binary_hybrid"
    engine_opt = BQHybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="bq-hybrid-model",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
            recency_weight=0.0,
        ),
        BQRetrievalConfig(
            default_mode=RetrievalModeV2.BINARY,
            bq_hybrid_shortlist=False,
            stage1_candidates=16,
            embedding_dim=dim,
        ),
        persist_path=None,
    )
    engine_opt._cache_manager = CacheManager()
    engine_opt._embedder = DeterministicEmbedder()
    engine_opt.build()

    pure_bin = await engine_opt.query("ERR-418 thermal valve", top_k=1)
    assert pure_bin and pure_bin[0].retrieval_method == "binary"

    per_query_hybrid = await engine_opt.query(
        "ERR-418 thermal valve",
        top_k=1,
        routing_params={"retrieval_mode": "binary_hybrid"},
    )
    assert per_query_hybrid and per_query_hybrid[0].retrieval_method == "hybrid"
    assert per_query_hybrid[0].source_document_id == docs[0].id
    assert engine_opt.get_last_bq_debug()["mode"] == "binary_hybrid"


@pytest.mark.asyncio
async def test_bq_fallback_runs_on_outer_event_loop_with_progress_no_nested_loop(tmp_path):
    store = DocumentStore(tmp_path / "bq_fb.db")
    doc = store.add(title="Launch", text="Orion launch date is October 11.")

    class OppositeEmbedder:
        def encode(self, texts, **kwargs):
            return np.array(
                [[-1.0] * 16 if "orion" in t.lower() and len(t) < 20 else [1.0] * 16 for t in texts],
                dtype=np.float32,
            )

    engine = BQHybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
            recency_weight=0.0,
        ),
        BQRetrievalConfig(
            default_mode=RetrievalModeV2.BINARY,
            fallback_enabled=True,
            fallback_distance_threshold=1.0,  # Force high-distance fallback!
            embedding_dim=16,
        ),
        persist_path=None,
    )
    engine._cache_manager = CacheManager()
    engine._embedder = OppositeEmbedder()
    engine.build()

    progress_events: list[tuple[str, float]] = []

    with patch(
        "asyncio.new_event_loop",
        side_effect=AssertionError("Nested event loop must not be created"),
    ):
        results = await engine.query(
            "orion launch",
            top_k=1,
            on_progress=lambda msg, pct: progress_events.append((msg, pct)),
        )

    assert results and results[0].source_document_id == doc.id
    assert results[0].retrieval_method != "binary"
    assert progress_events, "on_progress must be preserved on outer-loop fallback"
    debug = engine.get_last_bq_debug()
    assert debug["fallback_triggered"] is True
    assert debug["mode"] == "binary->float32"
    assert debug["results_returned"] == 1


def test_bq_reconfigure_syncs_embedding_model_and_restores_on_reject(tmp_path):
    store = DocumentStore(tmp_path / "bq_reconf.db")
    store.add(title="Doc", text="Orion launch schedule.")

    engine = BQHybridRetrievalEngine(
        store,
        HybridConfig(
            embedding_model="model-v1",
            use_reranking=False,
            chunking_strategy=ChunkingStrategy.FIXED,
        ),
        BQRetrievalConfig(
            default_mode=RetrievalModeV2.BINARY,
            embedding_model="model-v1",
        ),
        persist_path=None,
    )
    engine._embedder = _CountingEmbedder(dim=8)
    engine.build()
    assert engine._bq_config.embedding_model == "model-v1"

    # Rejected reconfigure (rebuild=False on model change) restores previous model & binary state
    with pytest.raises(_ReconfigurationRejected):
        engine.reconfigure(
            HybridConfig(
                embedding_model="model-v2",
                use_reranking=False,
                chunking_strategy=ChunkingStrategy.FIXED,
            ),
            rebuild=False,
        )
    assert engine._config.embedding_model == "model-v1"
    assert engine._bq_config.embedding_model == "model-v1"
    assert engine._bq_ready is True

    # Accepted reconfigure syncs _bq_config.embedding_model
    with patch.object(engine, "_init_models", lambda: None):
        engine.reconfigure(
            HybridConfig(
                embedding_model="model-v2",
                use_reranking=False,
                chunking_strategy=ChunkingStrategy.FIXED,
            ),
            rebuild=True,
        )
    assert engine._config.embedding_model == "model-v2"
    assert engine._bq_config.embedding_model == "model-v2"


# =============================================================================
# 4. Sparse, Fail-Closed GraphRAG.ppr_retrieve()
# =============================================================================


def test_ppr_retrieve_strict_provenance_fails_closed():
    graph = GraphRAG()
    graph.entities = {
        "orion": Entity(
            name="Orion",
            type=EntityType.PRODUCT,
            description="Launch vehicle",
            mentions=["docA-0", "docA-1"],
        ),
    }
    # Only docA-0 has explicit provenance; docA-1 is missing from chunk_documents!
    graph.chunk_documents = {"docA-0": "docA"}

    # strict_provenance=True (default): docA-1 MUST be excluded even though its ID starts with "docA-"
    strict_res = graph.ppr_retrieve("Orion", top_k=5, allowed_doc_ids={"docA"})
    assert [cid for cid, _ in strict_res] == ["docA-0"]

    # strict_provenance=False: legacy prefix fallback allows docA-1
    relaxed_res = graph.ppr_retrieve(
        "Orion", top_k=5, allowed_doc_ids={"docA"}, strict_provenance=False
    )
    assert [cid for cid, _ in relaxed_res] == ["docA-0", "docA-1"]


def test_ppr_retrieve_sparse_exact_parity_and_no_quadratic_allocation():
    # Build a graph with dangling nodes, multi-edges, and multi-hop structure
    graph = GraphRAG()
    n_entities = 1200
    for i in range(n_entities):
        ent_name = f"entity_{i}"
        cid = f"doc_{i}-0"
        graph.entities[ent_name] = Entity(
            name=ent_name,
            type=EntityType.CONCEPT,
            description=f"Concept {i}",
            mentions=[cid] if i < n_entities - 5 else [],  # last 5 are dangling!
        )
        if i < n_entities - 5:
            graph.chunk_documents[cid] = f"doc_{i}"
    for i in range(n_entities - 10):
        graph.relationships.append(
            Relationship(
                source=f"entity_{i}",
                target=f"entity_{i + 1}",
                relation="links",
                weight=1.5,
                chunk_ids=[f"doc_{i}-0"],
            )
        )

    real_zeros = np.zeros

    def guard_no_2d_zeros(shape, *args, **kwargs):
        if isinstance(shape, tuple) and len(shape) == 2:
            raise AssertionError(f"Allocated 2D dense matrix {shape} in sparse PPR!")
        return real_zeros(shape, *args, **kwargs)

    with patch("app.core.graph_rag.np.zeros", side_effect=guard_no_2d_zeros):
        results = graph.ppr_retrieve(
            "entity_0",
            top_k=5,
            seed_entities=["entity_0"],
        )

    assert results
    assert results[0][0] == "doc_0-0"
    assert results[1][0] == "doc_1-0"
    assert results[0][1] > results[1][1] > 0.0
    # Verify exact numerical parity against dense matrix formula on a small graph
    small = GraphRAG()
    small.entities = {
        "a": Entity("A", EntityType.CONCEPT, mentions=["c1"]),
        "b": Entity("B", EntityType.CONCEPT, mentions=["c2"]),
        "c": Entity("C", EntityType.CONCEPT, mentions=[]),  # dangling
    }
    small.chunk_documents = {"c1": "d1", "c2": "d2"}
    small.relationships = [
        Relationship("A", "B", "rel", weight=2.0, chunk_ids=["c1"]),
        Relationship("A", "B", "rel2", weight=1.0, chunk_ids=["c2"]),
    ]
    sparse_out = dict(small.ppr_retrieve("a", top_k=5, seed_entities=["A"], alpha=0.15, max_iter=50, tol=1e-12))

    # Manual dense reference for nodes [a=0, b=1, c=2, c1=3, c2=4]
    adj = np.zeros((5, 5), dtype=np.float64)
    for u, v, w in [
        (0, 3, 1.0), (1, 4, 1.0),
        (0, 1, 2.0), (0, 3, 0.5), (1, 3, 0.5),
        (0, 1, 1.0), (0, 4, 0.5), (1, 4, 0.5),
    ]:
        adj[u, v] += w
        adj[v, u] += w
    row_sums = adj.sum(axis=1)
    dangling = row_sums <= 0
    P = np.zeros_like(adj)
    P[~dangling] = adj[~dangling] / row_sums[~dangling, None]
    s = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    r = s.copy()
    for _ in range(50):
        dm = float(r[dangling].sum())
        r_next = (0.15 + 0.85 * dm) * s + 0.85 * (P.T @ r)
        if np.abs(r_next - r).sum() < 1e-12:
            r = r_next
            break
        r = r_next
    assert sparse_out["c1"] == pytest.approx(float(r[3]), rel=1e-10, abs=1e-12)
    assert sparse_out["c2"] == pytest.approx(float(r[4]), rel=1e-10, abs=1e-12)
