"""Pass 3 Workstream 1 tests: cold-start deferral, dominance guard, BQ/GraphRAG fixes,
adjacent-span auto-merge, local span bridge, and storage/cache cleanups.
"""

from __future__ import annotations

import contextvars
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core import hybrid_retrieval as hr_mod
from app.core import ingest as ingest_mod
from app.core import ocr as ocr_mod
from app.core.binary_quantization import BQConfig
from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
from app.core.bq_retrieval import BQRetrievalConfig, RetrievalModeV2
from app.core.cache import get_cache_manager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import EvidenceChunk, merge_adjacent_evidence_chunks
from app.core.graph_rag import Entity, EntityType, GraphRAG, Relationship
from app.core.hybrid_retrieval import (
    HybridConfig,
    HybridRetrievalEngine,
    RemoteEmbeddingClient,
)
from app.core.persistence import (
    CacheConfig,
    DiskEmbeddingCache,
    IndexPersistence,
    close_disk_caches,
    get_disk_query_cache,
)
from app.core.span_bridge import extract_missing_probes, find_bridge_spans, open_span
from app.routers import cache_routes


# =============================================================================
# 1. Cold-Start Import Deferral, Thread-Safe ColBERT, ContextVar, HTTP Reuse
# =============================================================================


def test_cold_start_import_defers_heavy_ml_pdf_ocr_modules():
    api_dir = Path(__file__).resolve().parents[2]
    code = (
        "import sys; import app.main; "
        "heavy = ['torch', 'transformers', 'pandas', 'pypdf', 'docx', 'pdf2image', 'pytesseract']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'; "
        "print('COLD_START_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(api_dir),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "COLD_START_OK" in proc.stdout
    assert "PDF library (pypdf) loaded successfully" not in proc.stdout
    assert "DOCX library loaded successfully" not in proc.stdout


def test_ensure_colbert_ready_is_thread_safe_no_double_load(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path / "colbert_lock.db")
    try:
        engine = HybridRetrievalEngine(
            store,
            HybridConfig(embedding_model="", use_reranking=False, use_colbert=True),
            persist_path=None,
        )

        load_counts = {"tok": 0, "model": 0}
        load_guard = threading.Lock()

        seen_kwargs: list[dict] = []

        class FakeTok:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                time.sleep(0.05)
                with load_guard:
                    load_counts["tok"] += 1
                    seen_kwargs.append(kwargs)
                return SimpleNamespace(name=name)

        class FakeModel:
            def eval(self):
                return self

            def to(self, device):
                return self

            @classmethod
            def from_pretrained(cls, name, **kwargs):
                time.sleep(0.05)
                with load_guard:
                    load_counts["model"] += 1
                    seen_kwargs.append(kwargs)
                return cls()

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        fake_f = SimpleNamespace()

        monkeypatch.setattr(hr_mod, "_ensure_torch_loaded", lambda: (fake_torch, fake_f))
        monkeypatch.setattr(hr_mod, "_ensure_transformers_loaded", lambda: (FakeTok, FakeModel))

        barrier = threading.Barrier(6)
        results: list[bool] = []
        errors: list[Exception] = []

        def worker():
            try:
                barrier.wait(timeout=5)
                results.append(engine._ensure_colbert_ready(force=True))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert not errors
        assert results == [True] * 6
        assert load_counts == {"tok": 1, "model": 1}
        assert seen_kwargs == [{"local_files_only": True}, {"local_files_only": True}]
    finally:
        store.close()


def test_last_colbert_stats_contextvar_isolation(tmp_path):
    store = DocumentStore(tmp_path / "colbert_ctx.db")
    try:
        engine = HybridRetrievalEngine(
            store,
            HybridConfig(embedding_model="", use_reranking=False),
            persist_path=None,
        )
        assert engine.precision_stats() == {"applied": False}

        seen: dict[str, dict] = {}

        def run_ctx(label: str, scored: int):
            engine._last_colbert_stats = {"applied": True, "scored": scored, "label": label}
            seen[label] = engine.precision_stats()

        ctx_a = contextvars.copy_context()
        ctx_b = contextvars.copy_context()
        ctx_a.run(run_ctx, "a", 3)
        ctx_b.run(run_ctx, "b", 7)

        assert seen["a"] == {"applied": True, "scored": 3, "label": "a"}
        assert seen["b"] == {"applied": True, "scored": 7, "label": "b"}
        # Parent context untouched
        assert engine.precision_stats() == {"applied": False}
    finally:
        store.close()


def test_remote_embedding_client_reuses_persistent_httpx_client_and_closes(monkeypatch):
    created_clients: list[FakeHttpxClient] = []

    class FakeResponse:
        def __init__(self, count: int) -> None:
            self._count = count

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "data": [
                    {"index": i, "embedding": [float(i + 1), 0.5]}
                    for i in range(self._count)
                ]
            }

    class FakeHttpxClient:
        def __init__(self, timeout: float = 30.0) -> None:
            self.timeout = timeout
            self.is_closed = False
            self.posts = 0
            created_clients.append(self)

        def post(self, url: str, json: dict, headers: dict):
            self.posts += 1
            return FakeResponse(len(json["input"]))

        def close(self) -> None:
            self.is_closed = True

    monkeypatch.setattr(hr_mod.httpx, "Client", FakeHttpxClient)

    client = RemoteEmbeddingClient(model="text-embedding-3-small", api_key="secret")
    # Lazy creation: no client opened on __init__
    assert len(created_clients) == 0

    vec1 = client.encode(["alpha"], convert_to_numpy=True)
    vec2 = client.encode(["beta", "gamma"], convert_to_numpy=True)
    assert len(created_clients) == 1
    assert created_clients[0].posts == 2
    assert vec1.shape == (1, 2)
    assert vec2.shape == (2, 2)

    client.close()
    assert created_clients[0].is_closed is True

    # Calling encode again after close creates a fresh client cleanly
    vec3 = client.encode("delta")
    assert len(created_clients) == 2
    assert vec3 == [[1.0, 0.5]]
    client.close()
    assert created_clients[1].is_closed is True


def test_ingest_and_ocr_lazy_helpers_honor_monkeypatches(tmp_path, monkeypatch):
    # Ingest: monkeypatching PdfReader and docx
    class FakePage:
        def extract_text(self):
            return "Fake PDF page text"

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, buf, strict=False):
            pass

    monkeypatch.setattr(ingest_mod, "PdfReader", FakeReader)
    store = DocumentStore(tmp_path / "ingest.db")
    try:
        pipeline = ingest_mod.IngestPipeline(store, MagicMock())
        monkeypatch.setattr(pipeline, "_extract_pdf_text_pdftotext", lambda content: "")
        assert [page.text for page in pipeline._extract_pdf_pages(b"%PDF-1.4")] == ["Fake PDF page text"]

        monkeypatch.setattr(ingest_mod, "PdfReader", None)
        assert pipeline._extract_pdf_pages(b"%PDF-1.4") == []
    finally:
        store.close()

    # OCR: monkeypatching convert_from_bytes and pytesseract to None reports unavailable
    monkeypatch.setattr(ocr_mod, "convert_from_bytes", None)
    monkeypatch.setattr(ocr_mod, "pytesseract", None)
    tess = ocr_mod.TesseractOCRProvider()
    assert tess.available() is False
    with pytest.raises(ocr_mod.OCRUnavailable):
        tess.read_page(MagicMock())


# =============================================================================
# 2. Exact-Phrase Dominance Guard + BQ & GraphRAG Fixes
# =============================================================================


@pytest.mark.asyncio
async def test_dominance_guard_does_not_fire_on_six_word_bag_of_words(tmp_path):
    store = DocumentStore(tmp_path / "dom.db")
    try:
        # Doc 0: semantically preferred by dense; also matches 1 sparse term
        d0 = store.add(
            title="Semantic Target",
            text="Detailed guidance on spacecraft alpha handling and fault tolerance.",
        )
        # Doc 1: contains all 7 query words SCATTERED (no exact phrase match!)
        # Bag-of-words literal score = 7.0 (>= 6.0), but phrase_hits == 0.
        d1 = store.add(
            title="Scattered Keywords",
            text=(
                "alpha notes ... beta notes ... gamma notes ... delta notes ... "
                "epsilon notes ... zeta notes ... omega notes."
            ),
        )
        # Extra fillers so Doc 1 has clearly separated dense distribution
        store.add(title="Filler A", text="Unrelated cafeteria menu details.")
        store.add(title="Filler B", text="Unrelated parking garage schedule.")

        engine = HybridRetrievalEngine(
            store,
            HybridConfig(
                embedding_model="",
                use_reranking=False,
                recency_weight=0.0,
                chunking_strategy=ChunkingStrategy.FIXED,
            ),
            persist_path=None,
        )
        engine.build()

        class StrongDoc0Embedder:
            def encode(self, texts, **kwargs):
                return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

        engine._embedder = StrongDoc0Embedder()
        engine._embeddings = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.5, 0.5], [0.4, 0.6]], dtype=np.float32
        )

        # Query has 7 words that appear scattered in Doc 1 (no contiguous phrase match!)
        query = "alpha beta gamma delta epsilon zeta omega"
        lit_results, _ = engine._literal_search(query, top_k=5)
        assert lit_results[0][1] >= 6.0  # Old bug threshold was >= 6.0!
        assert engine._last_literal_phrase_indices == set()

        # Because exact_phrase_indices is empty, dominance guard must NOT override fusion
        # when dense strongly prefers Doc 0.
        results = await engine.query(
            query,
            top_k=2,
            routing_params={
                "fusion_mode": "cc_dbsf",
                "dense_weight": 0.9,
                "sparse_weight": 0.05,
                "literal_weight": 0.05,
            },
        )
        assert results[0].source_document_id == d0.id

        # Now add a doc with an actual unique exact-phrase hit: dominance guard MUST boost it to #1!
        d_exact = store.add(
            title="Exact Phrase",
            text="The subsystem reported alpha beta gamma delta epsilon zeta omega immediately.",
        )
        engine.build()
        engine._embedder = StrongDoc0Embedder()
        engine._embeddings = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.5, 0.5], [0.4, 0.6], [-1.0, 0.0]],
            dtype=np.float32,
        )
        results_exact = await engine.query(
            query,
            top_k=2,
            routing_params={
                "fusion_mode": "cc_dbsf",
                "dense_weight": 0.9,
                "sparse_weight": 0.05,
                "literal_weight": 0.05,
            },
        )
        assert results_exact[0].source_document_id == d_exact.id
        assert d1.id != d_exact.id
    finally:
        store.close()


def test_dominance_guard_skips_when_multiple_exact_phrase_hits(tmp_path):
    store = DocumentStore(tmp_path / "dom_multi.db")
    try:
        engine = HybridRetrievalEngine(
            store,
            HybridConfig(embedding_model="", use_reranking=False),
            persist_path=None,
        )
        fused = [(0, 0.9), (1, 0.5), (2, 0.4)]
        literal = [(1, 7.0), (2, 7.0)]
        # Two chunks matched exact phrase -> not unique -> do not boost
        out = engine._apply_dominance_guard(
            fused, literal, literal_weight=0.2, exact_phrase_indices={1, 2}
        )
        assert out == fused
        # Zero chunks matched exact phrase -> never boost even if literal score >= 6.0
        out_none = engine._apply_dominance_guard(
            fused, [(1, 9.0)], literal_weight=0.2, exact_phrase_indices=set()
        )
        assert out_none == fused
        # Exactly one chunk matched exact phrase -> boost to rank 1
        out_one = engine._apply_dominance_guard(
            fused, [(1, 7.0), (2, 6.0)], literal_weight=0.2, exact_phrase_indices={1}
        )
        assert out_one[0][0] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_bq_hybrid_shortlist_never_hijacks_explicit_binary_and_falls_back(tmp_path):
    store = DocumentStore(tmp_path / "bq.db")
    try:
        for i in range(12):
            store.add(title=f"Doc {i}", text=f"Telemetry record number {i} for thermal valve.")

        class DimEmbedder:
            def __init__(self, dim: int = 16) -> None:
                self.dim = dim

            def encode(self, texts, **kwargs):
                items = [texts] if isinstance(texts, str) else list(texts)
                out = []
                for t in items:
                    v = np.zeros(self.dim, dtype=np.float32)
                    v[sum(ord(c) for c in t) % self.dim] = 1.0
                    v[0] += 0.25
                    out.append(v)
                return np.vstack(out)

        bq_cfg = BQRetrievalConfig(
            default_mode=RetrievalModeV2.BINARY,
            bq_hybrid_shortlist=True,
            stage1_candidates=4,
            embedding_dim=16,
            fallback_enabled=False,
        )
        engine = BQHybridRetrievalEngine(
            store,
            HybridConfig(
                embedding_model="synthetic-bq",
                use_reranking=False,
                recency_weight=0.0,
                chunking_strategy=ChunkingStrategy.FIXED,
            ),
            bq_config=bq_cfg,
            bq_enabled=True,
            persist_path=None,
        )
        engine._embedder = DimEmbedder(dim=16)
        engine.build()

        # 1. Explicit binary / bq / hamming modes must NOT be hijacked by bq_hybrid_shortlist
        for explicit_mode in ("binary", "bq", "hamming", "float32"):
            assert (
                engine._should_use_bq_hybrid_shortlist({"retrieval_mode": explicit_mode})
                is False
            )
        assert engine._should_use_bq_hybrid_shortlist({"retrieval_mode": "binary_hybrid"}) is True

        # Actual query with retrieval_mode="binary" hits Milvus binary path (not binary_hybrid)
        bin_results = await engine.query(
            "Telemetry record number 3",
            top_k=3,
            routing_params={"retrieval_mode": "binary"},
        )
        assert bin_results
        assert engine.get_last_bq_debug()["mode"] == "binary"

        # 2. Non-default bq_cfg.rule raises ValueError in _get_or_build_bq_bits_matrix -> graceful fallback!
        engine._bq_config.bq_config = BQConfig(rule="unsupported_rule_v9")
        fallback_results = engine._dense_search("Telemetry record number 3", top_k=3)
        assert len(fallback_results) == 3

        # 3. Query embedding dimension mismatch -> graceful fallback to super()._dense_search() (no ValueError!)
        engine._bq_config.bq_config = BQConfig(rule="sign_threshold_0")
        engine._embedder = DimEmbedder(dim=8)  # corpus embeddings are 16-dim!
        mismatch_results = engine._dense_search("brand new uncached mismatch query", top_k=3)
        assert mismatch_results == []
    finally:
        store.close()


def test_graph_rag_ppr_word_boundaries_and_unattributed_edges():
    graph = GraphRAG()
    graph.entities = {
        "ai": Entity(name="AI", type=EntityType.CONCEPT, description="Artificial intelligence", mentions=["d_ai-0"]),
        "go": Entity(name="Go", type=EntityType.TECHNOLOGY, description="Programming language", mentions=["d_go-0"]),
        "it": Entity(name="IT", type=EntityType.OTHER, description="Ops department", mentions=["d_it-0"]),
        "orion": Entity(name="Orion", type=EntityType.PRODUCT, description="Vehicle", mentions=["d_ok-0"]),
        "vault": Entity(name="Vault", type=EntityType.OTHER, description="Secret", mentions=["d_ok-1"]),
    }
    graph.chunk_documents = {
        "d_ai-0": "doc_ai",
        "d_go-0": "doc_go",
        "d_it-0": "doc_it",
        "d_ok-0": "doc_ok",
        "d_ok-1": "doc_ok",
    }

    # "main", "good", "with" must NOT match "ai", "go", "it"
    assert graph.ppr_retrieve("The main feature is good with speed", top_k=5) == []

    # Exact word-boundary matches DO match
    ai_hits = graph.ppr_retrieve("How does AI help here?", top_k=5)
    assert [cid for cid, _ in ai_hits] == ["d_ai-0"]

    go_hits = graph.ppr_retrieve("Building services in Go runtime", top_k=5)
    assert [cid for cid, _ in go_hits] == ["d_go-0"]

    # Unattributed relationship (empty chunk_ids) must NOT bridge under allowed_doc_ids + strict_provenance=True
    graph.relationships = [
        Relationship(
            source="Orion",
            target="Vault",
            relation="unattributed_bridge",
            weight=3.0,
            chunk_ids=[],  # unattributed!
        )
    ]
    strict_res = graph.ppr_retrieve(
        "Orion",
        top_k=5,
        allowed_doc_ids={"doc_ok"},
        strict_provenance=True,
    )
    assert [cid for cid, _ in strict_res] == ["d_ok-0"]

    # With strict_provenance=False, unattributed edge is allowed to bridge
    relaxed_res = graph.ppr_retrieve(
        "Orion",
        top_k=5,
        allowed_doc_ids={"doc_ok"},
        strict_provenance=False,
    )
    assert [cid for cid, _ in relaxed_res] == ["d_ok-0", "d_ok-1"]


# =============================================================================
# 3. Adjacent-Span Auto-Merge (HiChunk Small-to-Big)
# =============================================================================


def test_merge_adjacent_evidence_chunks_merges_valid_and_respects_boundaries(tmp_path):
    store = DocumentStore(tmp_path / "merge.db")
    try:
        doc_a_text = (
            "Section 1: Orion uses methalox propellant. "
            "Section 2: Thermal valve locks at 418K. "
            "Section 3: Emergency venting takes 12 seconds."
        )
        doc_a = store.add(title="Manual A", text=doc_a_text)
        doc_b = store.add(title="Manual B", text="Completely different document body text.")

        s1_start = 0
        s1_end = doc_a_text.index("Section 2:") - 1
        s2_start = doc_a_text.index("Section 2:")
        s2_end = doc_a_text.index("Section 3:") - 1
        s3_start = doc_a_text.index("Section 3:")
        s3_end = len(doc_a_text)

        c_other = EvidenceChunk(
            id="b-0",
            title=doc_b.title,
            snippet=doc_b.text,
            score=0.85,
            doc_id=doc_b.id,
            retrieval_rank=1,
            novelty_text=doc_b.text,
            trust_level="verified",
            start_char=0,
            end_char=len(doc_b.text),
            chunk_id="b-0",
        )
        # Put Section 2 at index 1 (rank 2, lower score) and Section 1 at index 3 (rank 3, higher score)
        c_s2 = EvidenceChunk(
            id="a-1",
            title=doc_a.title,
            snippet=doc_a_text[s2_start:s2_end],
            score=0.70,
            doc_id=doc_a.id,
            retrieval_rank=2,
            novelty_text=doc_a_text[s2_start:s2_end],
            trust_level="verified",
            start_char=s2_start,
            end_char=s2_end,
            chunk_id="a-1",
        )
        # Unverified chunk in SAME doc immediately adjacent -> must NEVER merge with verified!
        c_s3_unverified = EvidenceChunk(
            id="a-2",
            title=doc_a.title,
            snippet=doc_a_text[s3_start:s3_end],
            score=0.60,
            doc_id=doc_a.id,
            retrieval_rank=4,
            novelty_text=doc_a_text[s3_start:s3_end],
            trust_level="unverified",
            start_char=s3_start,
            end_char=s3_end,
            chunk_id="a-2",
        )
        c_s1 = EvidenceChunk(
            id="a-0",
            title=doc_a.title,
            snippet=doc_a_text[s1_start:s1_end],
            score=0.92,
            doc_id=doc_a.id,
            retrieval_rank=3,
            novelty_text=doc_a_text[s1_start:s1_end],
            trust_level="verified",
            start_char=s1_start,
            end_char=s1_end,
            chunk_id="a-0",
        )
        # Ineligible: multi-doc summary chunk + stale offset chunk
        c_derived = EvidenceChunk(
            id="comm-0",
            title="Community",
            snippet="Graph summary",
            score=0.5,
            doc_id=doc_a.id,
            source_document_ids=(doc_a.id, doc_b.id),
            trust_level="verified",
            start_char=0,
            end_char=10,
        )
        c_stale = EvidenceChunk(
            id="stale-0",
            title=doc_a.title,
            snippet="NON-VERBATIM TAMPERED TEXT",
            score=0.4,
            doc_id=doc_a.id,
            trust_level="verified",
            start_char=0,
            end_char=26,
        )

        original = [c_other, c_s2, c_s3_unverified, c_s1, c_derived, c_stale]
        merged, merged_count = merge_adjacent_evidence_chunks(original, store)

        assert merged_count == 1
        assert len(merged) == 5
        # Original order restored by minimum original_pos: c_other(0), merged_a(1), c_s3_unverified(2), c_derived(4), c_stale(5)
        assert [c.id for c in merged] == ["b-0", "a-1", "a-2", "comm-0", "stale-0"]

        merged_a = merged[1]
        # Anchor metadata comes from highest-ranked constituent (c_s2 has rank 2 < c_s1 rank 3)
        assert merged_a.id == "a-1"
        assert merged_a.retrieval_rank == 2
        # Score is max of constituents
        assert merged_a.score == pytest.approx(0.92)
        assert merged_a.start_char == s1_start
        assert merged_a.end_char == s2_end
        assert merged_a.snippet == doc_a_text[s1_start:s2_end]
        assert merged_a.novelty_text == doc_a_text[s1_start:s2_end]
        assert merged_a.trust_level == "verified"

        # Pure function: original chunks unmodified
        assert c_s2.start_char == s2_start
        assert c_s2.snippet == doc_a_text[s2_start:s2_end]

        # max_merged_chars prevents merging when combined span exceeds cap
        too_small, count_small = merge_adjacent_evidence_chunks(
            [c_s1, c_s2], store, max_merged_chars=20
        )
        assert count_small == 0
        assert len(too_small) == 2

        # max_gap_chars prevents merging when gap is too wide
        far_chunks = [c_s1, EvidenceChunk(
            id="a-2-v",
            title=doc_a.title,
            snippet=doc_a_text[s3_start:s3_end],
            score=0.6,
            doc_id=doc_a.id,
            retrieval_rank=4,
            novelty_text=doc_a_text[s3_start:s3_end],
            trust_level="verified",
            start_char=s3_start,
            end_char=s3_end,
            chunk_id="a-2-v",
        )]
        no_gap_merge, gap_count = merge_adjacent_evidence_chunks(
            far_chunks, store, max_gap_chars=5
        )
        assert gap_count == 0
        assert len(no_gap_merge) == 2
    finally:
        store.close()


# =============================================================================
# 4. Bounded Local find_in_doc / open_span Bridge Pass
# =============================================================================


def test_span_bridge_extracts_probes_opens_clean_spans_and_enforces_bounds(tmp_path):
    store = DocumentStore(tmp_path / "bridge.db")
    try:
        doc_allowed = store.add(
            title="Thermal Runbook",
            text=(
                "Overview: The Orion spacecraft uses cryogenic fuel lines.\n\n"
                "Appendix A: When fault code ERR-418 triggers under v2.4.1 firmware, "
                "the \"primary bypass valve\" automatically shuts within 150ms to prevent overpressure.\n\n"
                "Appendix B: Standard maintenance occurs every 90 days."
            ),
        )
        doc_withheld = store.add(
            title="Restricted Notes",
            text="Secret memo: ERR-418 override key is 999999 for primary bypass valve.",
        )
        doc_huge = store.add(
            title="Huge Log",
            text=("x" * 205_000) + "ERR-418 hidden beyond 200K scan cap.",
        )

        # Current chunk only covers Overview (misses ERR-418, v2.4.1, "primary bypass valve")
        overview_end = doc_allowed.text.index("\n\n")
        existing = [
            EvidenceChunk(
                id=f"{doc_allowed.id}-0",
                title=doc_allowed.title,
                snippet=doc_allowed.text[:overview_end],
                score=0.9,
                doc_id=doc_allowed.id,
                retrieval_rank=1,
                novelty_text=doc_allowed.text[:overview_end],
                trust_level="verified",
                start_char=0,
                end_char=overview_end,
                chunk_id=f"{doc_allowed.id}-0",
            )
        ]

        query = 'What happens when "primary bypass valve" hits ERR-418 on v2.4.1?'
        probes = extract_missing_probes(query, existing, missing_aspects=["150ms"])
        assert "primary bypass valve" in probes
        assert "ERR-418" in probes
        assert "v2.4.1" in probes
        assert "150ms" in probes
        # "Orion" is already in existing chunk -> should not be probed
        assert "Orion" not in probes

        t0 = time.perf_counter()
        bridges = find_bridge_spans(
            query,
            existing,
            store,
            allowed_doc_ids={doc_allowed.id, doc_withheld.id, doc_huge.id},
            is_withheld=lambda did: did == doc_withheld.id,
            missing_aspects=["150ms"],
            max_candidate_docs=6,
            max_bridge_chunks=3,
            window_chars=120,
            max_span_chars=400,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < 50.0  # well under budget even on cold CI
        assert len(bridges) == 1
        bridge = bridges[0]
        assert bridge.doc_id == doc_allowed.id
        assert bridge.retrieval_rank is None
        assert bridge.start_char is not None and bridge.end_char is not None
        assert doc_allowed.text[bridge.start_char : bridge.end_char] == bridge.snippet
        assert bridge.novelty_text == bridge.snippet
        assert "ERR-418" in bridge.snippet
        assert "150ms" in bridge.snippet
        # Withheld doc and >200K offset doc were NOT leaked
        assert all(b.doc_id != doc_withheld.id for b in bridges)
        assert all(b.doc_id != doc_huge.id for b in bridges)

        # If the bridge span is already contained in existing chunks, nothing is emitted
        bridges_after = find_bridge_spans(
            query,
            existing + bridges,
            store,
            allowed_doc_ids={doc_allowed.id},
            missing_aspects=["150ms"],
        )
        assert bridges_after == []

        # Cancellation halts immediately
        cancelled = find_bridge_spans(
            query,
            existing,
            store,
            allowed_doc_ids={doc_allowed.id},
            is_cancelled=lambda: True,
        )
        assert cancelled == []

        # open_span respects clean boundaries and max_span_chars
        sample = "First sentence here. Second target sentence with CODE-99 inside. Third sentence."
        idx = sample.index("CODE-99")
        s, e = open_span(sample, idx, idx + 7, window_chars=30, max_span_chars=60)
        assert 0 <= s <= idx and idx + 7 <= e <= len(sample)
        assert e - s <= 60
        assert "CODE-99" in sample[s:e]
    finally:
        store.close()


# =============================================================================
# 5. Cleanups: persistence.py, documents.py, cache_routes.py
# =============================================================================


def test_persistence_set_many_length_check_and_delete_index_missing_ok(tmp_path):
    cache = DiskEmbeddingCache(CacheConfig(db_path=tmp_path / "emb.db"))
    try:
        with pytest.raises(ValueError, match="Mismatched"):
            cache.set_many(["a", "b"], [[1.0, 2.0]], model="m")
    finally:
        cache.close()

    persistence = IndexPersistence(tmp_path / "indexes")
    # Calling delete_index when no files exist succeeds cleanly without FileNotFoundError
    persistence.delete_index("nonexistent_index")
    persistence.delete_index("nonexistent_index")


def test_document_store_close_is_idempotent_and_checkpoints_wal(tmp_path):
    db_path = tmp_path / "close_test.db"
    store = DocumentStore(db_path)
    store.add(title="Doc 1", text="Hello WAL checkpoint")
    store.close()
    # Second close is a safe no-op
    store.close()
    assert store._conn is None

    # Data remains intact on reopen
    reopened = DocumentStore(db_path)
    try:
        assert len(reopened.list()) == 1
        assert reopened.list()[0].title == "Doc 1"
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_cache_rebuild_syncs_orchestrator_and_clears_query_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    close_disk_caches()
    try:
        cache_mgr = get_cache_manager()
        cache_mgr.queries.set("q1", {"answer": "stale"})
        disk_qc = get_disk_query_cache()
        disk_qc.set("q1", {"answer": "stale-disk"}, corpus_version="v1")

        assert cache_mgr.queries.get("q1") is not None
        assert disk_qc.get("q1", corpus_version="v1") is not None

        events: list[str] = []

        class FakeRetrieval:
            _chunks = [("d1", None)]
            hurry = nullcontext

            def clear_cache(self, include_disk: bool = True):
                events.append(f"clear:{include_disk}")

            def build(self):
                events.append("build")

            def get_corpus_version(self) -> str:
                return "v2"

        class FakeOrchestrator:
            def sync_derived_from_retriever(self):
                events.append("sync_derived")

        fake_container = SimpleNamespace(
            retrieval_engine=FakeRetrieval(),
            orchestrator=FakeOrchestrator(),
        )
        fake_request = SimpleNamespace(
            headers={},
            client=SimpleNamespace(host="127.0.0.1"),
            state=SimpleNamespace(),
        )

        monkeypatch.setattr(cache_routes.audit_trail, "record", lambda *a, **k: None)

        resp = await cache_routes.rebuild_index(fake_request, container=fake_container)
        assert resp == {"status": "rebuilt", "chunk_count": 1, "corpus_version": "v2"}
        assert events == ["clear:True", "build", "sync_derived"]
        assert cache_mgr.queries.get("q1") is None
        assert disk_qc.get("q1", corpus_version="v1") is None
    finally:
        close_disk_caches()
