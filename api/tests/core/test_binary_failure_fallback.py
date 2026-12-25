"""Optional binary-store failures must preserve coherent float evidence."""

import numpy as np
import pytest

from app.core.binary_vector_store import MilvusVectorStore
from app.core.bq_hybrid_retrieval import BQHybridRetrievalEngine
from app.core.bq_retrieval import BQRetrievalConfig, RetrievalModeV2
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.hybrid_retrieval import HybridConfig


class NumericalEmbedder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 8), dtype=np.float32)


def make_binary_engine(tmp_path, text="Orion launch date is October 11.", strategy=ChunkingStrategy.FIXED, chunk_size=400):
    store = DocumentStore(tmp_path / "documents.db")
    doc = store.add(title="Approved launch", text=text)
    engine = BQHybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, chunking_strategy=strategy, chunk_size=chunk_size,
    ), BQRetrievalConfig(default_mode=RetrievalModeV2.BINARY, fallback_enabled=False),
        persist_path=str(tmp_path / "indexes"))
    engine._cache_manager = CacheManager()
    engine._embedder = NumericalEmbedder()
    engine.build()
    return engine, doc


STORE_FAILURES = [
    (operation, method)
    for operation in ("build", "load", "configuration", "query")
    for method in ("connect", "clear", "bulk_insert", "build_index")
] + [("incremental", method)
     for method in ("connect", "delete_by_doc_id", "bulk_insert", "build_index")]


@pytest.mark.parametrize("operation, method", STORE_FAILURES)
@pytest.mark.asyncio
async def test_optional_binary_failure_keeps_float_index_and_fallback(tmp_path, monkeypatch, operation, method):
    engine, doc = make_binary_engine(tmp_path)
    if method != "delete_by_doc_id":
        engine._bq_store = None
        engine._bq_initialized = False
        engine._bq_ready = False
    failures = []

    def fail_store_operation(*args, **kwargs):
        failures.append(method)
        raise RuntimeError(f"synthetic binary {method} failure")

    monkeypatch.setattr(MilvusVectorStore, method, fail_store_operation)
    raised = None
    try:
        if operation == "build":
            engine.build()
        elif operation == "load":
            assert engine.load_index()
        elif operation == "incremental":
            doc.text = "Orion launch date is October 12."
            engine._docs.upsert(doc)
            engine.index_documents([doc])
        elif operation == "configuration":
            engine.set_bq_config(engine._bq_config)
        else:
            await engine.query("orion launch")
    except RuntimeError as error:
        raised = error

    assert failures, "The injected optional-store failure was not exercised"
    assert engine.get_chunk_records(), "Healthy base chunks were discarded by optional binary failure"
    assert engine._bm25 is not None and engine._embeddings is not None
    assert engine._tokenized_corpus == [engine._tokenize(chunk.text) for _, chunk in engine.get_chunk_records()]
    assert raised is None
    assert not engine._bq_ready and engine._last_bq_error
    results = await engine.query("orion launch", routing_params={"retrieval_mode": "float32"})
    assert results and results[0].chunk_text == doc.text
    if method != "delete_by_doc_id":
        fallback = await engine.query("orion launch")
        assert fallback and fallback[0].retrieval_method != "binary"
        assert fallback[0].chunk_text == doc.text


@pytest.mark.parametrize("failure", ["bulk_insert", "quantization"])
@pytest.mark.parametrize("empty_replacement", [False, True])
@pytest.mark.asyncio
async def test_incremental_recovery_rebuilds_all_binary_evidence(tmp_path, monkeypatch, failure, empty_replacement):
    engine, first = make_binary_engine(tmp_path)
    second = engine._docs.add(title="Beta", text="Beta deployment approved Tuesday.")
    engine.build()

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic optional binary failure")

    with monkeypatch.context() as patch:
        if failure == "bulk_insert":
            patch.setattr(MilvusVectorStore, "bulk_insert", unavailable)
        else:
            patch.setattr("app.core.bq_hybrid_retrieval.batch_float32_to_binary", unavailable)
        first.text = "Orion launch date is October 12."
        engine._docs.upsert(first)
        engine.index_documents([first])
    assert not engine._bq_ready
    # A caught quantization error retains an initialized but incomplete handle;
    # a store-operation failure discards it. Neither can accept subset updates.
    assert (engine._bq_store is None) == (failure == "bulk_insert")

    second.text = "" if empty_replacement else "Beta deployment approved Thursday."
    engine._docs.upsert(second)
    engine.index_documents([second])

    assert engine._bq_ready
    first_results = await engine.query("orion launch", document_ids=[first.id])
    assert first_results and first_results[0].retrieval_method == "binary"
    assert first_results[0].chunk_text == first.text
    second_results = await engine.query("beta deployment", document_ids=[second.id])
    if empty_replacement:
        assert second_results == []
    else:
        assert second_results and second_results[0].retrieval_method == "binary"
        assert second_results[0].chunk_text == second.text


@pytest.mark.parametrize("strategy", [ChunkingStrategy.FIXED, ChunkingStrategy.SEMANTIC])
@pytest.mark.asyncio
async def test_long_binary_chunk_preserves_exact_source_span(tmp_path, strategy):
    text = "Orion launch date is October 11. " + "Longterm " * 8000
    engine, doc = make_binary_engine(tmp_path, text=text, strategy=strategy, chunk_size=100_000)
    assert len(engine.get_chunk_records()[0][1].text) > 65535

    results = await engine.query("orion launch", top_k=1)

    assert results, "A valid oversized stored chunk must not be mistaken for a source edit"
    assert results[0].retrieval_method == "binary"
    assert doc.text[results[0].start_char:results[0].end_char] == results[0].chunk_text
    assert len(results[0].chunk_text) > 65535
    doc.text = doc.text[:-20] + "Changed source tail."
    engine._docs.upsert(doc)
    assert await engine.query("orion launch") == []


@pytest.mark.asyncio
async def test_failed_base_build_still_clears_partial_index(tmp_path, monkeypatch):
    from app.core.chunking import FixedChunker

    engine, _ = make_binary_engine(tmp_path)
    engine._docs.add(title="Other", text="Unrelated pottery notes.")

    class FailingChunker:
        calls = 0

        def chunk(self, text):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("synthetic base indexing failure")
            return FixedChunker().chunk(text)

    monkeypatch.setattr("app.core.hybrid_retrieval.get_chunker", lambda **kwargs: FailingChunker())
    with pytest.raises(RuntimeError, match="base indexing failure"):
        engine.build()
    assert engine.get_chunk_records() == []
    assert engine._bm25 is engine._embeddings is None
    assert not engine._bq_ready


def test_deleting_the_last_document_empties_the_binary_store(tmp_path):
    engine, doc = make_binary_engine(tmp_path)
    assert engine._bq_store is not None and engine._bq_store._chunks

    engine._docs.delete(doc.id)
    engine.build()

    assert engine._bq_store._chunks == []


def test_turning_binary_retrieval_off_empties_the_binary_store(tmp_path):
    engine, _ = make_binary_engine(tmp_path)
    store = engine._bq_store
    assert store is not None and store._chunks

    engine._bq_config = BQRetrievalConfig(default_mode=RetrievalModeV2.FLOAT32, fallback_enabled=False)
    engine._bq_enabled = False
    engine.build()

    assert store._chunks == []
