"""Tests for Milvus Vector Store module.

Tests cover:
- Mock-based search tests (without actual Milvus connection)
"""

from app.core.binary_vector_store import (
    MilvusChunk,
    MilvusConfig,
    MilvusVectorStore,
)


class TestBinaryVectorStoreSearch:
    """Integration tests for the pure Python binary vector store."""

    def test_insert_and_search(self):
        store = MilvusVectorStore(embedding_dim=8)
        store.connect()
        store.create_collection()

        # Insert chunks with embeddings
        chunks = [
            MilvusChunk(
                doc_id="doc1",
                chunk_id="doc1-0",
                source="test.txt",
                text="First chunk about cats",
                embedding=[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
            ),
            MilvusChunk(
                doc_id="doc1",
                chunk_id="doc1-1",
                source="test.txt",
                text="Second chunk about dogs",
                embedding=[-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
            ),
            MilvusChunk(
                doc_id="doc2",
                chunk_id="doc2-0",
                source="test2.txt",
                text="Third chunk about cats and dogs",
                embedding=[1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
            ),
        ]

        ids = store.insert(chunks)
        assert len(ids) == 3
        store.build_index()

        # Search with query similar to first chunk
        query = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
        results = store.search(query, top_k=2)

        assert len(results) == 2
        # First result should be exact match (distance 0)
        assert results[0].chunk_id == "doc1-0"
        assert results[0].distance == 0.0
        assert results[0].score == 1.0

    def test_search_with_filter(self):
        store = MilvusVectorStore(embedding_dim=8)
        store.connect()
        store.create_collection()

        chunks = [
            MilvusChunk(
                doc_id="doc1",
                chunk_id="doc1-0",
                source="test.txt",
                text="Doc1 chunk",
                embedding=[1.0] * 8,
            ),
            MilvusChunk(
                doc_id="doc2",
                chunk_id="doc2-0",
                source="test2.txt",
                text="Doc2 chunk",
                embedding=[1.0] * 8,
            ),
        ]

        store.insert(chunks)
        store.build_index()

        # Search with filter
        results = store.search([1.0] * 8, top_k=5, filter_expr='doc_id == "doc2"')

        assert len(results) == 1
        assert results[0].doc_id == "doc2"

    def test_search_binary_scans_matching_documents_once(self, monkeypatch):
        store = MilvusVectorStore(embedding_dim=8)
        store.connect()
        store.create_collection()
        store.insert(
            [
                MilvusChunk(
                    doc_id="doc1",
                    chunk_id="c1",
                    source="",
                    text="",
                    embedding=[1.0] * 8,
                ),
                MilvusChunk(
                    doc_id="doc2",
                    chunk_id="c2",
                    source="",
                    text="",
                    embedding=[-1.0] * 8,
                ),
                MilvusChunk(
                    doc_id="doc3",
                    chunk_id="c3",
                    source="",
                    text="",
                    embedding=[1.0] * 8,
                ),
            ]
        )
        store.build_index()

        calls = []
        original = store._hamming_distance_batch

        def count_call(query, vectors):
            calls.append(vectors.shape[0])
            return original(query, vectors)

        monkeypatch.setattr(store, "_hamming_distance_batch", count_call)

        results = store.search_binary(
            b"\xff", top_k=5, document_ids=["doc1", "doc2", "missing"]
        )

        assert len(results) == 2
        assert {result.doc_id for result in results} == {"doc1", "doc2"}
        assert calls == [2]

    def test_delete_by_doc_id(self):
        store = MilvusVectorStore(embedding_dim=8)
        store.connect()
        store.create_collection()

        chunks = [
            MilvusChunk(
                doc_id="doc1", chunk_id="c1", source="", text="", embedding=[1.0] * 8
            ),
            MilvusChunk(
                doc_id="doc1", chunk_id="c2", source="", text="", embedding=[1.0] * 8
            ),
            MilvusChunk(
                doc_id="doc2", chunk_id="c3", source="", text="", embedding=[1.0] * 8
            ),
        ]

        store.insert(chunks)
        assert store.count() == 3

        deleted = store.delete_by_doc_id("doc1")
        assert deleted == 2
        assert store.count() == 1


class TestMilvusStorePersistence:
    def test_save_and_load_persistence(self, tmp_path):
        persist_file = tmp_path / "store_index.json"
        config = MilvusConfig(persist_path=str(persist_file))

        store1 = MilvusVectorStore(config=config, embedding_dim=8)
        store1.connect()
        store1.create_collection()

        chunks = [
            MilvusChunk(
                doc_id="doc1",
                chunk_id="c1",
                source="src1",
                text="text 1",
                metadata={"key": "val1"},
                embedding=[1.0] * 8,
            ),
            MilvusChunk(
                doc_id="doc2",
                chunk_id="c2",
                source="src2",
                text="text 2",
                metadata={"key": "val2"},
                embedding=[-1.0] * 8,
            ),
        ]
        store1.insert(chunks)
        assert store1.count() == 2
        store1.disconnect()
        assert persist_file.exists()

        # Load store from persisted JSON file
        store2 = MilvusVectorStore(config=config, embedding_dim=8)
        store2.connect()
        assert store2.count() == 2

        results = store2.search(query_embedding=[1.0] * 8, top_k=2)
        assert len(results) == 2
        assert results[0].doc_id == "doc1"
        assert results[0].metadata == {"key": "val1"}

        # Confirm the file is valid JSON and not pickle
        import json

        with open(persist_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "chunks" in data
        assert len(data["chunks"]) == 2
        assert "bq_vector" in data["chunks"][0]
