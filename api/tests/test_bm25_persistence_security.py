from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from app.core.chunking import Chunk
from app.core.persistence import IndexMetadata, IndexPersistence


def test_delete_index_cleans_json_and_pkl_files(tmp_path):
    persistence = IndexPersistence(base_path=tmp_path)
    index_name = "test_delete"

    json_bm25 = tmp_path / f"{index_name}_bm25.json"
    json_tokenized = tmp_path / f"{index_name}_tokenized.json"
    legacy_pkl_bm25 = tmp_path / f"{index_name}_bm25.pkl"

    json_bm25.write_text("{}")
    json_tokenized.write_text("[]")
    legacy_pkl_bm25.write_text("dummy")

    persistence.delete_index(index_name)

    assert not json_bm25.exists()
    assert not json_tokenized.exists()
    assert not legacy_pkl_bm25.exists()


def test_legacy_pickle_fallback_rebuilds_without_unpickling(tmp_path):
    """An old pickle file is never opened. The engine builds its keyword index from the passages."""
    from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
    from app.core.documents import Document

    index_name = "test_legacy"

    legacy_pkl_bm25 = tmp_path / f"{index_name}_bm25.pkl"
    legacy_pkl_bm25.write_text("malicious pickle data")

    mock_doc_store = MagicMock()
    mock_doc_store.list.return_value = [
        Document("doc1", "Python", "Python search index", {}),
        Document("doc2", "Sparse", "BM25 sparse retrieval", {}),
    ]
    engine = HybridRetrievalEngine(
        documents=mock_doc_store, config=HybridConfig(embedding_model="", use_reranking=False), persist_path=str(tmp_path)
    )
    c1 = Chunk(text="Python search index", index=0, start_char=0, end_char=19)
    c2 = Chunk(text="BM25 sparse retrieval", index=1, start_char=0, end_char=21)
    engine._chunks = [("doc1", c1), ("doc2", c2)]

    # Mock index validity and dense index loading so load_index proceeds to sparse index section
    dummy_embeddings = np.zeros((2, 384))
    with (
        patch("app.core.persistence.IndexPersistence.is_valid", return_value=True),
        patch(
            "app.core.persistence.IndexPersistence.load_dense_index"
        ) as mock_load_dense,
    ):
        mock_load_dense.return_value = (
            dummy_embeddings,
            [("doc1", c1), ("doc2", c2)],
            IndexMetadata(
                corpus_version="v1", config_hash="h", chunk_count=2, created_at=1.0
            ),
        )
        with patch("pickle.load") as mock_pickle_load:
            engine.load_index(index_name)
            assert mock_pickle_load.call_count == 0

    assert engine._bm25 is not None
    scores = engine._bm25.get_scores(["python"])
    assert len(scores) == 2


def test_an_old_file_that_cannot_be_deleted_is_logged_and_does_not_stop_the_rest(tmp_path, monkeypatch, caplog):
    persistence = IndexPersistence(tmp_path)
    stuck, other = tmp_path / "main_bm25.json", tmp_path / "main_bm25.pkl"
    stuck.write_text("{}")
    other.write_text("old")
    unlink = Path.unlink

    def refuse(path, missing_ok=False):
        if path == stuck:
            raise PermissionError("read-only folder")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    persistence.remove_legacy_sparse_files("main")

    assert not other.exists()
    assert str(stuck) in caplog.text
