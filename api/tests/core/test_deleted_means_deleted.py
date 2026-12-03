"""A deleted document leaves no copy of its text in the index files (#173)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.core.cache import CacheManager
from app.core.documents import DocumentStore
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.persistence import IndexPersistence

MARKER = "DELETED-MARKER-5521"


class OnesEmbedder:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 8), dtype=np.float32)


def _engine(tmp_path: Path, store: DocumentStore) -> HybridRetrievalEngine:
    engine = HybridRetrievalEngine(
        store,
        HybridConfig(embedding_model="", use_reranking=False),
        persist_path=str(tmp_path / "indexes"),
    )
    engine._cache_manager = CacheManager()
    engine._embedder = OnesEmbedder()
    return engine


def _files_holding(directory: Path, text: str) -> list[str]:
    return sorted(
        path.name for path in directory.rglob("*")
        if path.is_file() and text in path.read_text(encoding="utf-8", errors="ignore")
    )


def test_deleting_the_last_document_removes_its_text_from_the_index_files(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "documents.db")
    doc = store.add(title="Only", text=f"The vault code is {MARKER} and nobody else knows it.")
    engine = _engine(tmp_path, store)
    engine.build()
    assert _files_holding(tmp_path / "indexes", MARKER), "the index was saved with the text"

    store.delete(doc.id)
    engine.build()

    assert _files_holding(tmp_path / "indexes", MARKER) == []


def test_a_full_rebuild_drops_graph_and_tree_files_built_from_deleted_text(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "documents.db")
    gone = store.add(title="Gone", text=f"Gone holds {MARKER}.")
    store.add(title="Kept", text="Kept holds ordinary text about shelving.")
    engine = _engine(tmp_path, store)
    engine.build()
    indexes = tmp_path / "indexes"
    # Graph and tree files an earlier build wrote from the document's text.
    (indexes / "default_graph.json").write_text(f'{{"summary": "{MARKER}"}}', encoding="utf-8")
    (indexes / "default_graph_metadata.json").write_text("{}", encoding="utf-8")
    (indexes / "default_trees.json").write_text(f'{{"{gone.id}": "{MARKER}"}}', encoding="utf-8")
    (indexes / "default_trees_metadata.json").write_text("{}", encoding="utf-8")

    store.delete(gone.id)
    engine.build()

    assert _files_holding(indexes, MARKER) == []


def test_delete_index_removes_graph_and_tree_files(tmp_path: Path) -> None:
    persistence_dir = tmp_path / "indexes"
    index = IndexPersistence(persistence_dir)
    for name in ("default_graph.json", "default_graph_metadata.json",
                 "default_trees.json", "default_trees_metadata.json"):
        (persistence_dir / name).write_text(MARKER, encoding="utf-8")

    index.delete_index("default")

    assert sorted(path.name for path in persistence_dir.iterdir()) == []


def test_a_failed_mutation_marker_after_a_delete_still_drops_the_document(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    store = DocumentStore(tmp_path / "documents.db")
    doc = store.add(title="Memo", text=f"{MARKER} shelving rules.")

    def fail() -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "_touch_mutation", fail)
    # The row is gone once the delete commits; the caller goes on to clean up after it.
    store.delete(doc.id)

    assert store.get(doc.id) is None
    assert store.get_by_title("Memo") is None


def test_a_failed_mutation_marker_after_deleting_everything_still_drops_the_documents(
    tmp_path: Path, monkeypatch,
) -> None:
    import sqlite3

    store = DocumentStore(tmp_path / "documents.db")
    store.add(title="Memo", text=f"{MARKER} shelving rules.")

    def fail() -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "_touch_mutation", fail)
    store.clear()

    assert store.list() == []
    assert store.get_by_title("Memo") is None
