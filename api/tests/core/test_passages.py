"""An uploaded text is stored as read and cut once. Texts stored before that keep working."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from app.core.chunking import Chunk, ChunkingStrategy, get_chunker
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.ingest import IngestPipeline
from app.core.passages import STORED_AS_READ, cut_passages, repeat_table_heads, searched_text

OLD = json.loads((Path(__file__).resolve().parents[1] / "fixtures" / "stored_before_one_cut.json").read_text())
READ: str = OLD["read"]
WORDS = re.compile(r"\w+")


class Embedder:
    """Remembers what it was asked to read."""

    supports_semantic_chunking = False

    def __init__(self) -> None:
        self.read: list[str] = []

    def encode(self, texts, **_):
        self.read += [texts] if isinstance(texts, str) else list(texts)
        return np.ones((1 if isinstance(texts, str) else len(texts), 4), dtype=np.float32)


@pytest.fixture
def engine(tmp_path):
    store = DocumentStore(tmp_path / "documents.db")

    def make() -> HybridRetrievalEngine:
        made = HybridRetrievalEngine(store, HybridConfig(embedding_model="", use_reranking=False, chunking_strategy=ChunkingStrategy.SEMANTIC),
                                     persist_path=tmp_path / "indexes")
        made._embedder = Embedder()
        return made

    yield make
    store.close()


def _cut(text: str, metadata: dict | None = None, target: int = 400) -> list[Chunk]:
    return cut_passages(Document("d", "Harbour", text, metadata or {STORED_AS_READ: "true"}), get_chunker("semantic", target_size=target), target)


def test_an_upload_is_stored_as_read_and_embedded_about_once(engine):
    search = engine()
    result = IngestPipeline(search._docs, search).ingest_text("harbour.md", READ, {"filename": "harbour.txt"}, sync=True)
    stored = search._docs.get(result.document_id)
    assert stored.text == repeat_table_heads(READ, 400) and "Document:" not in stored.text
    chunks = [chunk for _, chunk in search.get_chunk_records()]
    assert result.chunk_count == len(chunks) == len(search._embedder.read)
    # One sentence of overlap, the titles and the table heads. Before, it was about five times the text.
    assert sum(map(len, search._embedder.read)) < 2 * len(READ)
    assert all(stored.text[chunk.start_char:chunk.end_char] == chunk.text for chunk in chunks)
    assert set(WORDS.findall(READ)) == set(WORDS.findall(" ".join(chunk.text for chunk in chunks)))


def test_title_and_section_are_searched_but_not_quoted():
    fees = next(chunk for chunk in _cut(READ) if "Late fees are" in chunk.text)
    assert fees.metadata["lead"].splitlines()[0] == "Harbour handbook"
    assert searched_text(fees).startswith("Harbour handbook\n") and fees.text == READ[fees.start_char:fees.end_char]
    assert searched_text(Chunk("As before.", 0, 0, 10)) == "As before."


def test_a_question_with_a_word_that_only_the_title_has_finds_the_passage(engine):
    search = engine()
    for name in ("Quay", "Pier", "Gate"):
        search._docs.add(title=name, text=f"# {name}\n\n" + "Nothing about it here. " * 60, metadata={STORED_AS_READ: "true"})
    doc = search._docs.add(title="Lighthouse", text="# Lighthouse\n\n" + "The lamp is lit at dusk by the keeper. " * 30, metadata={STORED_AS_READ: "true"})
    search.build()
    last = len(search._chunks) - 1
    assert search._chunks[last][0] == doc.id and "Lighthouse" not in search._chunks[last][1].text
    assert last in {idx for idx, _ in search._sparse_search("lighthouse", 50)}


def test_rows_of_a_long_table_stay_whole_and_name_their_columns():
    rows = [chunk for chunk in _cut(repeat_table_heads(READ, 400)) if "euros |" in chunk.text]
    assert len(rows) > 1 and all(chunk.text.startswith("| Boat | Summer fee | Winter fee |\n| --- |") for chunk in rows)
    assert all(line.count("|") == 4 for chunk in rows for line in chunk.text.splitlines())
    assert sorted(int(n) for chunk in rows for n in re.findall(r"Berth (\d+)", chunk.text)) == list(range(1, 13))
    assert repeat_table_heads("No table | here.\nOnly a line.", 400) == "No table | here.\nOnly a line."


def test_a_text_stored_before_is_cut_without_the_lines_that_were_added():
    chunks = _cut(OLD["stored"], OLD["metadata"])
    assert all(OLD["stored"][chunk.start_char:chunk.end_char] == chunk.text for chunk in chunks)
    assert not any(line in chunk.text for chunk in chunks for line in ("Document: ", "Section: ", "Key topics:"))
    assert set(WORDS.findall(READ)) <= set(WORDS.findall(" ".join(chunk.text for chunk in chunks)))
    assert next(chunk for chunk in chunks if "red flag" in chunk.text).metadata["lead"] == "Harbour handbook\nStorms"
    plain = _cut("[Document: notes.txt] [Date: 2026-12-02]\nFirst part.\n\n[Document: notes.txt] [Date: 2026-12-02]\nSecond part.", {"a": "b"})
    assert [(chunk.text, chunk.metadata["lead"]) for chunk in plain] == [("First part.", "notes.txt"), ("Second part.", "notes.txt")]


def test_a_new_text_that_looks_like_an_old_one_loses_nothing():
    text = "Document: Offer\nSection: Price\n---\nThe price is 40 euros."
    assert "Document: Offer" in _cut(text)[0].text


def test_a_library_from_before_opens_without_embedding_anything_again(engine, monkeypatch):
    old = engine()
    old._docs.add(title="Harbour", text=OLD["stored"], metadata=OLD["metadata"])
    with monkeypatch.context() as before:  # the index as an older version wrote it
        before.setattr("app.core.hybrid_retrieval.cut_passages", lambda doc, chunker, _: chunker.chunk(doc.text))
        old.build()
        assert old.save_index()
    passages = [chunk.text for _, chunk in old.get_chunk_records()]

    new = engine()
    assert new.load_index()
    assert [chunk.text for _, chunk in new.get_chunk_records()] == passages and new._embedder.read == []
    added = new._docs.add(title="Later", text=(crane := "The new crane at the far end of the northern quay lifts twelve tons, twice as much as the crane that it replaced."), metadata={STORED_AS_READ: "true"})
    new.index_documents([added])
    assert len(new._embedder.read) == 1 and len(new._embeddings) == len(passages) + 1
    assert new.save_index()
    again = engine()
    assert again.load_index() and again._embedder.read == []
    assert [searched_text(chunk) for _, chunk in again.get_chunk_records()] == [*passages, f"Later\n{crane}"]


def test_a_client_cannot_say_how_its_text_was_stored(engine):
    search = engine()
    pipeline = IngestPipeline(search._docs, search)
    assert STORED_AS_READ not in pipeline._prepare_metadata({STORED_AS_READ: "no", "author": "A"})


def test_long_rows_and_odd_tables_end_and_keep_every_word():
    text = "Before.\n| A | B |\n|---|---|\n| " + "word " * 900 + "|\n| x | y |\n\n| A | B |\n|---|---|\nAfter | that\nPlain line."
    for stored in (text, repeat_table_heads(text, 200), text.replace("\n", "\r\n")):
        chunks = _cut(stored, target=200)
        assert max(len(chunk.text) for chunk in chunks) <= 200
        assert sum(chunk.text.count("word") for chunk in chunks) == 900
        assert {"Before", "After", "Plain", "x", "y"} <= set(WORDS.findall(" ".join(chunk.text for chunk in chunks)))


def test_settings_offer_a_rebuild_only_for_an_index_with_the_old_lines(engine):
    search = engine()
    old = search._docs.add(title="Harbour", text=OLD["stored"], metadata=OLD["metadata"])
    search._docs.add(title="By chance", text="Document: Lease\n---\nThe rent is paid each month. " * 20, metadata={STORED_AS_READ: "true"})
    search.build()
    assert not search.indexed_by_older_version()
    # The index as the older version left it: the first passage begins with the added lines.
    search._chunks[0] = (old.id, Chunk(OLD["stored"][:300], 0, 0, 300))
    assert search.indexed_by_older_version() and search.rebuild_seconds() >= 0
    search.clear_cache()
    search.build()
    assert not search.indexed_by_older_version()
    search._embedder = None
    assert search.rebuild_seconds() is None
