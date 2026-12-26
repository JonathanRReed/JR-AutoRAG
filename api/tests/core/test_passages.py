"""An uploaded text is stored as read and cut once. Texts stored before that keep working."""

import json
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from app.core.chunking import Chunk, ChunkingStrategy, get_chunker
from app.core.documents import Document, DocumentStore
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine, RemoteEmbeddingClient
from app.core.ingest import IngestPipeline
from app.core.added_lines import STORED_AS_READ, AddedLines, added_lines
from app.core.passages import cut_passages, repeat_table_heads, searched_text, table_length
from app.schemas.config import AppConfig, RetrievalDefaults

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
    assert stored.text == repeat_table_heads(READ, table_length(400)) and "Document:" not in stored.text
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


def test_a_table_of_up_to_two_passage_lengths_stays_whole():
    rows = [f"| Berth {n} | {n}0 euros |" for n in range(40)]
    table = "| Berth | Fee |\n| --- | --- |\n" + "\n".join(rows[:30])
    assert 700 < len(table) < 800
    assert [chunk.text for chunk in _cut(f"The fees.\n\n{table}\n\nThe end.")] == ["The fees.", table, "The end."]
    longer = [chunk.text for chunk in _cut(table + "\n" + "\n".join(rows[30:])) if "|" in chunk.text]
    assert len(longer) == 2 and max(map(len, longer)) <= 800


def test_a_text_stored_before_is_cut_without_the_lines_that_were_added():
    chunks = _cut(OLD["stored"], OLD["metadata"])
    assert all(OLD["stored"][chunk.start_char:chunk.end_char] == chunk.text for chunk in chunks)
    assert not any(line in chunk.text for chunk in chunks for line in ("Document: ", "Section: ", "Key topics:"))
    assert set(WORDS.findall(READ)) <= set(WORDS.findall(" ".join(chunk.text for chunk in chunks)))
    assert next(chunk for chunk in chunks if "red flag" in chunk.text).metadata["lead"] == "Harbour handbook\nStorms"
    head = "[Document: Harbour] [Date: 2026-12-02] [Author: K. [Kay] Lamb]\n"
    plain = _cut(f"{head}First part.\n\n{head}Second part.", {"a": "b"})
    assert [(chunk.text, chunk.metadata["lead"]) for chunk in plain] == [("First part.", "Harbour"), ("Second part.", "Harbour")]


def _before(title: str, *pieces: str) -> str:
    """A text as an older version stored it."""
    def said(piece: str) -> str:
        first = re.split(r"[.!?]+", piece.strip())[0].strip()
        first = first[:97] + "..." if len(first) > 100 else first
        names = list(dict.fromkeys(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", piece)))[:3]
        return f"{first}. Key topics: {', '.join(names)}" if names and first else first or piece[:100] + "..." * (len(piece) > 100)
    return "\n\n".join(f"Document: {title}\nSection: Part\nContext: {said(piece)}\n---\n{piece}" for piece in pieces)


LEASE = "Document: Lease agreement\nSection: Rent\nContext: signed in May\n---\nThe rent is 900 euros."


@pytest.mark.parametrize("piece", [
    LEASE,
    LEASE.replace("\n", "\r\n"),
    f"The papers follow.\n\n{LEASE}",
    f"The papers follow.\r\n\r\nDocument: Deed\r\n---\r\nIt was signed.\n\n{LEASE.replace('Lease agreement', 'Harbour')}",
    "---\ntitle: Lamp rules\nowner: Kay\n---\n\nThe lamp is lit at dusk.",
    "Lamp rules\n---\nThe lamp is lit at dusk",
    "Lamp rules\n---",
    "---\n---\n" + "a long line without an end " * 9,
    "... and so on",
    "!" * 130,
    "[Document: Deed]\nIt was signed.",
    "\n".join(f"Anna Bell{'abcdefghij'[n % 10]}" for n in range(500)),
])
def test_of_an_old_text_only_the_added_lines_are_left_out(piece):
    stored = _before("Harbour", piece, "In between.", piece)
    kept = [stored[a.end:b.start].removesuffix("\n\n") for a, b in pairwise([*added_lines(Document("d", "x", stored, {})),
                                                                          AddedLines(len(stored), 0, "", "")])]
    assert kept == [piece, "In between.", piece]
    assert added_lines(Document("d", "x", stored, {STORED_AS_READ: "true"})) == []


def test_headings_that_an_older_version_took_for_one_are_left_out_too():
    # As 0.3.2 stored it.
    text = ("Document: Lease of a house\nContext: Lease of a house. Key topics: Lease\n---\nLease of a house\n\n"
            "Document: Lease of a house\nSection: TERMS AND CONDITIONS\n\nDEFINITIONS\nContext: The house is the one at the old quay. "
            "Key topics: The\n---\nThe house is the one at the old quay. The rent is paid each month.")
    first, last = _cut(text, {"filename": "lease.txt"})
    assert first.text == "Lease of a house" and last.text == "The house is the one at the old quay. The rent is paid each month."
    assert last.metadata["lead"] == "Lease of a house\nTERMS AND CONDITIONS DEFINITIONS"


@pytest.mark.parametrize("text", [
    LEASE, "Document: Deed\n---\nIt was signed.", "[Document: Deed]\nIt was signed.", "Document: Deed\nContext: \n---\nIt was signed.",
    "Document: Deed\nContext: It...\n---\nIt was signed.", "Document: Deed\nContext: It was\n---\nIt was signed.", f"\n{_before('Deed', 'It was signed.')}",
    "Document: Lease\nContext: The rent. Key topics: the rent and who pays it.\nEach tenant pays on the first day.\n---\nThe rent. It is 900 euros.",
])
def test_a_text_that_no_older_version_wrote_keeps_every_line(text):
    assert added_lines(Document("d", "Harbour", text, {})) == []


def test_small_passages_do_not_repeat_the_head_of_a_table_for_every_row(engine):
    search = engine()
    pipeline = IngestPipeline(search._docs, search, config_getter=lambda: AppConfig(retrieval=RetrievalDefaults(chunk_size=80)))
    result = pipeline.ingest_text("harbour.md", READ, {"filename": "harbour.txt"}, sync=True)
    assert search._docs.get(result.document_id).text == repeat_table_heads(READ, table_length(200)) != repeat_table_heads(READ, 80)


@pytest.mark.parametrize("end", ["\f", "\r\r"])
def test_a_page_and_an_empty_line_end_a_passage(end):
    pages = end.join(f"Page {n}. " + "The lamp is lit at dusk by the keeper. " * 9 for n in range(30))
    chunks = cut_passages(Document("d", "x", pages, {STORED_AS_READ: "true"}), get_chunker("fixed", target_size=800), 800)
    assert max(len(chunk.text) for chunk in chunks) <= 800


def test_a_new_text_that_looks_like_an_old_one_loses_nothing():
    text = "Document: Offer\nSection: Price\n---\nThe price is 40 euros."
    assert "Document: Offer" in _cut(text)[0].text


def test_a_library_from_before_opens_without_embedding_anything_again(engine, monkeypatch):
    old = engine()
    old._docs.add(title="Harbour", text=OLD["stored"], metadata=OLD["metadata"])
    with monkeypatch.context() as before:  # the index as an older version wrote it
        before.setattr("app.core.hybrid_retrieval.cut_passages", lambda doc, chunker, *_: chunker.chunk(doc.text))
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
        assert max(len(chunk.text) for chunk in chunks) <= table_length(200) == 400
        assert sum(chunk.text.count("word") for chunk in chunks) == 900
        assert {"Before", "After", "Plain", "x", "y"} <= set(WORDS.findall(" ".join(chunk.text for chunk in chunks)))


HEADS = "Lines from the top and bottom of the pages\n\nPages 1-3:\nHarbour travel policy\n\nPage 2:\nDraft of May"


def leads(text: str, listed: str = HEADS, pages: int = 3) -> tuple[str, str]:
    """What goes with every passage of a file with so many pages, and with the list of its edge lines."""
    text += "".join(f"\n\nRule {n}. A boat is booked {n} days ahead by the office." for n in range(30))
    *passages, last = _cut(f"{text}\n\n{listed}", {STORED_AS_READ: "true", "pages_total": str(pages)})
    assert last.text == listed and len(passages) > 2
    # The first one holds its own title.
    [lead] = {(p.metadata or {}).get("lead", "") for p in passages[1:]}
    return lead, (last.metadata or {}).get("lead", "")


def test_a_title_that_stands_only_at_the_top_of_the_pages_goes_with_every_passage():
    for first in ("Rooms may cost 120 a night.", "Rooms may cost up to 120 euros\na night.", "\u623f\u8d39\u6700\u9ad8120\u6b27\u5143\u3002"):
        lead, of_the_list = leads(first)
        assert lead.startswith("Harbour travel policy") and of_the_list == ""


@pytest.mark.parametrize("title", ["What may sales staff spend on travel?", "Rules for travel by sales staff:",
                                   "Policy for the travel of staff and\nfor the travel of visitors"])
def test_a_title_that_looks_like_a_sentence_is_not_lost_to_the_foot(title: str):
    first = title.split("\n")[0]
    lead, _ = leads(f"{title}\nRooms may cost 120 a night.", HEADS.replace("Harbour travel policy", "Internal use only"))
    assert lead == f"Internal use only\n{first}"


@pytest.mark.parametrize("line", ["Internal use only", "Harbour Group Ltd", "12 December 2024"])
def test_a_line_at_the_edge_does_not_push_out_the_title(line: str):
    listed = HEADS.replace("Harbour travel policy", line)
    assert leads("Travel policy for sales staff\nRooms may cost 120 a night.", listed) == (
        f"{line}\nTravel policy for sales staff", "Travel policy for sales staff")


def test_a_line_of_few_pages_is_no_title():
    for listed in (HEADS.replace("Pages 1-3", "Page 1"), HEADS.replace("Pages 1-3", "Pages 1-2")):
        assert leads("Travel policy", listed, pages=4)[0] == "Travel policy"
    for foot in ("Thank you for your business. Goods remain ours until paid.", "Registered in England, bank account 1234 5678"):
        assert leads("Invoice of May", f"Lines from the top and bottom of the pages\n\nPage 1:\n{foot}", pages=1)[0] == "Invoice of May"


def test_a_text_that_quotes_such_a_list_is_cut_as_any_other():
    passages = _cut(f"# Travel policy\n\n{HEADS}\n\n## Chapter 2 Rooms\n\n" + "Rooms may cost 120 a night.\n\n" * 40)
    assert "Harbour travel policy" not in "".join((p.metadata or {}).get("lead", "") for p in passages)
    assert passages[-1].metadata["lead"] == "Travel policy\nChapter 2 Rooms"


def test_a_row_of_a_table_is_no_title():
    passages = _cut("| Boat | Crew |\n| --- | --- |\n| Anna | 4 |\n\nThe boats leave at noon.", {STORED_AS_READ: "true", "filename": "boat_list.pdf"})
    assert passages[-1].metadata["lead"] == "boat list"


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
    search._embedder = RemoteEmbeddingClient(model="far-away", api_key="none", base_url="http://127.0.0.1:9")
    search._embedder.encode = lambda *_, **__: pytest.fail("text was sent out for an estimate")
    assert search.rebuild_seconds() is None
