"""The page, slide or sheet that is kept for a place in the text is the right one, or there is none."""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from openpyxl import Workbook
from pptx import Presentation
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject
from test_pdf_pages import pdf

from app.core.documents import DocumentStore
from app.core.ingest import IngestPipeline
from app.core.passages import repeat_table_heads
from app.core.places import Places, from_metadata, moved_spans, place_of, spans_in_order, spans_of_items, to_metadata


def ingest(tmp_path, name: str, content: bytes, **kwargs):
    store = DocumentStore(tmp_path / "documents.db")
    retrieval = SimpleNamespace(upsert_document=lambda *_, **__: None, upsert_documents=lambda *_, **__: None)
    IngestPipeline(store, retrieval).ingest_file(name, content, {"ocr_policy": "off"}, **kwargs)
    return store.list()[0]


def place(doc, words: str):
    places, labels = from_metadata(doc.metadata)
    number = place_of(places, doc.text.index(words))
    return number, labels.get(number)


def labelled(content: bytes, start_at: int) -> bytes:
    """The PDF with its first page called "i" and the others counted from ``start_at``."""
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(content)))
    writer.root_object[NameObject("/PageLabels")] = DictionaryObject({NameObject("/Nums"): ArrayObject([
        NumberObject(0), DictionaryObject({NameObject("/S"): NameObject("/r")}),
        NumberObject(1), DictionaryObject({NameObject("/S"): NameObject("/D"), NameObject("/St"): NumberObject(start_at)}),
    ])})
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_a_pdf_keeps_its_pages_and_the_numbers_printed_in_the_file(tmp_path):
    content = labelled(pdf(("typed", "The harbour office opens at nine."), ("blank", ""), ("typed", "Mooring costs 340 euros.")), 11)
    doc = ingest(tmp_path, "Gebühren 2026.pdf", content)
    assert place(doc, "harbour office") == (1, "i")
    assert place(doc, "Mooring costs") == (3, "12")
    assert len(doc.metadata["file_bytes_sha256"]) == 64


def test_a_pdf_without_page_labels_has_none(tmp_path):
    doc = ingest(tmp_path, "plain.pdf", pdf(("typed", "The harbour office opens at nine."), ("typed", "Mooring costs 340 euros.")))
    assert place(doc, "Mooring") == (2, None)
    assert "page_labels" not in doc.metadata


def test_a_workbook_keeps_its_sheets_and_a_deck_its_slides(tmp_path):
    book = Workbook()
    book.active.title = "Gebühren"
    book.active.append(["Boat", "Fee"])
    second = book.create_sheet("Old fees")
    second.append(["Ferry", 90])
    out = io.BytesIO()
    book.save(out)
    assert place(ingest(tmp_path / "x", "fees.xlsx", out.getvalue()), "Ferry") == ("Old fees", None)

    deck = Presentation()
    for title in ("Winter plan", "Storm rules"):
        deck.slides.add_slide(deck.slide_layouts[5]).shapes.title.text = title
    out = io.BytesIO()
    deck.save(out)
    assert place(ingest(tmp_path / "p", "deck.pptx", out.getvalue()), "Storm rules") == (2, None)


@pytest.fixture(autouse=True)
def folders(tmp_path):
    for name in ("x", "p"):
        (tmp_path / name).mkdir()


def test_places_stay_right_when_a_long_table_gets_its_head_again():
    table = "| Boat | Fee |\n| --- | --- |\n" + "\n".join(f"| Boat number {n} | {n} euros |" for n in range(120))
    pages = [(1, "Before the table."), (2, table), (3, "After the table stands the last rule.")]
    text = "\n\n".join(page for _, page in pages)
    cut: list = []
    stored = repeat_table_heads(text, 100, cut_tables=cut)
    assert len(stored) > len(text)
    places = Places("page", moved_spans(spans_in_order(text, pages), cut))
    assert place_of(places, stored.index("Before the")) == 1
    assert place_of(places, stored.index("After the table")) == 3
    assert place_of(places, stored.index("Boat number 119")) in (2, None)


def test_a_text_that_was_not_made_from_the_pages_has_no_places():
    assert spans_in_order("Something else", [(1, "The first page")]) == []
    assert spans_in_order("One. Extra words. Two.", [(1, "One."), (2, "Two.")]) == []


def test_another_readers_text_counts_only_where_it_is_sure():
    text = "# Title in another form\n\nThe first page says this.\n\nSame line here.\n\nThe second page says that.\n\nSame line here."
    pages = [(1, "Title in another form.\n\nThe first page says this."), (2, "Same line here.\n\nThe second page says that.")]
    places = Places("page", spans_of_items(text, pages))
    assert place_of(places, text.index("The first")) == 1
    assert place_of(places, text.index("The second")) == 2
    assert place_of(places, text.index("Title")) is None
    assert place_of(places, text.index("Same line")) is None
    turned = [(1, "The second page says that."), (2, "The first page says this.")]
    assert spans_of_items(text, turned) == []


def test_damaged_metadata_means_no_place():
    assert from_metadata({"places": "{"}) == (None, {})
    assert from_metadata({"places": '{"kind":"page"}'}) == (None, {})
    assert to_metadata(Places("page", [])) == {}
    places, labels = from_metadata(to_metadata(Places("page", [(1, 0, 5)]), {1: "i"}))
    assert (place_of(places, 4), place_of(places, 5), labels) == (1, None, {1: "i"})


def test_a_caller_cannot_send_places_or_a_file_hash(tmp_path):
    store = DocumentStore(tmp_path / "documents.db")
    retrieval = SimpleNamespace(upsert_document=lambda *_, **__: None, upsert_documents=lambda *_, **__: None)
    IngestPipeline(store, retrieval).ingest_text(
        "Note", "The harbour office opens at nine.", {"places": "x", "page_labels": "x", "file_bytes_sha256": "x"})
    assert not {"places", "page_labels", "file_bytes_sha256"} & set(store.list()[0].metadata)
