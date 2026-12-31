"""Section labels follow repeated rows into the prompt, never into a quote."""

from io import BytesIO

import docx
import openpyxl
import pytest

from app.core.documents import Document
from app.core.evidence_framing import render_evidence_block
from app.core.gatherer import EvidenceChunk
from app.core.office_text import extract_docx_text, extract_html_text, extract_xlsx_text
from app.core.passages import repeat_table_heads
from app.core.ollama_context import estimate
from app.core.source_screening import SourceScreener
from app.core.table_rows import label_table_rows, row_labels
from test_screening_enforcement import ask, build_pipeline

ROWS = [("Port", "Ships"), ("North",), ("Oak", "17"), ("Pine", "26"),
        ("South",), ("Oak", "17"), ("Pine", "36"), ("Total", "96")]


def extracted(kind):
    data = BytesIO()
    if kind == "xlsx":
        book = openpyxl.Workbook()
        for row in ROWS:
            book.active.append(row)
        book.save(data)
        return extract_xlsx_text(data.getvalue())[0]
    if kind in {"docx", "docx-merged"}:
        doc = docx.Document()
        table = doc.add_table(rows=0, cols=2)
        for row in ROWS:
            cells = table.add_row().cells
            if kind == "docx-merged" and len(row) == 1:
                cells[0].merge(cells[1]).text = row[0]
                continue
            for cell, value in zip(cells, row):
                cell.text = value
        doc.save(data)
        return extract_docx_text(data.getvalue(), docx)
    data_rows = [row * 2 if kind == "html-repeated" and len(row) == 1 else row for row in ROWS]
    rows = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in data_rows)
    return extract_html_text(f"<table>{rows}</table>".encode())[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["html", "xlsx", "docx", "docx-merged", "html-repeated"])
async def test_equal_rows_keep_their_own_section_in_the_prompt(tmp_path, monkeypatch, kind):
    text = extracted(kind)
    if kind in {"html-repeated", "docx-merged"}:
        assert "South | South" in text
    pipeline, provider, store = build_pipeline(tmp_path, monkeypatch, [("d", "Ports", text)], chunk_size=400)
    result = await ask(pipeline, "How many ships were at Oak in the South?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "North, Oak | 17" in prompt
    assert "South, Oak | 17" in prompt
    assert "South, Total" not in prompt
    assert store.get("d").text == text
    assert result["chunks"]
    for chunk in result["chunks"]:
        assert "South, Oak" not in chunk["snippet"]
        assert "North, Oak" not in chunk["snippet"]


@pytest.mark.asyncio
async def test_cut_table_with_repeated_heads(tmp_path, monkeypatch):
    positions = []
    rows = "".join(f"| Pier {n} | {n * 8} |\n" for n in range(1, 60))
    text = repeat_table_heads("| Pier | Ships |\n|---|---|\n| North | |\n" + rows + "| South | |\n" + rows,
                              400, continuations=positions)
    assert len(positions) >= 4
    pipeline, provider, store = build_pipeline(tmp_path, monkeypatch, [("d", "Ports", text)], chunk_size=200,
                                              merge_adjacent_chunks=False)
    doc = store.get("d")
    doc.metadata["table_continuations"] = ",".join(map(str, positions))
    store.upsert(doc)
    await ask(pipeline, "How many ships were at Pier 59?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "North, | Pier 59 | 472 |" in prompt
    assert "South, | Pier 59 | 472 |" in prompt


def test_only_the_repeated_inner_rows_take_labels():
    text = ("Port | Ships\nEast\nSpring\nElm | 2\nFir | 3\nTotal | 5\n"
            "West\nWinter\nElm | 7\nFir | 2\nTotal\nAll ports | 14\n"
            "\nPort | Ships\nElm | 11\nFir | 8")
    labels = row_labels(text, set())
    assert {text[at:].splitlines()[0]: name for at, (_, name) in labels.items()} == {
        "Elm | 2": "Spring", "Fir | 3": "Spring", "Elm | 7": "Winter", "Fir | 2": "Winter",
    }
    assert not row_labels("Port | Ships\nElm | 1\nFir | 2\nTotal | 3", set())
    assert not row_labels("Port | Ships\nEast\nElm | 1\nFir | 2\n\nWest\nElm | 4\nFir | 8", set())


def test_isolated_hit_needs_a_current_screened_source_and_room(monkeypatch):
    text = "Port | Ships\nNorth Bay\nOak | 17\nPine | 26\nSouth Bay\nOak | 17\nPine | 26"
    doc = Document("d", "Ports", text, {})
    screener = SourceScreener({"d": doc})
    start = text.rindex("Pine")
    chunk = EvidenceChunk("c", "Ports", text[start:], 1, doc_id="d", start_char=start, end_char=len(text))
    block = render_evidence_block([{"number": 1, "body": chunk.snippet}], "tag", datamark_unverified=True)

    def prompt(room=None, redact=str):
        return label_table_rows(block, "tag", {1: chunk}, screener, room, query="Which port?",
                                datamark_unverified=True, redact=redact)

    assert "South^Bay,^Pine^|^26" in prompt()
    assert prompt(estimate(block)) == block
    assert prompt(redact=lambda s: s.replace("South Bay", "[masked]")) == block
    screener.set_reading(lambda d: Document("d", d.title, d.text.replace("South Bay", "█" * 9), {}))
    assert prompt() == block
    screener.set_reading(None)
    chunk.source_digest = "old"
    assert prompt() == block
    chunk.source_digest = ""

    seen = []

    def screen(body, title, markdown_upload):
        from types import SimpleNamespace
        seen.append(body)
        return SimpleNamespace(held=True)

    monkeypatch.setattr("app.core.table_rows.screen_submitted_text", screen)
    assert prompt() == block
    assert seen == ["South Bay, Pine | 26"]


def test_a_preview_cut_before_the_requested_section_can_still_show_its_row():
    text = "Port | Ships\nZone 1\nOak | 17\nPine | 26\nZone 2\nOak | 24\nPine | 31"
    screener = SourceScreener({"d": Document("d", "Ports", text, {})})
    chunk = EvidenceChunk("c", "Ports", text, 1, doc_id="d", start_char=0, end_char=len(text))
    preview = text[:text.index("Zone 2") - 2] + "..."
    block = render_evidence_block([{"number": 1, "body": preview}], "tag")

    def prompt(query, room=1000):
        return label_table_rows(block, "tag", {1: chunk}, screener, room, query=query,
                                datamark_unverified=False, redact=str)

    query = "How many ships were at Pine in Zone 2?"
    assert "Zone 2, Pine | 31" in prompt(query)
    assert "Oak | 24" not in prompt(query)
    assert "Pine | 31" not in prompt("How many ships were at Pine in Zone 1?")
    assert prompt(query, estimate(block)) == block
    chunk.snippet = text[:text.index("Zone 2")]
    chunk.end_char = len(chunk.snippet)
    assert "Pine | 31" not in prompt(query)


def test_a_clipped_table_cannot_borrow_a_later_tables_row():
    first = "Port | Visitors\nOak | 42\nPine | 7"
    second = "Port | Ships\nZone 1\nOak | 17\nPine | 26\nZone 2\nOak | 24\nPine | 31"
    text = first + "\n" + second
    screener = SourceScreener({"d": Document("d", "Ports", text, {})})
    chunk = EvidenceChunk("c", "Ports", text, 1, doc_id="d", start_char=0, end_char=len(text))
    block = render_evidence_block([{"number": 1, "body": first + "..."}], "tag")
    assert label_table_rows(block, "tag", {1: chunk}, screener, None, query="Pine visitors in Zone 2?",
                            datamark_unverified=False, redact=str) == block
