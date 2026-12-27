"""The model needs the unit even when it gets only a row from the middle of a table."""

import pytest

from app.core.chunking import get_chunker
from app.core.documents import Document
from app.core.passages import cut_passages, repeat_table_heads
from test_screening_enforcement import ask, build_pipeline

ROWS = "\n".join(f"| Pier {n} | {n * 8} | 4 |" for n in range(1, 70))
HEAD = "| Pier | Rent | Change (%) |\n|---|---|---|\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("compression", [False, True])
async def test_units_reach_the_answer_but_stay_out_of_quotes(tmp_path, monkeypatch, compression):
    text = repeat_table_heads("Lease schedule (USD in thousands, except per share)\n\n" + HEAD + ROWS, 400)
    pipeline, provider, _ = build_pipeline(tmp_path, monkeypatch, [("d", "Lease schedule", text)],
                                            chunk_size=200, compression=compression, merge_adjacent_chunks=False)
    result = await ask(pipeline, "What is the rent at Pier 69?")
    calls = provider.generator_calls()
    assert calls
    for call in calls:
        passages = str(call[-1]["content"]).split(" SOURCE [")
        hits = [p for p in passages if "Pier 69 | 552" in p]
        assert hits and all("USD in thousands, except per share" in p for p in hits)
        assert "unit and scale" in call[0]["content"]
    assert result["sources"]
    for source in result["sources"]:
        assert "Table units" not in str(source)


def test_each_piece_keeps_its_scope_and_exact_text():
    from app.core.table_units import table_units

    text = repeat_table_heads("Amounts in millions\n\n" + HEAD + ROWS, 400)
    doc = Document("d", "Rents", text, {})
    parts = cut_passages(doc, get_chunker("fixed", target_size=200), 200)
    tables = table_units(text)
    assert len(parts) > 3
    for part in parts:
        assert part.text == text[part.start_char:part.end_char]
        if "Pier " in part.text:
            note, = [note for start, end, note in tables if start <= part.start_char < end]
            assert "millions" in note and "column 3" in note and "%" in note


@pytest.mark.parametrize(("text", "expected"), [
    ("Table 3. Fleet costs (£ millions)\n\nFleet | Price\nBlue | 72", "£ millions"),
    ("Amounts in thousands, except per share data\nFleet\tPrice\nBlue\t72", "in thousands, except per share"),
    ("| ($ in millions) | 2025 |\n|---|---|\n| Blue | 72 |", "$ in millions"),
    (" | 2025 | 2024\n(in thousands) | |\nBlue | 72 | 80", "in thousands"),
    ("Fleet | Price\nBlue | 72\n\nTotal fleet costs (in thousands):", "in thousands"),
    ("Fleet | Price (€m) | Weight (kg)\nBlue | 72 | 12", "column 2"),
])
def test_unit_declarations(text, expected):
    from app.core.table_units import table_units

    (start, end, note), = table_units(text)
    assert "Blue" in text[start:end]
    assert expected in note


def test_columns_and_unrelated_tables_do_not_share_units():
    from app.core.table_units import table_units

    text = ("Fleet | Rent (USD millions) | Discount (%)\nBlue | 72 | 2\n\n"
            "Other costs in thousands\nFleet | Price\nRed | 3\n\n"
            "A sale brought $7 million last month.\nFleet | Price\nGreen | 6")
    first, second = table_units(text)
    assert "Blue" in text[first[0]:first[1]]
    assert "column 2" in first[2] and "USD millions" in first[2] and "column 3" in first[2] and "%" in first[2]
    assert "thousands" not in first[2]
    assert "Red" in text[second[0]:second[1]]
    assert "thousands" in second[2] and "millions" not in second[2]
    assert "Green" not in text[second[0]:second[1]]
    assert not table_units("Fleet | Price\nBlue | 72")


@pytest.mark.asyncio
async def test_a_late_row_survives_the_prompt_preview(tmp_path, monkeypatch):
    text = "Amounts in thousands\n\n" + HEAD + "\n".join(ROWS.splitlines()[:18])
    pipeline, provider, _ = build_pipeline(tmp_path, monkeypatch, [("d", "Leases", text)],
                                            chunk_size=400, merge_adjacent_chunks=False)
    await ask(pipeline, "What are the terms for Pier 18?")
    calls = provider.generator_calls()
    assert calls
    for call in calls:
        parts = str(call[-1]["content"]).split(" SOURCE [")
        assert any("Pier 18 | 144" in p and "in thousands" in p and "Pier 1 | 8" in p for p in parts)


def test_a_merged_passage_keeps_units_next_to_their_rows(tmp_path):
    from app.core.documents import DocumentStore
    from app.core.gatherer import EvidenceChunk
    from app.core.source_screening import SourceScreener
    from app.core.table_units import add_table_units

    text = ("Amounts in millions\nFleet | Price\nBlue | 72\n\n"
            "Amounts in thousands\nFleet | Price\nRed | 3")
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add("Costs", text)
    start = text.index("Fleet")
    chunk = EvidenceChunk("row", doc.title, text[start:], 1, doc_id=doc.id, start_char=start, end_char=len(text))
    passage = {"chunk_id": chunk.id, "body": chunk.snippet}
    add_table_units([passage], [chunk], SourceScreener(store))
    first, second = passage["body"].split("Blue | 72")
    assert "millions" in first and "thousands" not in first
    assert "Table units, context only: in thousands" in second and "millions" not in second
    assert chunk.snippet == text[chunk.start_char:chunk.end_char]
    store.close()


def test_data_cells_do_not_set_a_column_scale():
    from app.core.table_units import table_units

    assert not table_units("Ship | Notes\nLight | Margin 8%\nHeavy | Above $5 million")
    assert not table_units("Fleet | Price\nBlue | 72\n\nGrowth in millions of homes continued.")
    assert not table_units("Fleet | Price\nBlue | 72\n\nNo figures in thousands here.")


def test_unit_cell_before_the_years_and_currency_in_a_caption():
    from app.core.table_units import table_units

    table = " | 2026 | 2025\n($ in thousands) | |\nBlue | 72 | 61"
    assert table_units(table)[0][2] == "$ in thousands"
    assert table_units("Fleet costs (EUR)\nFleet | Price\nBlue | 72")[0][2] == "EUR"
    assert table_units("Figures in millions of dollars\nFleet | Price\nBlue | 72")[0][2] == "in millions of dollars"


def test_year_columns_keep_their_own_units():
    from app.core.table_units import table_units

    text = "| Item | 2024 (USD thousands) | 2025 (%) |\n|---|---|---|\n| Pier | 55 | 8 |"
    assert table_units(text)[0][2] == "column 2 only: USD thousands, column 3 only: %"


def test_same_head_on_two_separate_tables_does_not_imply_a_shared_unit(tmp_path):
    from app.core.documents import DocumentStore, content_sha256
    from app.core.gatherer import EvidenceChunk
    from app.core.source_screening import SourceScreener
    from app.core.table_units import add_table_units

    head = "| Fleet | Price |\n|---|---|\n"
    text = "Amounts in millions\n" + head + "| Blue | 72 |\n\n" + head + "| Red | 3 |"
    store = DocumentStore(tmp_path / "tables.db")
    doc = store.add("Prices", text, metadata={"stored_as_read": "true", "content_hash": content_sha256(text)})
    start = text.index("| Red")
    chunk = EvidenceChunk("row", doc.title, text[start:], 1, doc_id=doc.id, start_char=start, end_char=len(text))
    passage = {"chunk_id": chunk.id, "body": chunk.snippet}
    add_table_units([passage], [chunk], SourceScreener(store))
    assert passage["body"] == chunk.snippet
    store.close()


def test_new_upload_records_only_real_splits(tmp_path, monkeypatch):
    from app.core.ingest import IngestPipeline
    from app.core.table_units import table_units

    pipeline, _, store = build_pipeline(tmp_path, monkeypatch, [], chunk_size=200)
    source = f"Rent in millions\n{HEAD}{ROWS}\n\nRent in thousands\n{HEAD}{ROWS}"
    result = IngestPipeline(store, pipeline._retrieval).ingest_text("Piers", source, sync=True)
    doc = store.get(result.document_id)
    splits = {int(x) for x in doc.metadata["table_continuations"].split(",")}
    assert len(splits) >= 2 and all(doc.text[x:].startswith(HEAD) for x in splits)
    tables = table_units(doc.text, splits)
    assert len(tables) == 2 + len(splits)
    for start, _, note in tables:
        assert ("millions" if start < doc.text.index("Rent in thousands") else "thousands") in note
    store.close()


def test_trailing_caption_applies_to_the_whole_split_table():
    from app.core.table_units import table_units

    positions = []
    text = repeat_table_heads(HEAD + ROWS + "\n\nTable 7 (in millions)", 400, continuations=positions)
    tables = table_units(text, set(positions))
    assert len(tables) > 2 and all("millions" in note for _, _, note in tables)
