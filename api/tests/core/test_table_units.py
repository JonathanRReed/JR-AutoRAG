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
    positions = []
    text = repeat_table_heads("Lease schedule (USD in thousands, except per share)\n\n" + HEAD + ROWS, 400, continuations=positions)
    pipeline, provider, store = build_pipeline(tmp_path, monkeypatch, [("d", "Lease schedule", text)],
                                            chunk_size=200, compression=compression, merge_adjacent_chunks=False)
    doc = store.get("d")
    doc.metadata["table_continuations"] = ",".join(map(str, positions))
    store.upsert(doc)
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

    positions = []
    text = repeat_table_heads("Amounts in millions\n\n" + HEAD + ROWS, 400, continuations=positions)
    doc = Document("d", "Rents", text, {})
    parts = cut_passages(doc, get_chunker("fixed", target_size=200), 200)
    tables = table_units(text, set(positions))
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
            "Other costs (in thousands)\nFleet | Price\nRed | 3\n\n"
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


@pytest.mark.parametrize(("kept", "unit"), [
    ("Fleet | Price\nRed | 3", "thousands"), ("Blue | 72", "millions"),
])
def test_a_table_that_compression_dropped_leaves_no_unit_behind(tmp_path, kept, unit):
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
    passage = {"chunk_id": chunk.id, "body": kept}
    add_table_units([passage], [chunk], SourceScreener(store))
    assert [u for u in ("millions", "thousands") if u in passage["body"]] == [unit]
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
    source = f"Rent (in millions)\n{HEAD}{ROWS}\n\nRent (in thousands)\n{HEAD}{ROWS}"
    result = IngestPipeline(store, pipeline._retrieval).ingest_text("Piers", source, sync=True)
    doc = store.get(result.document_id)
    splits = {int(x) for x in doc.metadata["table_continuations"].split(",")}
    assert len(splits) >= 2 and all(doc.text[x:].startswith(HEAD) for x in splits)
    tables = table_units(doc.text, splits)
    assert len(tables) == 2 + len(splits)
    for start, _, note in tables:
        assert ("millions" if start < doc.text.index("Rent (in thousands)") else "thousands") in note
    store.close()


def test_trailing_caption_is_not_a_unit_declaration():
    from app.core.table_units import table_units

    positions = []
    text = repeat_table_heads(HEAD + ROWS + "\n\nTable 7 (in millions)", 400, continuations=positions)
    tables = table_units(text, set(positions))
    assert len(tables) > 2 and all("millions" not in note for _, _, note in tables)


@pytest.mark.parametrize("exception", ["earnings per share", "number of employees and per share amounts", "ratios"])
@pytest.mark.parametrize("in_header", [True, False])
def test_the_whole_exception_travels_with_the_scale(exception, in_header):
    from app.core.table_units import table_units

    label = f"USD in millions, except {exception}"
    header = f"| ({label}) | Value |" if in_header else f"Table 1 ({label})\n| Metric | Value |"
    text = header + "\n|---|---|\n| EPS | 1.22 |"
    assert table_units(text)[0][2] == label


@pytest.mark.parametrize("above", [
    "USD in millions, except", "USD in millions, except earnings and", "Average sales in millions.",
    "Average sales in millions", "Note: Sales in millions.", "USD in millions, except " + "items " * 100,
])
def test_ambiguous_caption_gives_no_scale(above):
    from app.core.table_units import table_units

    assert not table_units(above + "\nFleet | Price\nBlue | 72")


@pytest.mark.parametrize("below", ["Table 2 (in millions)", "Note: Sales in millions.", "Amounts in thousands"])
def test_no_units_from_below(below):
    from app.core.table_units import table_units

    assert not table_units("Fleet | Price\nBlue | 72\n\n" + below)


@pytest.mark.parametrize("separator", ["\n", "\n\n", "\n\nFleet | Overview\n\n"])
def test_same_markdown_head_does_not_continue_a_table_without_a_recorded_split(separator):
    from app.core.table_units import table_units

    head = "| Fleet | Price |\n|---|---|\n"
    first = "Amounts in millions\n" + head + "| Blue | 72 |"
    text = first + separator + head + "| Red | 3 |"
    (start, end, note), = table_units(text)
    assert text[start:end] == first.split("\n", 1)[1] and note == "in millions"


def test_adjacent_tables_have_separate_units_in_one_stored_passage():
    from app.core.passages import table_spans
    from app.core.table_units import table_units

    first = "| Cost ($) | Count |\n|---|---|\n| 9 | 1 |"
    second = "| Growth (%) | Year |\n|---|---|\n| 3 | 2022 |"
    text = f"{first}\n{second}"
    assert table_spans(text, 0, len(text)) == [(0, len(text))]
    scopes = table_units(text)
    assert [text[a:b] for a, b, _ in scopes] == [first, second]
    assert [note for _, _, note in scopes] == ["column 1 only: $", "column 1 only: %"]


@pytest.mark.parametrize("head", ["| | Rent ($) | Growth (%) |", "| | Rent ($) | Growth (%)", "|| Rent ($) | Growth (%) |"])
def test_empty_first_header_cell_counts(head):
    from app.core.table_units import table_units

    assert table_units(head + "\n|---|---|---|\n| Pier | 12 | 7 |")[0][2] == "column 2 only: $, column 3 only: %"


@pytest.mark.asyncio
@pytest.mark.parametrize("compression", [False, True])
async def test_only_the_redacted_header_can_supply_a_unit(tmp_path, monkeypatch, compression):
    pipeline, provider, _ = build_pipeline(tmp_path, monkeypatch, [
        ("d", "Leases", "| Pier | percent@example.org |\n|---|---|\n| Cove | 91 |")
    ], chunk_size=400, compression=compression)
    pipeline._config.data_policy.pii_redaction_required = True
    await ask(pipeline, "How much is the Cove lease?")
    assert provider.generator_calls()
    for call in provider.generator_calls():
        prompt = call[-1]["content"]
        assert "Cove | 91" in prompt and "percent@example.org" not in prompt
        assert "Table units" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("tables", [True, False])
async def test_table_growth_uses_only_the_room_left_after_all_previews(tmp_path, monkeypatch, tables):
    from app.core.gatherer import EvidenceChunk

    pipeline, provider, store = build_pipeline(tmp_path, monkeypatch, [("d", "Leases", "Rent for the harbour is set yearly.")],
                                                chunk_size=400, merge_adjacent_chunks=False)
    chunks = []
    for i in range(20):
        body = HEAD + ROWS[:610] if tables else "Option 1 | Option 2. " + "Read the lease. " * 38
        body += f" End of passage {i:02d}."
        doc = store.add(f"Schedule {i}", body)
        chunks.append(EvidenceChunk(f"part-{i}", doc.title, body, 1, doc_id=doc.id, start_char=0, end_char=len(body)))
    monkeypatch.setattr("app.core.orchestrator.table_evidence", lambda *_: chunks)
    await ask(pipeline, "What is the rent for the harbour?")
    assert provider.generator_calls()
    for call in provider.generator_calls():
        evidence = call[-1]["content"].split("### USER QUESTION:")[0].split("information):\n", 1)[-1].strip()
        assert len(evidence) <= 12_000
        assert all(f"chunk: part-{i} " in evidence for i in range(20))
        expanded = [i for i in range(20) if f"End of passage {i:02d}." in evidence]
        assert 0 < len(expanded) < 20 and expanded == list(range(len(expanded)))


@pytest.mark.asyncio
async def test_expanding_ordinary_text_does_not_add_table_notes(tmp_path, monkeypatch):
    text = "Notes on conditional probability. " * 8 + "\n$\ny = f(x)\n$\n\nThe model predicts $p(y | x)$ using $\np(y | x) = f(x)\n$"
    pipeline, provider, _ = build_pipeline(tmp_path, monkeypatch, [("d", "Probability", text)],
                                          chunk_size=400, compression=False, merge_adjacent_chunks=False)
    await ask(pipeline, "What is the conditional probability?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "Table units" not in prompt
    assert text in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("table", ["", "\n\n| Input | Distance |\n| -1 | 1 |\n| -2 | 2 |"])
async def test_a_formula_with_bars_gets_no_unit(tmp_path, monkeypatch, table):
    text = "Absolute value measures distance from zero. Examples:\n$|x|=1$\n$|2x|=2$" + table
    pipeline, provider, _ = build_pipeline(tmp_path, monkeypatch, [("d", "Algebra", text)], chunk_size=400, compression=False)
    await ask(pipeline, "What does absolute value measure?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "Table units" not in prompt
    assert "$|2x|=2$" in prompt


def test_incomplete_exceptions_cannot_supply_a_scale():
    from app.core.table_units import table_units

    for exception in ("except employees...", "except ratios and", "except ratios…", "except (share data"):
        assert not table_units(f"USD in thousands, {exception}\nFleet | Price\nBlue | 72")


def test_redaction_precedes_unit_recognition_and_preserves_source_offsets():
    from app.core.table_units import table_units

    text = "Amounts in thousands\n| Pier | Fee (USD) | Growth (%) |\n|---|---|---|\n| Cove | 12 | 3 |"

    def redact(line):
        return line.replace("thousands", "removed").replace("USD", "removed")

    (start, end, note), = table_units(text, redact=redact)
    assert text[start:end] == text.split("\n", 1)[1]
    assert note == "column 3 only: %"


def test_incidental_separators_are_not_tables():
    from app.core.table_units import contains_table

    assert not contains_table("I used A | B in the search.\nThe example was C | D in the help text.")
    assert not contains_table("\tFirst paragraph.\n\tSecond paragraph.")
    assert contains_table("Dock | Fee\nMain | 80")
    assert contains_table("Dock\tFee\nMain\t80")


def test_parenthesized_exception():
    from app.core.table_units import table_units

    label = "USD in millions (except earnings per share)"
    assert table_units(label + "\nItem | Amount\nEPS | 1.22")[0][2] == label


def test_currency_data_rows_do_not_define_units():
    from app.core.table_units import table_units

    assert not table_units("Office | Currency\nLondon | GBP\nParis | EUR")


def test_a_long_exception_is_skipped_instead_of_cut_short_to_fit_the_prompt(tmp_path):
    from app.core.documents import DocumentStore
    from app.core.gatherer import EvidenceChunk
    from app.core.source_screening import SourceScreener
    from app.core.table_units import render_table_passages

    store = DocumentStore(tmp_path / "tables.db")
    text = "Amounts in millions, except employee counts and earnings per share\nItem | Amount\nEPS | 1.22"
    doc = store.add("Estimates", text)
    start = text.index("EPS")
    chunk = EvidenceChunk("row", doc.title, text[start:], 1, doc_id=doc.id, start_char=start, end_char=len(text))
    passages = [{"number": 1, "chunk_id": "row", "body": chunk.snippet},
                {"number": 2, "chunk_id": "other", "body": "a" * 11770}]
    result = render_table_passages(passages, {}, [chunk], SourceScreener(store), "mark", datamark_unverified=False, redact=str)
    assert 11920 < len(result) <= 12000
    assert "EPS | 1.22" in result and "millions" not in result
    store.close()


def test_recording_splits_preserves_stored_text_and_passage_places():
    # Uploads on bd81528 keep the dash row and adjacent tables in the same passage.
    head = "| Item | Amount |\n|---|---|\n"
    dash = head + "| A | 2 |\n| - | - |"
    other = "| Fee | Tax |\n|---|---|\n| 2 | 5 |"
    rows = [f"| B | {n} |" for n in range(45)]
    long = "\n".join([dash, *rows])
    first = "\n".join([dash, *rows[:33]])
    rest = head + "\n".join(rows[33:])
    for source, expected, splits in [
        (dash, [dash], []),
        (dash + "\n" + other, [dash + "\n" + other], []),
        (long, [first, rest], [410]),
        ("\n\n".join([long, other, long]), [first, rest, other, first, rest], [410, 1008]),
    ]:
        positions = []
        stored = repeat_table_heads(f"Report\n\n{source}\n\nClosing paragraph.", 400, continuations=positions)
        pieces = ["Report", *expected, "Closing paragraph."]
        assert stored == "\n\n".join(pieces)
        assert positions == splits
        doc = Document("d", "Report", stored, {"stored_as_read": "true"})
        chunks = cut_passages(doc, get_chunker("fixed", target_size=200, overlap=0), 200)
        start = 0
        for index, (piece, chunk) in enumerate(zip(pieces, chunks, strict=True)):
            end = start + len(piece)
            assert (chunk.index, chunk.start_char, chunk.end_char, chunk.text) == (index, start, end, piece)
            start = end + 2


@pytest.mark.parametrize("currency", [
    "US dollars", "U.S. dollars", "Canadian dollars", "Australian dollars", "British pounds",
    "pounds sterling", "Swiss francs", "Japanese yen", "Chinese yuan", "Indian rupees", "euros",
])
def test_named_currency_after_the_scale(currency):
    from app.core.table_units import table_units

    label = f"In millions of {currency}"
    text = f"{label}\nItem | Value\nLease | 72"
    assert [note for _, _, note in table_units(text)] == [label]


@pytest.mark.parametrize("sentence", [
    "We report sales (in millions).", "The team reported its expenses (in thousands).",
    "Did revenues increase (in dollars)?", "Sales rose last year (in millions)!",
])
def test_prose_with_a_parenthesized_amount_is_not_a_caption(sentence):
    from app.core.table_units import table_units

    rows = "\nItem | Value\nLease | 72"
    assert not table_units(sentence + rows)
    assert table_units("Balance sheet (in thousands)" + rows)[0][2] == "in thousands"


def test_a_passage_reads_only_the_text_around_it(monkeypatch):
    from app.core import table_units as units

    monkeypatch.setattr(units, "_REACH", 200)
    block = "Amounts in thousands\nFleet | Price\nBlue | 72\n\n"
    text = block * 2000
    seen = []

    def redact(line):
        seen.append(line)
        return line

    start = len(block) * 1000 + block.index("Blue")
    assert [note for *_, note in units.table_units(text, redact=redact, around=(start, start + 9))] == ["in thousands"]
    assert len(seen) == 3


def test_the_text_around_a_passage_gives_the_same_units_as_the_whole_document():
    from app.core.table_units import table_units

    positions = []
    rent = repeat_table_heads("Rent (in millions)\n" + HEAD + ROWS, 400, continuations=positions)
    text = rent + "\n\nSome words.\n\nCosts (in thousands)\nFleet | Price\nBlue | 72"
    everything = table_units(text, set(positions))
    assert len(everything) > 3
    for start in range(0, len(text) - 80, 37):
        touched = [table for table in everything if table[0] < start + 80 and table[1] > start]
        assert [t[2] for t in table_units(text, set(positions), around=(start, start + 80))] == [t[2] for t in touched]


def test_a_table_whose_heading_is_out_of_reach_gets_no_unit(monkeypatch):
    from app.core import table_units as units

    monkeypatch.setattr(units, "_REACH", 100)
    text = "Rent (in millions)\n" + HEAD + ROWS
    start = text.index("| Pier 60")
    assert units.table_units(text, around=(start, start + 20)) == []
    assert units.table_units(HEAD + "| Pier 1 | " + "9" * 20_000 + " | 4 |\n") == []


def test_one_question_reads_a_limited_amount_of_text(tmp_path, monkeypatch):
    from app.core import table_units as units
    from app.core.documents import DocumentStore
    from app.core.gatherer import EvidenceChunk
    from app.core.source_screening import SourceScreener

    text = "Rent (in millions)\nFleet | Price\n" + "\n".join(f"Ship {i} | {i}" for i in range(40))
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add("Costs", text)
    chunks, passages = [], []
    for i in range(20, 24):
        start = text.index(f"Ship {i}")
        end = text.index("\n", start)
        chunks.append(EvidenceChunk(str(i), doc.title, text[start:end], 1, doc_id=doc.id, start_char=start, end_char=end))
        passages.append({"chunk_id": str(i), "body": text[start:end]})
    monkeypatch.setattr(units, "_BUDGET", chunks[0].end_char + chunks[1].end_char)
    units.add_table_units(passages, chunks, SourceScreener(store))
    assert ["millions" in passage["body"] for passage in passages] == [True, True, False, False]
    store.close()


def test_a_row_of_missing_values_does_not_end_the_table():
    from app.core.table_units import table_units

    text = "Amounts in millions\n| Fleet | Price |\n|---|---|\n| Blue | 2 |\n| - | - |\n| Red | 3 |"
    [(start, end, note)] = table_units(text)
    assert text[start:end].endswith("| Red | 3 |") and note == "in millions"


@pytest.mark.parametrize("label", ["Cost per thousand", "Price per million", "Rate per $", "Deaths per 100 thousand", "Cost / thousand"])
def test_a_rate_is_not_a_scale(label):
    from app.core.table_units import table_units

    assert table_units(f"Item | {label}\nAds | 5") == []


def test_the_longer_copy_of_a_passage_keeps_its_unit_when_the_limit_is_reached(tmp_path, monkeypatch):
    from app.core import table_units as units
    from app.core.documents import DocumentStore
    from app.core.gatherer import EvidenceChunk
    from app.core.source_screening import SourceScreener

    text = "Rent (in millions)\nFleet | Price\n" + "\n".join(f"Ship {i} | {i}" for i in range(40))
    store = DocumentStore(tmp_path / "docs.db")
    doc = store.add("Costs", text)
    start = text.index("Ship 20")
    chunks = [EvidenceChunk(name, doc.title, text[at:], 1, doc_id=doc.id, start_char=at, end_char=len(text))
              for name, at in (("first", start), ("second", text.index("Ship 30")))]
    copies = [{"chunk_id": chunk.id, "body": chunk.snippet[:size]} for size in (20, 9999) for chunk in chunks]
    monkeypatch.setattr(units, "_BUDGET", len(text))
    units.add_table_units(copies, chunks, SourceScreener(store))
    assert ["in millions" in copy["body"] for copy in copies] == [True, False, True, False]
    store.close()
