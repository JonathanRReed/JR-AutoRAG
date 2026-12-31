"""Table lookups keep the source spans separate from the prompt's column labels."""

import pytest

from app.core.documents import Document
from app.core.gatherer import EvidenceChunk
from app.core.source_screening import SourceScreener
from app.core.table_evidence import table_evidence
from test_screening_enforcement import DIRECTED_TEXT, ask, build_pipeline


def lookup(question, text, *, title="Trips", scope=None):
    store = {"d": Document("d", title, text, {})}
    hits = [EvidenceChunk("hit", title, text[:100], 1, doc_id="d")]
    rows = table_evidence(question, hits, store, SourceScreener(store), scope)
    assert all(text[r.start_char:r.end_char] == r.snippet for r in rows)
    return [r.snippet for r in rows]


def test_two_named_rows_after_many_matches_keep_the_first_heading():
    text = "Port | Ferries | Cargo\n" + "\n".join(
        f"District {i}\nElm | {i} | 8\nFir | 7 | {i}\nAsh | 1 | 3" for i in range(1, 14)
    )
    assert lookup("Ferries for Elm and Fir in District 12?", text) == [
        "Port | Ferries | Cargo", "Elm | 12 | 8", "Fir | 7 | 12",
    ]
    assert not lookup("Ferries for Elm?", text)
    assert not lookup("Ferries for Elm in District 120?", text)


def test_table_title_section_and_both_heading_rows_select_the_right_numbers():
    head = " | Bus | Bus | Rail | Rail\nStop | Q1 | Q2 | Q1 | Q2"
    text = f"Arrivals\n{head}\nBay | 1 | 2 | 3 | 4\n\nDepartures\n{head}\nBay | 5 | 6 | 7 | 8"
    assert lookup("Q2 rail departures at Bay?", text) == ["Departures\n" + head, "Bay | 5 | 6 | 7 | 8"]


@pytest.mark.parametrize("sep", [" | ", "\t", ","])
def test_late_numeric_key_after_a_section_and_title(sep):
    text = "Route | Cars | Vans\nNorth\n1 | 3 | 4\n2 | 7 | 1\nSouth\n1 | 9 | 0\n2 | 8 | 5".replace(" | ", sep)
    assert lookup("Cars on route 2 in South?", text, title="Trips.csv" if sep == "," else "Trips") == [
        sep.join(["Route", "Cars", "Vans"]), sep.join(["2", "8", "5"]),
    ]


def test_no_implicit_column_names_or_partial_numbers():
    assert not lookup("Cars at Ash?", "Cars | 1 | 3\nAsh | 3 | 5")
    assert not lookup("Cars on route 21?", "Route | Cars\n210 | 21\n212 | 40")
    assert not lookup("Trips for 2.4?", "Distance | Trips\n2.41 | 36\n12.4 | 19")


def test_scope_withholding_and_masked_reading():
    text = "Route | Riders\nElm | 123\nFir | 456"
    assert not lookup("Elm riders?", text, scope=["elsewhere"])
    assert not lookup("Elm riders?", text + "\n" + DIRECTED_TEXT)
    doc = Document("d", "Trips", text, {})
    screener = SourceScreener({"d": doc})
    masked = Document("d", "Trips", text.replace("123", "███"), {})
    screener.set_reading(lambda d: masked)
    chunks = [EvidenceChunk("hit", "Trips", text, 1, doc_id="d")]
    assert all("123" not in r.snippet for r in table_evidence("Elm riders?", chunks, {"d": masked}, screener, None))


@pytest.mark.asyncio
@pytest.mark.parametrize(("heading", "expected"), [
    (" | Bus | Bus | Rail | Rail\nStop | Q1 | Q2 | Q1 | Q2", "Rail Q2 (8,123.00)"),
    (" | Bus | Rail\nStop | Q1 | Q2 | Q1 | Q2", ""),
])
async def test_heading_context_reaches_only_the_prompt(tmp_path, monkeypatch, heading, expected):
    text = f"Departures (thousands)\n{heading}\nBay | 5 | 6 | 7 | (8,123.00)\nOak | 6 | 3 | 2 | 1"
    app, provider, store = build_pipeline(tmp_path, monkeypatch, [("d", "Trips", text)], chunk_size=400,
                                          compression=False)
    result = await ask(app, "How many Q2 rail departures at Bay?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "Bay | 5 | 6 | 7 | (8,123.00)" in prompt and heading in prompt
    if expected:
        assert expected in prompt and "Bus Q1 5" in prompt
        assert all(expected not in c["snippet"] for c in result["chunks"])
    else:
        assert "Q2 (8,123.00)" not in prompt
    assert store.get("d").text == text


def test_no_heading_borrowed_from_prose_or_another_separator():
    text = "Distances | Miles\nMap contents\nCoast\t14\nDelta\t26"
    assert not lookup("Miles to Delta?", text)


def test_column_names_outrank_a_section_with_the_same_words():
    text = ("Parts | Count\nSpare wheels\n2017 | 24\n2018 | 32\n\n"
            "Sales\nPeriod | Spare wheels | Seats\n2017 | 8 | 4\n2018 | 6 | 3")
    assert lookup("Spare wheels sales in 2018?", text) == [
        "Sales\nPeriod | Spare wheels | Seats", "2018 | 6 | 3",
    ]


def test_two_states_in_one_table_beat_partial_matches_in_other_tables():
    text = ("Origin | Freight | Trips\nSouth Dakota | 24 | 8\nNorth Dakota | 8 | 4\nTexas | 7 | 5\n\n"
            "Route | South Dakota\nFreight | 22")
    assert lookup("Freight in North Dakota and Texas?", text) == [
        "Origin | Freight | Trips", "North Dakota | 8 | 4", "Texas | 7 | 5",
    ]


def test_a_section_number_is_not_a_second_row_request():
    text = "Stop | Departures\nTotals\n2024 | 800\n2025 | 600\nPeriod 2025\nMaple | 25\nBay | 28"
    assert lookup("Maple departures in 2025?", text) == ["Stop | Departures", "Maple | 25"]


def test_csv_can_identify_a_row_by_name_after_a_code():
    text = 'Id,City,Ferries\n01,"Bay, North",78\n02,River,9'
    assert lookup("How many ferries at River?", text, title="Trips.csv") == [
        "Id,City,Ferries", "02,River,9",
    ]


def test_a_number_in_both_the_name_and_section_must_match():
    text = "Platform | Trains\nRoute 2\nBay 11 | 24\nBay 2 | 19\nRoute 3\nBay 11 | 64\nBay 2 | 42"
    assert lookup("Trains from Bay 11 on Route 2?", text) == ["Platform | Trains", "Bay 11 | 24"]


def test_shared_text_column_does_not_hide_the_specific_row_name():
    text = "Town | Type | Riders\n" + "\n".join(
        f"{name} | Public Transit | {i}" for i, name in enumerate(("Oak", "Bay", "Elm", "Ash", "Pine"))
    )
    assert lookup("Public transit riders in Bay?", text) == [
        "Town | Type | Riders", "Bay | Public Transit | 1",
    ]


@pytest.mark.asyncio
async def test_target_cannot_be_hidden_by_merging_a_longer_hit(tmp_path, monkeypatch):
    from app.core.gatherer import EvidenceBundle

    text = "Stop | Count\n" + "Old | 12\n" * 110 + "Aspen | 884\n" + "Old | 18\n" * 40
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, [("d", "Trips", text)], chunk_size=400,
                                      compression=False, enable_local_span_bridge=False)

    async def gather(*args, **kwargs):
        chunk = EvidenceChunk("c", "Trips", text, 1, doc_id="d", start_char=0, end_char=len(text))
        return EvidenceBundle([chunk], 1, 600, {})

    monkeypatch.setattr(app._gatherer, "gather", gather)
    await ask(app, "What is the count for Aspen?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "Aspen | 884" in prompt and "Count 884" in prompt
    assert prompt.index("Aspen | 884") < prompt.index("Old | 12")


def test_repeat_the_matching_row_and_head_even_when_the_first_hit_contains_them():
    text = "Departures in 2026\nStop | Trains\nElm | 9\nBay | 7"
    assert not lookup("Bay trains in 2025?", text)
    doc = Document("d", "Trips", text, {})
    chunk = EvidenceChunk("hit", doc.title, text, 1, doc_id="d", start_char=0, end_char=len(text))
    tables = {}
    store = {"d": doc}
    hits = table_evidence("Bay trains in 2026?", [chunk], store, SourceScreener(store), None, tables)
    assert [hit.snippet for hit in hits] == ["Departures in 2026\nStop | Trains", "Bay | 7"]
    assert list(tables["d"].selected) == [text.index("Bay")]


def test_numbers_in_an_upper_heading_are_not_data():
    text = " | 2024 | 2025\nStop | Riders | Riders\nBay | 23 | 18"
    assert lookup("Bay riders in 2024?", text) == [" | 2024 | 2025", "Bay | 23 | 18"]


def test_text_and_date_rows_never_become_headings():
    text = ("Date | Day | Event\n8 July | Sunday | Climbing\n9 July | Monday | Canoeing\n"
            "10 July | Tuesday | 2nd swim")
    assert lookup("Canoeing day?", text) == ["Date | Day | Event", "9 July | Monday | Canoeing"]
    assert lookup("July swim?", text) == ["Date | Day | Event", "10 July | Tuesday | 2nd swim"]


@pytest.mark.parametrize("prose", [
    "West " * 26,
    "Most visitors came to the West pier in the late afternoon on Sunday.",
])
def test_a_paragraph_is_neither_a_heading_nor_a_row_name(prose):
    assert not lookup("West passengers?", f"Route | {prose} passengers\nWest | 18")
    assert not lookup("West passengers?", f"Route | Passengers\n{prose} | 18")
    assert not lookup("Pier West?", f"Pier | {prose}\nWest | 18")


def test_masked_cell_in_a_prompt_note_stays_masked():
    from app.core.evidence_framing import render_evidence_block
    from app.core.table_rows import label_table_rows

    text = "Route | Riders\nElm | 123\nFir | 456"
    doc = Document("d", "Trips", text, {})
    masked = Document("d", "Trips", text.replace("123", "███"), {})
    screener = SourceScreener({"d": doc})
    screener.set_reading(lambda d: masked)
    tables = {}
    chunks = [EvidenceChunk("hit", "Trips", masked.text, 1, doc_id="d")]
    hits = table_evidence("Elm riders?", chunks, {"d": masked}, screener, None, tables)
    block = render_evidence_block([{"number": n, "body": h.snippet} for n, h in enumerate(hits, 1)], "tag")
    shown = label_table_rows(block, "tag", dict(enumerate(hits, 1)), screener, None, query="Elm riders?",
                             datamark_unverified=False, redact=str, tables=tables)
    assert "Elm: Riders ███" in shown and "123" not in shown


def test_adjacent_tables_can_change_columns_without_a_blank_line():
    from app.core.table_rows import TableRows, read_rows

    text = ("City | Cars | Boats | Vans\nBay | 2 | 3 | 4\n"
            "Arrivals | Arrivals | Departures | Departures\nCity | Rail | Bus | Plane\nElm | 8 | 9 | 10\n"
            "Weekends\nCity | Cars | Boats | Vans\nOak | 18 | 19 | 20")
    rows = list(read_rows(TableRows(text, len(text)), set()))
    assert [row.cells[0] for row in rows] == ["Bay", "Elm", "Oak"]
    assert rows[1].heading.lines == [["Arrivals", "Arrivals", "Departures", "Departures"],
                                     ["City", "Rail", "Bus", "Plane"]]
    assert rows[2].heading.lines == [["City", "Cars", "Boats", "Vans"]]


def test_single_caption_before_the_column_names():
    text = " | Passenger counts\nStop | Arrivals | Departures\nSouth | 25 | 12"
    assert lookup("South departures?", text) == [" | Passenger counts\nStop | Arrivals | Departures", "South | 25 | 12"]


def test_short_unit_line_with_wrong_width_is_not_a_named_row():
    text = "Port | Land | Water\nkm | m | km | m\nSouth | 25 | 12\nNorth | 30 | 14"
    assert lookup("Water in km at South and North?", text) == [
        "Port | Land | Water", "South | 25 | 12", "North | 30 | 14",
    ]


def test_number_alone_does_not_choose_between_competing_tables():
    text = "\n\n".join(f"{name}\nPeriod | Seats | Riders\n2020 | 2 | {n}"
                         for n, name in enumerate(["West", "East End", "South Park", "Uptown"]))
    assert not lookup("Seats in 2020?", text)
    assert lookup("Seats in Uptown in 2020?", text) == ["Uptown\nPeriod | Seats | Riders", "2020 | 2 | 3"]


def test_numeric_key_repeated_across_tables_needs_distinct_context():
    text = "\n\n".join(f"{name}\nPeriod | Seats | {attr}\n2020 | {i} | 1"
                         for i, (name, attr) in enumerate([("Lake", "Cars"), ("River", "Cars"),
                                                           ("Lake and River", "People"), ("River", "Buses")]))
    assert not lookup("Lake and River seats in 2020?", text)


@pytest.mark.parametrize("head, year", [("City | 2024 | 2025", "2025"), ("City | 2023/24 | 2024/25", "2024/25"), ("City | 2025 | 2024*", "2024")])
def test_years_can_name_the_columns(head, year):
    assert lookup(f"Bay in {year}?", f"{head}\nBay | 5 | 6\nElm | 7 | 8") == [head, "Bay | 5 | 6"]


def test_documents_without_a_table_do_not_use_up_the_limit():
    store = {str(i): Document(str(i), f"Note {i}", "Elm has a port for ships.", {}) for i in range(6)}
    store["t"] = Document("t", "Ports", "Port | Ships\nElm | 17\nFir | 26", {})
    hits = [EvidenceChunk(i, doc.title, doc.text[:20], 1, doc_id=i) for i, doc in store.items()]
    assert [r.snippet for r in table_evidence("Elm ships?", hits, store, SourceScreener(store), None)] == ["Port | Ships", "Elm | 17"]


def test_a_table_right_below_another_does_not_borrow_its_heading():
    from app.core.table_rows import TableRows, read_rows

    text = "Product | Units\nCar | 5\nRevenue\nMonth | USD\nMay | 100"
    assert [row.cells for row in read_rows(TableRows(text, len(text)), set())] == [["Car", "5"]]
    text = "Product | A | B | C | D\nCar | 5 | 2 | 1 | 3\nRevenue\n | Home | Home | Away | Away\nMonth | USD | EUR | USD | EUR\nMay | 9 | 8 | 7 | 6"
    last = list(read_rows(TableRows(text, len(text)), set()))[-1]
    assert (last.cells[0], last.section, last.heading.title) == ("May", "", "Revenue")
    assert last.heading.lines == [["", "Home", "Home", "Away", "Away"], ["Month", "USD", "EUR", "USD", "EUR"]]
    text = "Product | Units\nCar | 5\nBoats\nFerry | N/A\nTug | 3"
    assert [(row.section, row.cells[0]) for row in read_rows(TableRows(text, len(text)), set())] == [("", "Car"), ("Boats", "Ferry"), ("Boats", "Tug")]


def test_a_row_of_equal_numbers_is_not_a_section():
    assert lookup("Trips on route 3?", "Route | Trips\n2 | 2\n3 | 8") == ["Route | Trips", "3 | 8"]
    assert lookup("Trips on route 2?", "Route | Trips\n2 | 2\n3 | 8") == ["Route | Trips", "2 | 2"]
    merged = "Month | Homes | Shops\n2024 | 2024 | 2024\nMay | 5 | 8\n2025 | 2025 | 2025\nMay | 6 | 7"
    assert lookup("Homes in May 2025?", merged) == ["Month | Homes | Shops", "May | 6 | 7"]


def test_every_requested_name_after_a_code_is_found():
    text = "Id | City | Ferries\n01 | North Bay | 78\n02 | River | 9\n03 | Oak | 4"
    assert lookup("Ferries at North Bay and River?", text) == ["Id | City | Ferries", "01 | North Bay | 78", "02 | River | 9"]


@pytest.mark.parametrize("a, b", [("2024 | 2024", "2025 | 2025"), ("Year 2024", "Year 2025")])
def test_every_requested_section_is_found(a, b):
    text = f"Month | Homes\n{a}\nMay | 10\nJune | 11\nJuly | 12\n{b}\nMay | 20\nJune | 21"
    head = "Month | Homes"
    assert set(lookup("Homes in May 2024 and 2025?", text)) == {head, "May | 10", "May | 20"}
    assert lookup("Homes in May 2025?", text) == [head, "May | 20"]
    for table in (text, text.replace("July | 12\n", "")):
        assert set(lookup("Homes in May and June of 2024 and 2025?", table)) == {head, "May | 10", "May | 20", "June | 11", "June | 21"}


def test_every_row_the_question_names_is_found():
    head = "Port | Ships"
    rows = ["Elm | 17", "Fir | 26", "Oak | 30", "Ash | 4"]
    assert set(lookup("Ships at Elm, Fir, Oak and Ash?", "\n".join([head, *rows]))) == {head, *rows}
    text = "City | Ferries\nNew York | 78\nYork | 9"
    assert lookup("Ferries at New York and York?", text) == text.split("\n")
    assert lookup("Ferries at New York?", text) == text.split("\n")[:2]


def test_named_rows_can_stand_in_different_documents():
    store = {str(i): Document(str(i), f"Ports {i}", f"Port | Ships\n{row}\nYew | 3", {}) for i, row in enumerate(("Elm | 17", "Fir | 26"))}
    hits = [EvidenceChunk(i, doc.title, doc.text[:12], 1, doc_id=i) for i, doc in store.items()]
    assert [r.snippet for r in table_evidence("Ships at Elm and Fir?", hits, store, SourceScreener(store), None)] == [
        "Port | Ships", "Elm | 17", "Port | Ships", "Fir | 26"]


def test_the_same_row_of_two_tables_goes_in_unless_the_title_decides():
    text = "\n\n".join(f"{name}\nMonth | Homes | Shops\nYear 2024\nMay | {n} | 8\nJune | 5 | 9\nYear 2025\nMay | {n + 1} | 7\nJune | 4 | 3"
                         for n, name in ((10, "Sales of power to customers (GWh)"), (20, "Revenue from sales of power to customers ($m)")))
    heads = ["Sales of power to customers (GWh)\nMonth | Homes | Shops", "Revenue from sales of power to customers ($m)\nMonth | Homes | Shops"]
    found = lookup("What did homes, as customers for power, buy in May 2025?", text)
    assert sorted(found) == sorted([*heads, "May | 11 | 7", "May | 21 | 7"])
    assert lookup("What was the revenue from homes in May 2025?", text) == [heads[1], "May | 21 | 7"]


def test_an_explicit_title_beats_an_incidental_text_value():
    text = "Summary\nBus | Use | Riders\nBay | Night | 5\n\nNight departures\nBus | Riders\nBay | 8"
    assert lookup("Night riders at Bay?", text) == ["Night departures\nBus | Riders", "Bay | 8"]


def test_repeated_group_with_a_blank_stub_is_not_a_caption():
    from app.core.table_rows import TableRows, read_rows

    text = " | Seats | Seats\nStop | Upper | Lower\nBay | 12 | 6"
    row, = read_rows(TableRows(text, len(text)), set())
    assert row.heading.lines == [["", "Seats", "Seats"], ["Stop", "Upper", "Lower"]]


def test_a_standalone_unit_declaration_is_left_to_the_prompt_unit_note():
    text = "Amounts in $ millions\n| Port | Income |\n| --- | --- |\n| Maple | 18 |"
    assert lookup("Maple income?", text) == ["| Port | Income |", "| Maple | 18 |"]
