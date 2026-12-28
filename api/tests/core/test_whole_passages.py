"""The model is shown what the search found, not only how each passage begins."""

import pytest
from test_answer_confidence import answer_pipeline

from app.core.table_units import table_units

FILLER = "The harbour office keeps a record of every berth, crane and storage hall it lets to visiting ships. "


class FirstPrompt:
    """A stand-in model that keeps the first prompt it gets for an answer."""

    prompt = ""

    async def chat(self, messages, **_):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "optimal retrieval strategy" in system:
            return "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: single\nCLARIFICATION: none"
        if "verdict" in user.lower() and "evaluate" in system.lower():
            return "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: ok\nSUGGESTED_QUERY: none"
        if "### KNOWLEDGE BASE" in user:
            self.prompt = self.prompt or user
            return "See the passage [1]."
        return "OK"


async def prompt_for(tmp_path, monkeypatch, documents, question, compression=False):
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    app._config.retrieval.compression = compression
    for title, text in documents:
        app._retrieval._docs.add(title, text, on_duplicate="replace")
    app._retrieval.build()
    app._provider = FirstPrompt()
    await app.answer(question)
    return app._provider.prompt


@pytest.mark.asyncio
async def test_the_end_of_a_found_passage_reaches_the_model(tmp_path, monkeypatch):
    others = " ".join(f"The berth fee for {kind} boats is {fee} euros a night." for kind, fee in [
        ("fishing", 31), ("cargo", 310), ("pilot", 12), ("police", 9), ("ferry", 120), ("rowing", 5),
    ])
    text = f"{others} The berth fee for sailing boats is 47 euros a night."
    prompt = await prompt_for(tmp_path, monkeypatch, [("Harbour rules", text)], "What is the berth fee for sailing boats?")
    assert "47 euros a night" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("compression", [False, True])
async def test_a_sentence_without_the_words_of_the_question_reaches_the_model(tmp_path, monkeypatch, compression):
    """The answer to a question about weather may only speak of snow. Compression may still leave it out."""
    text = "Houston has mild weather in winter. The weather in Houston is humid. Snowfall is rare. " + FILLER * 2
    prompt = await prompt_for(tmp_path, monkeypatch, [("Houston", text)], "What weather is a rarity in Houston?", compression)
    assert "Houston has mild weather" in prompt
    assert compression or "Snowfall is rare" in prompt


@pytest.mark.asyncio
async def test_the_last_row_of_a_table_without_rules_reaches_the_model(tmp_path, monkeypatch):
    text = (
        " | December 31, 2019 | December 31, 2018\nWages and benefits owed to staff | $12,227 | $15,283\nTaxes owed | 4,354 | 4,455\n"
        "Lease liabilities | 5,109 | —\nOther amounts owed | 6,066 | 5,553\nTotal accrued liabilities | $27,756 | $25,291\n\n"
        "Accrued Liabilities\n\nAccrued liabilities consisted of the following (in thousands):"
    )
    prompt = await prompt_for(tmp_path, monkeypatch, [("Annual report", text)], "What are the total accrued liabilities at 31 December 2019?")
    assert "$27,756" in prompt
    assert "[Table units, context only:" not in prompt


@pytest.mark.asyncio
async def test_many_long_passages_stay_within_the_limit_and_keep_their_beginnings(tmp_path, monkeypatch):
    documents = [(f"Berth {i}", f"Berth {i} fee note. " + FILLER * 7 + f"The fee of berth {i} is {i} euros.") for i in range(40)]
    prompt = await prompt_for(tmp_path, monkeypatch, documents, "What is the berth fee?")
    knowledge = prompt[:prompt.index("### USER QUESTION")]
    assert len(knowledge) < 12_500
    assert knowledge.count("SOURCE [") == knowledge.count("fee note")
    assert "euros." in knowledge


ROWS = "Item | 2019 | 2018\nLand | 40 | 35\nShips | 12 | 9"


@pytest.mark.parametrize("below", [
    "Amounts in thousands",
    "(in thousands)",
    "All amounts in thousands of dollars",
    "Amounts in thousands\nDepreciation was $0.9 million.",
])
def test_a_unit_below_the_table_counts_when_no_other_table_follows(below):
    [(_, _, note)] = table_units(f"{ROWS}\n\n{below}")
    assert "thousands" in note


@pytest.mark.parametrize("below", [
    "Property consists of the following (in thousands):",
    "4. Property\n\nProperty consists of the following (in thousands):\n\nDepreciation was $0.9 million.",
    "Reconciliation of net income (amounts in thousands):",
    "NOTES TO THE STATEMENTS (continued) (in thousands, except per share amounts)",
    "Schedule of rents (in thousands)",
    "Sales rose (in thousands).",
    "Revenue grew by $128.4 million to $570.4 million.",
    "Land (in thousands):\n\nShips (in millions):",
    "x" * 1100 + "\nProperty consists of the following (in thousands):",
])
def test_text_below_a_table_that_settles_no_unit(below):
    assert table_units(f"{ROWS}\n\n{below}") == []


def test_a_caption_between_two_tables_belongs_to_the_second():
    [(start, _, note)] = table_units(f"{ROWS}\n\nLiabilities (in millions):\n\nItem | Liabilities\nLoans | 7")
    assert start > len(ROWS) and note == "column 2 only: in millions"


def test_a_caption_of_several_lines_gives_the_table_above_it_no_unit():
    assert table_units(f"{ROWS}\n\nLiabilities (in millions):\nAs of December 31, 2019\nItem | 2019\nLoans | 7") == []


def test_a_unit_above_the_table_wins():
    [(_, _, note)] = table_units(f"Amounts in millions:\n{ROWS}\n\nAmounts in thousands")
    assert "millions" in note and "thousands" not in note


@pytest.mark.parametrize(("head", "below", "expected"), [
    ("Item | Amount ($)", "Amounts in thousands", "column 2 only: in thousands, column 2 only: $"),
    ("Item | Change (%)", "Amounts in millions", "in millions, column 2 only: %"),
    ("Item | Amount ($m)", "Amounts in thousands", "column 2 only: $m"),
    ("Item | Amount ($ thousands)", "Rents (in millions)", "column 2 only: $ thousands"),
    ("Item | Change (%)", "Rents (EUR)", "column 2 only: %"),
])
def test_a_scale_below_the_table_joins_the_units_of_its_columns(head, below, expected):
    [(_, _, note)] = table_units(f"{head}\nLand | 40\nShips | 12\n\n{below}")
    assert note == expected


def test_the_text_below_is_read_only_within_reach(monkeypatch):
    from app.core import table_units as units

    monkeypatch.setattr(units, "_REACH", 1500)
    near = f"{ROWS}\n\nAmounts in thousands\n" + "Words. " * 400
    far = ROWS + "\n" + "Boats | 1 | 1\n" * 200 + "\nAmounts in thousands"
    assert [note for *_, note in units.table_units(near, around=(0, 20))] == ["in thousands"]
    assert units.table_units(far, around=(0, 20)) == []


PORT = "Port | Revenue | Staff\nLake | 4 | 12"
USD = "Port | Revenue (USD)\nLake | 4"
FINANCES = "Port | Revenue (USD) | Profit (USD) | Staff\nLake | 4 | 1 | 12"
DOLLARS = "column 2 only: USD"
BOTH = "column 2 only: in millions, column 3 only: in millions"
CURRENCIES = "column 2 only: USD, column 3 only: USD"


@pytest.mark.parametrize(("text", "expected"), [
    ("Region | Units | Net sales (USD) | Employees\nNorth | 350 | 700000 | 8\nUnits (in thousands)",
     "column 2 only: in thousands, column 3 only: USD"),
    ("Region | Values | Count\nNorth | 350 | 8\nValues (in millions)", "column 2 only: in millions"),
    ("Units (in thousands)\nRegion | Units | Employees\nNorth | 350 | 8", "column 2 only: in thousands"),
    ("Figures in thousands\nRegion | Figure USD | Count\nNorth | 350 | 8", "column 2 only: in thousands, column 2 only: USD"),
    ("Amounts in thousands\nRegion | Amount | Amounts | Count\nNorth | 350 | 20 | 8", ""),
    ("Units (in thousands) | Employees\n350 | 8", "column 1 only: in thousands"),
    ("Values (in millions) | Value | Count\n350 | 20 | 8", ""),
    ("Region | Amount | Count\nAmounts in thousands | |\nNorth | 350 | 8", "column 2 only: in thousands"),
    ("All amounts in thousands\nRegion | Amount | Count\nNorth | 350 | 8", "in thousands"),
    ("Region | Units | Employees\nNorth | 350 | 8\n(in thousands)", "in thousands"),
    ("(Amounts in thousands)\nRegion | Amount | Count\nNorth | 350 | 8", "column 2 only: in thousands"),
    ("Region | Units (USD) | Unit (EUR)\nNorth | 350 | 20\nUnits (in thousands)", "column 2 only: USD, column 3 only: EUR"),
    ("All amounts in thousands | Amount | Count\nNorth | 350 | 8", "in thousands"),
    ("Region | Units | Count\nNorth | 350 | 8 | 7\nUnits (in thousands)", ""),
    ("Amounts in thousands | Count\n350 | 8", "column 1 only: in thousands"),
    (f"{PORT}\nColumn 2 only (in millions)", "column 2 only: in millions"),
    (f"Column 2 only (in millions)\n{PORT}", "column 2 only: in millions"),
    (f"{PORT}\nColumn 8 only (in millions)", ""),
    (f"{PORT}\nRevenue (in millions)", "column 2 only: in millions"),
    (f"{USD}\nTable 2. Expenses\nAmounts in millions of euros", DOLLARS),
    (f"{USD}\n> Table 2. Expenses (in millions of euros)", DOLLARS),
    (f"{USD}\nTabla 2. Ventas (EUR millions)", DOLLARS),
    ("Port | Revenue\nLake | 4\nTabla 2. Ventas (EUR)", ""),
    (f"{USD}\n「表2 支出」\nAmounts in millions of euros", DOLLARS),
    (f"{USD}\nGastos previstos\nAmounts in millions of euros", DOLLARS),
    (f"{USD}\nColumn 2 only\nAmounts in millions of euros", DOLLARS),
    (f"{ROWS}\nAmounts in thousands\nTable 2. Costs\nAmounts in millions", "in thousands"),
    (f"{ROWS}\n\nBALANCE SHEET DATA\n\n(In thousands)", ""),
    ("Port | Revenue (USD) | Staff\nLake | 4 | 12\nRevenue (in millions)", f"column 2 only: in millions, {DOLLARS}"),
    (" | Revenue | Staff\nLake | 4 | 12\nRevenue (in millions)", "column 2 only: in millions"),
    (f"{USD}\n2. Expenses (in millions of euros)", DOLLARS),
    (f"{USD}\n2. Expenses\nAmounts in millions of euros", DOLLARS),
    (f"{USD}\n2. Expenses\nExpenses (in millions of euros)", DOLLARS),
    (f"{USD}\n2. Expenses\nExpenses (in millions):", DOLLARS),
    (f"{FINANCES}\nRevenue and profit (in millions)", f"{BOTH}, {CURRENCIES}"),
    (f"Revenue, profit (in millions)\n{FINANCES}", f"{BOTH}, {CURRENCIES}"),
    (f"{FINANCES}\nRevenue and costs (in millions)", CURRENCIES),
    (f"{FINANCES}\nExpenses (in millions):", CURRENCIES),
    (f"Expenses (in millions):\n{FINANCES}", CURRENCIES),
    (f"{FINANCES}\n2. Expenses\nExpenses (in millions):", CURRENCIES),
    (f"{PORT}\n2. Revenue\nRevenue (in millions):", ""),
    (f"{PORT}\nRevenue (net) (in millions)", ""),
    (f"{PORT}\nRevenue, profit and rent (in millions)", ""),
    ("Port | Revenue | Profit | Rent | Staff\nLake | 4 | 2 | 1 | 12\nRevenue, profit and rent (in millions)",
     f"{BOTH}, column 4 only: in millions"),
    ("Table 3. Fleet costs (£ millions)\nFleet | Price\nBlue | 72", ""),
    ("Lease schedule (USD in thousands, except per share)\nPier | Rent | Change (%)\nLake | 4 | 9", "column 3 only: %"),
    ("Table 1 (USD in millions, except ratios)\n| Metric | Value |\n|---|---|\n| EPS | 1.22 |", ""),
    ("Rent (in millions)\nFleet | Price\nBlue | 72", ""),
    ("Other costs (in thousands)\nFleet | Price\nRed | 3", ""),
    (f"{PORT}\nRevenue (in millions)\nOther expenses\nAmounts in thousands", "column 2 only: in millions"),
    ("Item | Date 1 | Date 2\n |  | (in thousands)\nRent | 3 | 4", ""),
])
def test_scope_of_table_notes(text, expected):
    assert [note for _, _, note in table_units(text)] == ([expected] if expected else [])


async def port_evidence(tmp_path, monkeypatch, count, question, size=1614):
    from app.core.gatherer import EvidenceBundle, EvidenceChunk

    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    app._config.retrieval.compression = False
    app._config.retrieval.merge_adjacent_chunks = False
    app._config.retrieval.max_merged_chars = 2800
    app._provider = FirstPrompt()
    docs = []
    for i in range(count):
        fee = f"The annual harbour lease fee at port {i} is {1000 + i} euros."
        text = fee if size is None else (FILLER * 24)[:size - len(fee) - 2] + ". " + fee
        docs.append(app._retrieval._docs.add(f"Port {i:02d}", text))

    async def gather(*args, **kwargs):
        chunks = [EvidenceChunk(doc.id, doc.title, doc.text, 1, doc_id=doc.id,
                                start_char=0, end_char=len(doc.text)) for i, doc in enumerate(docs)]
        return EvidenceBundle(chunks, 1, 0, {})

    monkeypatch.setattr(app._gatherer, "gather", gather)
    await app.answer(question)
    evidence = app._provider.prompt.split("information):\n", 1)[1].split("\n\n### USER QUESTION:", 1)[0]
    for doc in docs:
        assert f"title: {doc.title} | chunk: {doc.id} |" in evidence
    return evidence


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [8, 40, 100])
async def test_every_port_keeps_the_sentence_about_its_fee(tmp_path, monkeypatch, count):
    evidence = await port_evidence(tmp_path, monkeypatch, count, "What is the annual harbour lease fee?")
    assert evidence.count(" SOURCE [") == count
    assert evidence.count(" euros.") == count
    for i, source in enumerate(evidence.split(" SOURCE [")[1:]):
        assert f"{i + 1}] | title: Port {i:02d}" in source
        assert f"port {i} is {1000 + i} euros." in source
    if count == 100:
        assert len(evidence) > 12_000 and FILLER * 3 not in evidence
    else:
        assert len(evidence) <= 12_000


@pytest.mark.asyncio
async def test_previews_and_labels_can_exceed_the_expansion_limit(tmp_path, monkeypatch):
    evidence = await port_evidence(tmp_path, monkeypatch, 40, "What does the harbour office record about each berth?")
    assert evidence.count(" SOURCE [") == 40
    assert len(evidence) > 12_000
    assert evidence.endswith(" END>>>")


@pytest.mark.asyncio
async def test_the_merge_setting_does_not_lengthen_an_ordinary_passage(tmp_path, monkeypatch):
    evidence = await port_evidence(tmp_path, monkeypatch, 1, "What does the harbour office record about each berth?", size=1973)
    body = evidence.split("trust: unverified>>>\n")[1].split("\n<<<")[0]
    assert body == (FILLER * 24)[:1800] + "..."


@pytest.mark.asyncio
async def test_a_clipped_passage_keeps_a_match_beyond_the_cut(tmp_path, monkeypatch):
    evidence = await port_evidence(tmp_path, monkeypatch, 8, "What is the annual harbour lease fee?", size=1973)
    assert evidence.count(" euros.") == 8
    assert len(evidence) <= 12_000


def test_long_labels_and_datamarked_previews_stay_whole():
    from app.core.evidence_framing import render_evidence_block
    from app.core.table_units import render_table_passages

    passages = [{"number": i, "title": "Annual report " * 30, "chunk_id": f"part-{i}", "body": f"Fee {i} " + "^" * 190}
                for i in range(1, 41)]
    evidence = render_table_passages(passages, {}, [], None, "mark", datamark_unverified=True, redact=str)

    assert evidence == render_evidence_block(passages, "mark", datamark_unverified=True)
    for i in range(1, 41):
        assert f"chunk: part-{i} " in evidence and f"Fee^{i}^" in evidence


def test_every_source_keeps_its_number_even_when_the_labels_alone_exceed_the_limit():
    from app.core.table_units import render_table_passages

    passages = [{"number": i, "chunk_id": f"part-{i}", "body": "Annual fee"} for i in range(1, 201)]
    evidence = render_table_passages(passages, {}, [], None, "mark", datamark_unverified=False, redact=str)
    assert len(evidence) > 12_000
    assert 200 == len(passages) == evidence.count(" SOURCE [") == evidence.count("Annual fee")
    assert f"SOURCE [{len(passages)}]" in evidence
    assert evidence.endswith("<<<mark END>>>")


@pytest.mark.parametrize("compression", [False, True])
@pytest.mark.parametrize("count", [80, 1])
@pytest.mark.asyncio
async def test_respects_the_redaction_setting(tmp_path, monkeypatch, compression, count):
    from app.core.gatherer import EvidenceBundle, EvidenceChunk
    from test_screening_enforcement import RecordingProvider

    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    app._config.data_policy.pii_redaction_required = True
    app._config.retrieval.compression = compression
    app._config.retrieval.merge_adjacent_chunks = False
    app._provider = provider = RecordingProvider("See the passage [1].")
    prefix = "Contact " if count == 80 else (FILLER * 12)[:app._shown_letters() - 10] + " "
    docs = [app._retrieval._docs.add(f"Port {i} desk{i}@example.org",
                                    f"{prefix}office{i}@example.org for the annual harbour lease fee at port {i}.")
            for i in range(count)]

    async def gather(*args, **kwargs):
        return EvidenceBundle([EvidenceChunk(doc.id, doc.title, doc.text, 1, doc_id=doc.id) for doc in docs], 1, 0, {})

    monkeypatch.setattr(app._gatherer, "gather", gather)
    await app.answer("What is the annual harbour lease fee?")
    assert provider.generator_calls() and "retrieval quality evaluator" in provider.all_text()
    assert all("office0" not in str(call) and "desk0" not in str(call) for call in provider.generator_calls())
    assert "office0" not in provider.all_text() and "desk0" not in provider.all_text()


@pytest.mark.asyncio
async def test_all_eighty_fees_keep_their_chunk_ids(tmp_path, monkeypatch):
    evidence = await port_evidence(tmp_path, monkeypatch, 80, "What is the annual harbour lease fee?", size=None)
    assert len(evidence) > 12_000 and "…" not in evidence
    assert evidence.count(" euros.") == 80
    for i, source in enumerate(evidence.split(" SOURCE [")[1:]):
        assert f"{i + 1}] | title: Port {i:02d}" in source
        assert f"port {i} is {1000 + i} euros." in source


@pytest.mark.parametrize(("header", "expected"), [
    ("Port | Revenue (USD) | Staff", "column 2 only: in millions, column 2 only: USD"),
    (" | Revenue | Staff", "column 2 only: in millions"),
    (" | Revenue | Staff |", "column 2 only: in millions"),
    ("Port | Revenue (USD) | Revenue (EUR)", "column 2 only: USD, column 3 only: EUR"),
    ("Port | Revenue USD | Staff", "column 2 only: in millions, column 2 only: USD"),
])
def test_a_named_column_keeps_its_position(header, expected):
    [(_, _, note)] = table_units(f"{header}\nLake | 4 | 12\nRevenue (in millions)")
    assert note == expected


@pytest.mark.parametrize("headers", [
    " |  | Payments by period (in thousands) | \nLease | First year | Later years | Total",
    "Lease | First year | Later years | Total\n |  | (in thousands) | ",
])
def test_a_heading_spanning_several_periods_has_no_single_column(headers):
    assert not table_units(f"{headers}\nLake | 4 | 8 | 12")


def test_a_ragged_header_does_not_identify_a_column():
    assert not table_units(" | Revenue | Staff\nLake | 4 | 12 | 9\nRevenue (in millions)")


def test_the_second_header_row_keeps_empty_cells_too():
    [(_, _, note)] = table_units("Port | Revenue | Growth\n | USD | %\nLake | 4 | 12")
    assert note == "column 2 only: USD, column 3 only: %"


@pytest.mark.asyncio
@pytest.mark.parametrize(("retry", "size"), [(None, 1053), (None, 1973), ("success", 1053), ("restore", 1053)])
async def test_later_checks_see_the_passages_of_the_kept_draft(tmp_path, monkeypatch, retry, size):
    from app.core.evidence_contract import EvidenceContractResult
    from app.core.gatherer import EvidenceBundle, EvidenceChunk
    from app.core.providers import ProviderError
    from test_screening_enforcement import RecordingProvider

    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=bool(retry))
    app._config.retrieval.compression = False
    app._config.retrieval.merge_adjacent_chunks = False
    app._config.retrieval.self_rag_critic = True
    fee = "The annual harbour lease fee is 1500 euros."
    text = (FILLER * 24)[:size - len(fee) - 2] + ". " + fee
    first = app._retrieval._docs.add("Lease", text)
    extra = app._retrieval._docs.add("Renewal", "The renewal costs 470 euros.")

    async def gather(query, *args, **kwargs):
        doc = extra if query == "renewal" else first
        return EvidenceBundle([EvidenceChunk(doc.id, doc.title, doc.text, 1, doc_id=doc.id)], 1, 0, {})

    def contract(answer, chunks):
        return EvidenceContractResult([], [], 0.0, len(chunks) > 1, ["renewal"])

    class Provider(RecordingProvider):
        def _reply(self, messages):
            if "### KNOWLEDGE BASE" in messages[-1]["content"] and retry == "restore" and len(self.generator_calls()) == 2:
                raise ProviderError("Stopped")
            if "citation repair" in messages[0]["content"]:
                return "The annual harbour lease fee is 1500 euros [1]."
            return super()._reply(messages)

    monkeypatch.setattr(app._gatherer, "gather", gather)
    monkeypatch.setattr(app._evidence_contract, "verify_answer", contract)
    app._provider = provider = Provider("The annual harbour lease fee is 1500 euros [99].")
    await app.answer("What is the annual harbour lease fee?")
    prompts = [call[-1]["content"] for call in provider.generator_calls()]
    assert fee in prompts[0] and (text in prompts[0]) == (size <= 1800)
    if retry:
        assert extra.text in prompts[1]
    kept = prompts[1 if retry == "success" else 0].split("information):\n")[1].split("\n\n### USER QUESTION")[0]
    assert (extra.text in kept) == (retry == "success")
    for role in ("citation repair", "precise quality evaluator"):
        checks = [call[-1]["content"] for call in provider.calls if role in call[0]["content"]]
        assert checks and kept in checks[0]


@pytest.mark.asyncio
async def test_an_unmerged_table_keeps_twice_the_chunk_size(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    rows = "| Port | Annual fee |\n|---|---|\n" + "".join(f"| Pier {i} | {i} euros |\n" for i in range(85))
    last = " | 815 euros |"
    text = rows + "| " + "Lake".ljust(1998 - len(rows) - len(last) - 2) + last
    assert len(text) == 1998
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, [("fees", "Fees", text)], chunk_size=1200,
                                      compression=False, merge_adjacent_chunks=False)
    app._config.retrieval.chunk_size = 1200
    await ask(app, "What is the annual fee?")
    assert text in provider.generator_calls()[0][-1]["content"]
