"""The model is shown what the search found, not only how each passage begins."""

import pytest
from test_answer_confidence import answer_pipeline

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


@pytest.mark.asyncio
async def test_many_long_passages_stay_within_the_limit_and_keep_their_beginnings(tmp_path, monkeypatch):
    documents = [(f"Berth {i}", f"Berth {i} fee note. " + FILLER * 7 + f"The fee of berth {i} is {i} euros.") for i in range(40)]
    prompt = await prompt_for(tmp_path, monkeypatch, documents, "What is the berth fee?")
    knowledge = prompt[:prompt.index("### USER QUESTION")]
    assert len(knowledge) < 12_500
    assert knowledge.count("SOURCE [") == knowledge.count("fee note")
    assert "euros." in knowledge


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


@pytest.mark.asyncio
@pytest.mark.parametrize(("monthly", "count", "merge"), [(False, 8, True), (True, 8, True), (False, 40, True), (False, 40, False)])
async def test_long_reports_leave_room_for_the_last_rate(tmp_path, monkeypatch, monthly, count, merge):
    from test_screening_enforcement import ask, build_pipeline

    documents = []
    for i in range(count - 1):
        report = f"Annual rent at Lake in year {2000+i}. "
        if monthly:
            report += "".join(f"Month {n}: {FILLER}" for n in range(1, 13)) + FILLER * 2
        else:
            report += FILLER * 15
        documents.append((f"port-{i}", f"Port {i}", report))
    rows = "| Port | Charge (USD) |\n|---|---|\n" + "".join(f"| Harbour {i} | {22+i} |\n" for i in range(24))
    rates = rows + "| Lake | 913 |"
    documents.append(("rates", "Rates", rates))
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, documents, chunk_size=400, compression=False,
                                      top_n=count, dense_k=count, sparse_k=count, merge_adjacent_chunks=merge)
    await ask(app, "What is the annual rent at Lake?")
    evidence = provider.generator_calls()[0][-1]["content"].split("information):\n")[1].split("\n\n### USER QUESTION")[0]
    assert evidence.count(" SOURCE [") == count
    assert "column 2 only: USD" in evidence
    assert rates in evidence
    assert len(evidence) <= 12_000


@pytest.mark.asyncio
async def test_a_separator_in_a_heading_keeps_the_matching_sentence(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    fee = "The annual rent at Lake is 913 euros."
    text = "Visitor guide | Lake District. " + FILLER * 19 + fee
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, [("guide", "Guide", text)], chunk_size=600, compression=False)
    app._config.retrieval.chunk_size = 600
    await ask(app, "What is the annual rent at Lake?")
    assert fee in provider.generator_calls()[0][-1]["content"]


@pytest.mark.asyncio
async def test_a_second_price_is_not_taken_for_the_first(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    text = "Annual rent at Lake is €913.50 for a warehouse. " + FILLER * 19 + "Small boats. Annual rent at Lake is €913."
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, [("rent", "Rent", text)], chunk_size=600, compression=False)
    app._config.retrieval.chunk_size = 600
    await ask(app, "What is the annual rent at Lake?")
    prompt = provider.generator_calls()[0][-1]["content"]
    assert "€913.50 for a warehouse." in prompt
    assert "Annual rent at Lake is €913." in prompt.replace("€913.50", "")


def test_table_rows_that_only_the_longer_text_shows_get_their_unit(tmp_path, monkeypatch):
    from dataclasses import replace

    from app.core.documents import Document
    from app.core.gatherer import EvidenceChunk
    from app.core.orchestrator import _RequestRedactor
    from app.core.source_screening import SourceScreener
    from app.core.table_units import render_table_passages

    head = "| Region | Sales (EUR millions) |\n|---|---|\n| West | 7 |\n"
    part = "| North | 8 |\n| South | 9 |\n\n" + FILLER * 2 + "The harbour district sold best in spring."
    text = head + part
    chunk = EvidenceChunk("sales-1", "Sales", part, 1, doc_id="sales", start_char=len(head), end_char=len(text),
                          novelty_text=part, preview_query="When did the harbour district sell best?")
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    copies = [replace(chunk)]
    passages, _, longer, candidates = app._format_uncompressed(copies, {chunk.id: chunk}, set(), 1800, _RequestRedactor(False))
    assert "| North" not in passages[0]["body"] and not longer
    shown = render_table_passages(passages, longer, copies, SourceScreener({"sales": Document("sales", "Sales", text, {})}),
                                  "mark", datamark_unverified=False, redact=str, candidates=candidates)
    assert "| North | 8 |" in shown
    assert "millions" in shown


@pytest.mark.asyncio
async def test_a_retry_keeps_the_start_of_a_new_passage(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    documents = [(f"port-{i}", f"Port {i}", f"Annual rent at Lake in year {2000+i}. " + FILLER * 15) for i in range(7)]
    documents.append(("lease", "Lease", "The lease costs 847 euros per year. " + FILLER * 15
                      + "Annual rent at Lake is payable in May."))
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, documents, chunk_size=400, compression=False)
    chat = provider.chat

    async def refuse(messages, *args, **kwargs):
        await chat(messages, *args, **kwargs)
        return "I cannot answer the question."

    monkeypatch.setattr(provider, "chat", refuse)
    await ask(app, "What is the annual rent at Lake?")
    prompts = [call[-1]["content"] for call in provider.generator_calls()]
    assert len(prompts) > 1
    assert "847 euros" in prompts[-1]


@pytest.mark.parametrize("first", ["12 500", "12\u202f500", "12’500", "12٬500", "12.5", "112", "12", "12a"])
def test_a_number_beyond_the_cut_is_missed_even_when_an_earlier_one_looks_like_it(first):
    from app.core.table_units import _keeps

    source = f"Passengers: {first}. {FILLER * 19}Passengers: 12"
    assert not _keeps(source[:1800], source, "Passengers: 12")
    assert _keeps(source, source, "Passengers: 12")


def test_an_excerpt_joined_with_spaces_is_found_in_text_without_them():
    from app.core.table_units import _keeps

    source = "港の家賃です。年間913ユーロです。五月に払います。" + "倉庫は北にあります。" * 9
    assert _keeps(source[:60], source, "港の家賃です。 年間913ユーロです。 … 五月に払います。")
    assert not _keeps(source[:20], source, "五月に払います。")


@pytest.mark.asyncio
async def test_the_count_after_a_forecast_with_a_spaced_number_stays(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    text = ("Lake airstrip. Opening day. The airport expects the following traffic in its first year:\nPassengers: 12 500. "
            + FILLER * 19 + "Passengers: 12")
    app, provider, _ = build_pipeline(tmp_path, monkeypatch, [("air", "Airstrip", text)], chunk_size=600, compression=False)
    app._config.retrieval.chunk_size = 600
    await ask(app, "How many passengers used Lake airstrip on opening day?")
    assert "Passengers: 12" in provider.generator_calls()[0][-1]["content"].replace("12 500", "")


def main_passages(app, query, chunks, merged, screener, render):
    """Reserve the old base, add notes that fit, then stop at the first table that won't fit."""
    from dataclasses import replace

    from app.core.table_units import add_table_units, contains_table

    chunks = [replace(c) for c in chunks]
    app._retrieval_evaluator.filter_relevant_sentences(query, [c for c in chunks if c.preview_query and c.id not in merged])
    chosen, _ = app._compressor.format_passages(chunks)
    longer = {}
    for i, chunk in enumerate(chunks):
        if len(chunk.snippet) > 200 and contains_table(chunk.snippet):
            limit = 1800 if chunk.id in merged else 800
            body = chunk.snippet[:limit] + ("..." if len(chunk.snippet) > limit else "")
            longer[i] = {**chosen[i], "body": body}
        elif chunk.id in merged:
            chosen[i]["body"] = chunk.snippet
    room = 12_000 - len(render(chosen))
    if room > 0:
        notes = [p.copy() for p in chosen]
        add_table_units([*notes, *longer.values()], chunks, screener)
        for candidates, stop_on_miss in [(enumerate(notes), False), (longer.items(), True)]:
            for i, candidate in candidates:
                cost = len(render([candidate])) - len(render([chosen[i]]))
                if cost <= room:
                    chosen[i] = candidate
                    room -= cost
                elif stop_on_miss:
                    break
    return chosen


def test_preserves_main_table_rows_and_merged_text(tmp_path, monkeypatch):
    import random
    import re
    from dataclasses import replace

    from app.core import table_units
    from app.core.documents import Document
    from app.core.evidence_framing import render_evidence_block, undatamark_text
    from app.core.gatherer import EvidenceChunk
    from app.core.orchestrator import _RequestRedactor
    from app.core.source_screening import SourceScreener

    expand = table_units._expand_passages
    bases = []

    def record(chosen, candidates, room, render):
        bases.append(render(chosen))
        expand(chosen, candidates, room, render)

    monkeypatch.setattr(table_units, "_expand_passages", record)
    query = "What is the annual rent?"
    rng = random.Random(310)
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=False)
    for trial in range(320):
        marked = rng.choice([False, True])

        def render(block):
            return render_evidence_block(block, "mark", datamark_unverified=marked)

        chunks, docs, merged, tables = [], {}, set(), set()
        for i in range(1 + trial % 40):
            name = f"port-{i}"
            title = name + " | Harbour" * rng.choice([0, 1, 2, 60])
            if rng.randrange(4) == 0:
                merged.add(name)
            if rng.choice([True, False]):
                tables.add(i)
                text = "| Pier | Fee (USD) |\n|---|---|\n" + "\n".join(
                    f"| {name} dock {j} | {i+j} |" for j in range(rng.randint(1, 65)))
            else:
                heading = rng.choice(["Guide | Lake District.", "Lake\tDistrict.", "Annual rent."])
                text = f"{name} {heading} " + FILLER * rng.randint(1, 17) + f"The annual rent is {i} euros."
            docs[name] = Document(name, title, text, {})
            chunks.append(EvidenceChunk(name, title, text, 1, doc_id=name, start_char=0, end_char=len(text), novelty_text=text,
                                        preview_query=rng.choice([query, query, query, ""])))

        screener = SourceScreener(docs)
        expected = main_passages(app, query, chunks, merged, screener, render)
        bases.clear()
        copies = [replace(c) for c in chunks]
        passages, _, longer, candidates = app._format_uncompressed(
            copies, {c.id: c for c in chunks}, merged, 1800, _RequestRedactor(False)
        )
        actual = table_units.render_table_passages(passages, longer, copies, screener, "mark", datamark_unverified=marked,
                                                   redact=str, candidates=candidates)
        base = render(expected)
        if len(base) < 12_000:
            assert bases == [base]
        else:
            assert actual == base and not bases
        assert len(actual) <= max(12_000, len(base))
        sources = actual.split("<<<mark SOURCE ")[1:]
        assert len(sources) == len(expected)
        for i, passage in enumerate(expected):
            body = sources[i].split("\n", 1)[1].rsplit("\n<<<mark END>>>", 1)[0]
            if i in tables or passage["chunk_id"] in merged:
                expected_text = render([passage]).split("\n", 2)[2].rsplit("\n", 1)[0]
                assert expected_text.removesuffix("...") in body, (trial, i)
            if marked:
                body = undatamark_text(body)
            note = r"\[Table units, context only: [^\n]*\]\n"
            assert all(n in body for n in re.findall(note, passage["body"]))
            pieces = re.sub(note, "", passage["body"]).removesuffix("...").split(" … ")
            text = " ".join(re.sub(note, "", body).split())
            assert all(" ".join(piece.split()) in text for piece in pieces), (trial, i)
            assert chunks[i].snippet == docs[chunks[i].id].text
