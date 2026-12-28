"""A follow-up answer needs a citation to something new in its prompt."""

from types import SimpleNamespace

import pytest
from test_answer_confidence import answer_pipeline
from test_follow_up_search import DRAFT, QUESTION, TwoSteps, chunk
from test_screening_enforcement import build_pipeline

from app.core import orchestrator
from app.core.evidence_contract import EvidenceContract
from app.core.evidence_framing import render_evidence_block
from app.core.gatherer import EvidenceChunk
from app.core.memory import ConversationMemory
from app.core.providers import ProviderError

SAILOR = "The sailor Orla Vint died in Quarrowby in 1902."
COUNTY = "Quarrowby is in Marlshire."
FINAL = "Quarrowby is in Marlshire [2]."


def test_rendered_bodies_follow_prompt_order_before_datamarking():
    passages = [{"number": i, "body": body} for i, body in enumerate([SAILOR, COUNTY], 1)]
    block = render_evidence_block(passages, "boundary", datamark_unverified=True)
    assert block.bodies == (SAILOR, COUNTY)
    assert render_evidence_block([], "boundary").bodies == ()


def test_cache_changes_with_the_follow_up_policy(tmp_path, monkeypatch):
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=True)
    key = app._cache_config_hash(None)
    monkeypatch.setattr(orchestrator, "_CONTRACT_RETRY_VERSION", 0, raising=False)
    assert app._cache_config_hash(None) != key


@pytest.mark.parametrize("name", ["東京", "القاهرة", "O’Neill", "गुवाहाटी", "Jean-Luc"])
def test_follow_up_keeps_the_whole_name(name):
    text = f"The sailor Orla Vint died in {name}."
    assert EvidenceContract().follow_up_query(QUESTION, text, [chunk(text)]) == QUESTION + " " + name


class Scripted(TwoSteps):
    def __init__(self, *answers):
        super().__init__()
        self.answers = answers
        self.systems = []

    async def chat(self, messages, **kwargs):
        if not messages[0]["content"].startswith("You are JR AutoRAG Assistant"):
            return await super().chat(messages, **kwargs)
        self.systems.append(messages[0]["content"])
        self.prompts.append(messages[-1]["content"])
        reply = self.answers[min(len(self.prompts), len(self.answers)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def chat_stream(self, messages, **kwargs):
        yield await self.chat(messages, **kwargs)


def scripted(tmp_path, monkeypatch, *answers, additions=(COUNTY,), passage=SAILOR, offset=None, second=False):
    app, _, _ = build_pipeline(tmp_path, monkeypatch, [("sailor", "Orla Vint", " ".join([passage, *additions]))],
                               enforce_evidence_contract=True, compression=False, chunk_size=200)
    app._provider = model = Scripted(*answers)
    searches = []
    gather = app._gatherer.gather
    initial = []

    async def search(query, **kwargs):
        if not model.prompts:
            bundle = await gather(query, **kwargs)
            for shown in bundle.chunks:
                shown.snippet = passage
                shown.start_char = shown.end_char = offset
            if second:
                bundle.chunks.append(EvidenceChunk("ship", "Orla Vint", "Orla sailed on the Morning Star.", 0.1,
                                                   doc_id="sailor", retrieval_rank=2))
            initial[:] = bundle.chunks
            return bundle
        searches.append(query)
        hits = list(initial)
        if len(searches) <= len(additions):
            hits.append(EvidenceChunk(f"part-{len(searches)}", "Orla Vint", additions[len(searches) - 1],
                                      1, doc_id="sailor", start_char=offset, end_char=offset))
        return SimpleNamespace(chunks=hits)

    monkeypatch.setattr(app._gatherer, "gather", search)
    return app, model, searches


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("question", "draft", "more", "reply", "keep"), [
    ("Where did the sailor Orla Vint die?", "Quarrowby [1].", COUNTY, "Marlshire [1].", True),
    (QUESTION, "Quarrowby [1]. County unknown.", COUNTY, "Marlshire [1].", True),
    (QUESTION, DRAFT, "Quarrowby is a fishing village.", "It is in Dunshire.", True),
    (QUESTION, DRAFT, COUNTY, "Marlshire [72].", True),
    (QUESTION, DRAFT, COUNTY, "Marlshire [3].", True),
    (QUESTION, DRAFT, COUNTY, "[2]", True),
    (QUESTION, DRAFT, COUNTY, "", True),
    (QUESTION, DRAFT, COUNTY, ProviderError("busy"), True),
    (QUESTION, DRAFT, COUNTY, TimeoutError(), True),
    (QUESTION, "Quarrowby [1].", COUNTY, FINAL, False),
    (QUESTION, "Quarrowby [1]. County unknown.", COUNTY, "Marlshire [2].", False),
    (QUESTION, DRAFT, COUNTY, "It was Quarrowby [1]. Marlshire [2].", False),
    (QUESTION, DRAFT, "Quarrowby is in Marlshire, a rural county with many small villages.", FINAL, False),
    ("¿En qué condado está el pueblo donde murió Orla Vint?", DRAFT, "Quarrowby está en Marlshire.", "Marlshire [2].", False),
    ("Is the town where Orla Vint died a port?", DRAFT, "Quarrowby is a port.", "Yes [2].", False),
    ("¿Es un puerto el pueblo donde murió Orla Vint?", DRAFT, "Quarrowby es un puerto.", "Sí [2].", False),
    ("How many people live where Orla Vint died?", "Quarrowby [1]. Population unknown.",
     "Quarrowby has 450 residents.", "450 [2].", False),
])
async def test_selection(tmp_path, monkeypatch, question, draft, more, reply, keep, stream):
    app, model, searches = scripted(tmp_path, monkeypatch, draft, reply, additions=[more], offset=0, second=True)
    tokens = []
    result = await app.answer(question, on_token=tokens.append if stream else None)
    assert len(model.prompts) == 2
    assert model.prompts[1].count(SAILOR) == 1 and more in model.prompts[1]
    assert result["answer"] == (draft if keep else reply)
    assert not any(step["name"] == "generation_retry" for step in result["steps"])
    assert "".join(tokens) == (draft if stream else "")
    assert len(result["sources"]) == (2 if keep else 3)
    if not keep:
        assert more in result["sources"][1]["snippet_preview"]
    else:
        baseline, _, _ = scripted(tmp_path / "baseline", monkeypatch, draft, additions=(), offset=0, second=True)
        original = await baseline.answer(question)
        for field in ("confidence", "sources", "claim_verifications"):
            assert result[field] == original[field]
    assert len(searches) == len(set(searches)) <= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("additions", [(), (SAILOR,), (COUNTY,)])
async def test_no_follow_up_generation_without_a_new_visible_passage(tmp_path, monkeypatch, additions, stream):
    app, model, searches = scripted(tmp_path, monkeypatch, DRAFT, FINAL, additions=additions)
    if additions == (COUNTY,):
        app._config.retrieval.compression = True
        app._compressor.max_tokens = 14
    tokens = []
    result = await app.answer(QUESTION, document_ids=["sailor"], on_token=tokens.append if stream else None)
    assert "".join(tokens) == (DRAFT if stream else "")
    assert result["answer"] == DRAFT and len(model.prompts) == 1
    assert searches == [QUESTION + " Quarrowby"]


@pytest.mark.asyncio
async def test_names_outside_the_rendered_evidence_stay_out_of_follow_ups(tmp_path, monkeypatch):
    passage = "The sailor Orla Vint died in a coastal town. Orla died in Quarrowby."
    app, model, searches = scripted(tmp_path, monkeypatch, "Quarrowby [1].", passage=passage)
    app._config.retrieval.compression = True
    app._compressor.max_tokens = 14
    await app.answer(QUESTION)
    assert "Quarrowby" not in model.prompts[0]
    assert all("Quarrowby" not in s for s in searches)


@pytest.mark.asyncio
@pytest.mark.parametrize("number", [2, 3])
async def test_two_distinct_searches_can_use_either_new_source(tmp_path, monkeypatch, number):
    first = "Quarrowby is near Eastport in Marlshire."
    second = "Eastport is a port in Marlshire."
    retry = "Quarrowby is near Eastport."
    final = f"Marlshire [{number}]."
    app, model, searches = scripted(tmp_path, monkeypatch, DRAFT, retry, final, additions=[first, second])
    result = await app.answer(QUESTION)
    assert len(searches) == len(set(searches)) == 2
    assert len(model.prompts) == 3 and result["answer"] == final
    assert all(prompt.count(SAILOR) == 1 for prompt in model.prompts)
    assert model.prompts[2].count(first) == model.prompts[2].count(second) == 1


@pytest.mark.parametrize("offset", [None, 0, -1])
def test_compare_id_and_text_when_positions_are_missing(offset):
    old = EvidenceChunk("a", "sailor", SAILOR, 1, doc_id="d", start_char=offset, end_char=offset)
    fresh = EvidenceChunk("b", "county", COUNTY, 1, doc_id="d", start_char=offset, end_char=offset)
    assert not orchestrator._already_shown(fresh, [old])
    fresh.snippet = SAILOR
    assert orchestrator._already_shown(fresh, [old])
    fresh.id, fresh.snippet = "a", COUNTY
    assert orchestrator._already_shown(fresh, [old])


@pytest.mark.asyncio
async def test_no_repeat_search_or_email_in_follow_up(tmp_path, monkeypatch):
    address = "Mariner@example.org"
    passage = f"{SAILOR} Orla Vint wrote to {address}."
    draft = DRAFT + f" Orla Vint wrote to {address}."
    app, _, searches = scripted(tmp_path, monkeypatch, draft, draft, passage=passage)
    await app.answer(QUESTION)
    assert searches == [QUESTION + " Quarrowby"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("corrected", [False, True])
async def test_pier_refusal_needs_a_new_citation(tmp_path, monkeypatch, stream, corrected):
    question = "When did the north pier open?"
    draft = "I cannot answer when the north pier opened. The report says the south pier in Greenwich opened in May [1]."
    reply = "The north pier opened in March [2]." if corrected else "The south pier opened in May [1]."
    app, model, searches = scripted(tmp_path, monkeypatch, draft, reply, passage="The south pier in Greenwich opened in May.",
                                       additions=["The north pier in Greenwich opened in March."])
    tokens = []
    result = await app.answer(question, on_token=tokens.append if stream else None)
    assert len(model.prompts) == 2
    assert searches[0] == question + " Greenwich"
    assert result["answer"] == (reply if corrected else draft)
    assert "".join(tokens) == (draft if stream else "")
    assert len(result["sources"]) == (2 if corrected else 1)


@pytest.mark.asyncio
async def test_last_follow_up_is_scored(tmp_path, monkeypatch):
    retry = "Quarrowby is near Eastport."
    final = "Quarrowby is in Marlshire [3]."
    app, model, _ = scripted(tmp_path, monkeypatch, DRAFT, retry, final,
                             additions=["Quarrowby lies near Eastport.", COUNTY])
    result = await app.answer(QUESTION)
    assert len(model.prompts) == 3 and result["answer"] == final
    assert result["confidence"]["evidence_contract_pass"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_search_timeout_keeps_the_draft(tmp_path, monkeypatch, stream):
    app, model, _ = scripted(tmp_path, monkeypatch, DRAFT)
    gather = app._gatherer.gather

    async def timeout(query, **kwargs):
        if model.prompts:
            raise TimeoutError
        return await gather(query, **kwargs)

    monkeypatch.setattr(app._gatherer, "gather", timeout)
    tokens = []
    result = await app.answer(QUESTION, on_token=tokens.append if stream else None)
    assert len(model.prompts) == 1 and result["answer"] == DRAFT
    assert "".join(tokens) == (DRAFT if stream else "")


@pytest.mark.asyncio
@pytest.mark.parametrize("contract", [False, True])
async def test_original_retry_can_correct_the_pier_date_on_unchanged_evidence(tmp_path, monkeypatch, contract):
    text = "The south pier opened in May. The north pier opened in March."
    app, _, _ = build_pipeline(tmp_path, monkeypatch, [("port", "Port", text)], enforce_evidence_contract=contract)
    draft = "I cannot answer when the north pier opened. The report says the south pier opened in May [1]."
    corrected = "The north pier opened in March [1]."
    app._provider = model = Scripted(draft, corrected)
    if not contract:
        reflect = app._reflector.reflect

        def request_retry(**kwargs):
            result = reflect(**kwargs)
            result.should_retry = True
            return result

        monkeypatch.setattr(app._reflector, "reflect", request_retry)
    tokens = []
    result = await app.answer("When did the north pier open?", on_token=tokens.append)
    assert "".join(tokens) == draft + corrected * (len(model.prompts) - 1)
    assert all("NO_ANSWER" not in system for system in model.systems)
    assert len(model.prompts) >= 2 and result["answer"] == corrected
    assert all(prompt.count(text) == 1 for prompt in model.prompts)


@pytest.mark.asyncio
async def test_draft_streams_before_the_follow_up_starts(tmp_path, monkeypatch):
    app, model, _ = scripted(tmp_path, monkeypatch, DRAFT, "Marlshire [1].")
    tokens = []

    async def stream(messages, **kwargs):
        reply = await model.chat(messages, **kwargs)
        if len(model.prompts) == 1:
            yield reply[:-4]
            assert tokens and DRAFT.startswith("".join(tokens))
            yield reply[-4:]
        else:
            assert "".join(tokens) == DRAFT
            yield reply

    monkeypatch.setattr(model, "chat_stream", stream)
    result = await app.answer(QUESTION, on_token=tokens.append)
    assert "".join(tokens) == DRAFT
    assert len(model.prompts) == 2
    assert result["answer"] == DRAFT
    assert [source["citation_number"] for source in result["sources"]] == [1]
    assert result["sources"][0]["snippet_preview"] == SAILOR


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_marked_refusal_retains_the_first_draft(tmp_path, monkeypatch, stream):
    first = "Quarrowby [1]."
    app, model, _ = scripted(tmp_path, monkeypatch, first, "NO_ANSWER Quarrowby is a village [2].", second=True)
    tokens = []
    result = await app.answer(QUESTION, on_token=tokens.append if stream else None)
    assert result["answer"] == first
    assert "".join(tokens) == (first if stream else "")
    assert len(model.prompts) == 2
    assert "NO_ANSWER" not in model.systems[0] and "NO_ANSWER" in model.systems[1]
    assert "NO_ANSWER" not in str(result)
    assert (await app.answer(QUESTION))["answer"] == first
    assert len(model.prompts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_cited_quote_is_not_a_refusal_marker(tmp_path, monkeypatch, stream):
    passage = 'The final entry in Quarrowby reads "I cannot answer."'
    reply = 'The final entry in Quarrowby reads "I cannot answer" [2].'
    app, _, _ = scripted(tmp_path, monkeypatch, DRAFT, reply, additions=[passage])
    tokens = []
    question = "What did the final entry say in the town where Orla Vint died?"
    result = await app.answer(question, on_token=tokens.append if stream else None)
    assert result["answer"] == reply
    assert result["sources"][1]["snippet_preview"] == passage
    assert "".join(tokens) == (DRAFT if stream else "")


@pytest.mark.asyncio
async def test_marker_in_the_middle_is_private(tmp_path, monkeypatch):
    app, _, _ = scripted(tmp_path, monkeypatch, DRAFT, "The reply is NO_ANSWER here [2].")
    tokens = []
    app._memory = ConversationMemory()
    result = await app.answer(QUESTION, on_token=tokens.append, conversation_id="sailor")
    assert "".join(tokens) == result["answer"] == DRAFT
    assert "NO_ANSWER" not in str(result)
    assert app._memory.get_turns("sailor")[-1].content == DRAFT
    assert "NO_ANSWER" not in str(app._telemetry.list())


@pytest.mark.asyncio
async def test_follow_up_timeout_leaves_only_the_first_stream(tmp_path, monkeypatch):
    app, model, _ = scripted(tmp_path, monkeypatch, DRAFT, TimeoutError())

    async def stream(messages, **kwargs):
        if model.prompts:
            yield "Mariner@exam"
            raise TimeoutError
        yield await model.chat(messages, **kwargs)

    monkeypatch.setattr(model, "chat_stream", stream)
    tokens = []
    result = await app.answer(QUESTION, on_token=tokens.append)
    assert result["answer"] == "".join(tokens) == DRAFT
    assert len(model.prompts) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_flare_searches_only_the_first_draft_and_uses_redacted_words(tmp_path, monkeypatch, stream):
    address = "Mariner@example.org"
    first = f"I cannot answer. {address} reported that Orla Vint died in Quarrowby [1]."
    app, model, searches = scripted(tmp_path, monkeypatch, first, FINAL)
    app._config.retrieval.flare_generation = True
    monkeypatch.setattr(app._flare_generator._monitor, "should_trigger", lambda _: True)
    monkeypatch.setattr(app._uncertainty_monitor, "threshold", 1.1)
    engine_query = app._retrieval.query
    active = []

    async def observe(text, *args, **kwargs):
        if model.prompts:
            active.append(text)
            return []
        return await engine_query(text, *args, **kwargs)

    monkeypatch.setattr(app._retrieval, "query", observe)
    tokens = []
    result = await app.answer(QUESTION, on_token=tokens.append if stream else None)
    assert len(active) == 1 and "reported" in active[0]
    assert all(term not in str(active + searches) for term in ("Mariner", "example", "org"))
    assert searches == [QUESTION + " Quarrowby"]
    assert len(model.prompts) == 2 and result["answer"] == FINAL
    assert "".join(tokens) == (first.replace(address, "[EMAIL_REDACTED]") if stream else "")


@pytest.mark.asyncio
async def test_search_terms_from_an_unsupported_claim_respect_redaction(tmp_path, monkeypatch):
    draft = "Mariner@example.org was the owner of the unidentified vessel [1]."
    app, _, searches = scripted(tmp_path, monkeypatch, draft, additions=())
    await app.answer(QUESTION)
    assert searches and all(term not in str(searches) for term in ("Mariner", "example", "org"))
