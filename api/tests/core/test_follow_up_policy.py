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

    async def chat(self, messages, **kwargs):
        if "### KNOWLEDGE BASE" not in messages[-1]["content"]:
            return await super().chat(messages, **kwargs)
        self.prompts.append(messages[-1]["content"])
        reply = self.answers[min(len(self.prompts), len(self.answers)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def chat_stream(self, messages, **kwargs):
        yield await self.chat(messages, **kwargs)


def scripted(tmp_path, monkeypatch, *answers, additions=(COUNTY,), passage=SAILOR, offset=None):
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
            initial[:] = bundle.chunks
            return bundle
        searches.append(query)
        hits = list(initial)
        if len(searches) <= len(additions):
            hits.append(EvidenceChunk(f"part-{len(searches)}", "Orla Vint", additions[len(searches) - 1],
                                      1, doc_id="sailor", start_char=offset, end_char=offset))
        return SimpleNamespace(chunks=hits)

    monkeypatch.setattr(app._gatherer, "gather", search)
    # The existing reflection retry has its own tests and may regenerate even on unchanged sources.
    app._reflector.min_confidence_threshold = 0
    return app, model, searches


@pytest.mark.asyncio
async def test_names_outside_the_rendered_evidence_stay_out_of_follow_ups(tmp_path, monkeypatch):
    passage = "The sailor Orla Vint died in a coastal town. Orla died in Quarrowby."
    app, model, searches = scripted(tmp_path, monkeypatch, "Quarrowby [1].", passage=passage)
    app._config.retrieval.compression = True
    app._compressor.max_tokens = 14
    await app.answer(QUESTION)
    assert "Quarrowby" not in model.prompts[0]
    assert not searches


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
