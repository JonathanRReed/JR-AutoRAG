"""A follow-up answer needs a citation to something new in its prompt."""


import pytest
from test_answer_confidence import answer_pipeline
from test_follow_up_search import QUESTION, chunk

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


@pytest.mark.parametrize("offset", [None, 0, -1])
def test_compare_id_and_text_when_positions_are_missing(offset):
    old = EvidenceChunk("a", "sailor", SAILOR, 1, doc_id="d", start_char=offset, end_char=offset)
    fresh = EvidenceChunk("b", "county", COUNTY, 1, doc_id="d", start_char=offset, end_char=offset)
    assert not orchestrator._already_shown(fresh, [old])
    fresh.snippet = SAILOR
    assert orchestrator._already_shown(fresh, [old])
    fresh.id, fresh.snippet = "a", COUNTY
    assert orchestrator._already_shown(fresh, [old])
