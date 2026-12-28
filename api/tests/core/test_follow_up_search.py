"""A question in two steps: the name found in the first step is searched for in the second."""

import pytest
from test_answer_confidence import answer_pipeline

from app.core.evidence_contract import EvidenceContract
from app.core.gatherer import EvidenceChunk

QUESTION = "Which county is the town where the sailor Orla Vint died in?"
DRAFT = "I cannot answer. The passages only describe sailors whose county remains unnamed, and state that Orla Vint died in Quarrowby [1]."


def chunk(text):
    return EvidenceChunk("a", "Orla Vint", text, 1, doc_id="d", start_char=0, end_char=len(text))


def test_the_search_uses_the_question_and_only_new_names_from_the_passages():
    contract = EvidenceContract()
    shown = [chunk("The sailor Orla Vint died in Quarrowby in 1902.")]
    assert contract.follow_up_query(QUESTION, DRAFT, shown) == QUESTION + " Quarrowby"
    assert contract.follow_up_query(QUESTION, "I cannot answer. Orla Vint may have died in Paris.", shown) == ""
    assert contract.follow_up_query(QUESTION, "I cannot answer.", shown) == ""


class TwoSteps:
    def __init__(self):
        self.prompts = []

    async def chat(self, messages, **_):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "optimal retrieval strategy" in system:
            return "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: single\nCLARIFICATION: none"
        if "verdict" in user.lower() and "evaluate" in system.lower():
            return "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: ok\nSUGGESTED_QUERY: none"
        if "### KNOWLEDGE BASE" not in user:
            return "OK"
        self.prompts.append(user)
        return "Quarrowby is in Marlshire [2]." if "Marlshire" in user else DRAFT


@pytest.mark.asyncio
async def test_the_second_step_finds_the_passage_that_lacks_every_word_of_the_question(tmp_path, monkeypatch):
    app = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=True)
    app._retrieval._docs.add("Orla Vint", "The sailor Orla Vint died in Quarrowby in 1902.", on_duplicate="replace")
    app._retrieval._docs.add("Gazetteer", "Quarrowby is in Marlshire.", on_duplicate="replace")
    for i in range(60):
        app._retrieval._docs.add(f"Sailor {i}", f"The sailor number {i} came home in spring.", on_duplicate="replace")
    app._retrieval.build()
    app._provider = model = TwoSteps()
    result = await app.answer(QUESTION)
    assert "died in Quarrowby" in model.prompts[0] and "Marlshire" not in model.prompts[0]
    assert "Marlshire" in model.prompts[1]
    assert result["answer"] == "Quarrowby is in Marlshire [2]."
    assert "Quarrowby is in Marlshire." in result["sources"][1]["snippet_preview"]
