"""Without the embedding model the app cannot know that an answer is not in the documents, and says so."""

import numpy as np
import pytest

from app.core.abstention import AbstentionReason, AbstentionResult
from app.core.providers import ProviderError
from app.core.query_mode import KEYWORDS_ONLY_MESSAGE
from app.schemas.query import QueryResponse
from tests.core.test_recorded_prompts import GOOD, LEAVE, REFUSAL, App

OTHER_WORDS = "How long can new parents stay home?"
DOG = "What is the name of the chief executive's dog?"
FOUND = {"grounded": True, "search_mode": "keywords_only"}


class Embedder:
    """Every text gets the same vector, so a search by meaning finds each passage equally near."""

    def __init__(self, size: int = 8) -> None:
        self.size = size

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), self.size), dtype=np.float32)


@pytest.fixture
def app(tmp_path, monkeypatch):
    return App(tmp_path, monkeypatch, {
        "Leave Policy": "# Leave\n\nPermanent employees receive 25 days of annual leave each year. The chief executive signs it.",
        "Expenses": "# Expenses\n\nHotel costs are capped at 140 pounds per night. Receipts go to the finance team.",
    })


def add_embedder(app: App) -> None:
    engine = app.container.retrieval_engine
    engine._embedder = Embedder()
    engine._embeddings = np.ones((len(engine._chunks), 8), dtype=np.float32)


def test_nothing_found_by_keywords_is_not_called_missing(app):
    result = app.ask(OTHER_WORDS)
    assert app.model.calls == []
    assert result["answer"] == KEYWORDS_ONLY_MESSAGE
    assert result["grounding"]["search_mode"] == "keywords_only"
    assert result["grounding"]["no_evidence_response"]["message"] == KEYWORDS_ONLY_MESSAGE
    assert QueryResponse(**result).grounding["search_mode"] == "keywords_only", "the API must pass it on"


def test_a_model_that_finds_no_answer_does_not_get_the_last_word(app):
    app.model.answer = REFUSAL
    result = app.ask(DOG)
    assert result["chunks"], "passages were found, by shared words"
    assert result["answer"] == KEYWORDS_ONLY_MESSAGE
    assert result["grounding"] == {"grounded": False, "search_mode": "keywords_only"}
    assert "documents do not cover" not in result["confidence"]["reason"]


def test_an_answer_found_by_keywords_stays_and_says_how_it_was_found(app):
    result = app.ask(LEAVE)
    assert (result["answer"], result["grounding"]) == (GOOD, FOUND)


def test_a_failed_model_call_is_only_that(app):
    app.model.answer = ProviderError("down")
    assert "grounding" not in app.ask(LEAVE)


def test_too_weak_passages_say_it_too(app, monkeypatch):
    orchestrator = app.container.orchestrator
    orchestrator._config.retrieval.abstain_when_unverified = True
    weak = AbstentionResult(should_abstain=True, reason=AbstentionReason.LOW_COVERAGE)
    monkeypatch.setattr(orchestrator._abstention_rules, "check", lambda **evidence: weak)
    result = app.ask(DOG)
    assert result["metrics"]["mode"] == "abstained"
    assert result["answer"] == KEYWORDS_ONLY_MESSAGE
    assert result["grounding"]["grounded"] is False


def test_the_reply_does_not_come_back_once_the_model_is_there(app):
    app.model.answer = REFUSAL
    first = app.ask(DOG)
    assert first["metrics"]["cache_write_skipped"] == "keywords_only"
    add_embedder(app)
    second = app.ask(DOG)
    assert second["answer"] == REFUSAL
    assert "grounding" not in second


def test_with_embeddings_nothing_changes(app):
    add_embedder(app)
    app.model.answer = REFUSAL
    result = app.ask(DOG)
    assert result["answer"] == REFUSAL
    assert "grounding" not in result
    assert result["confidence"]["reason"].startswith("The answer says the documents do not cover this")


def test_vectors_of_another_model_count_as_none(app):
    add_embedder(app)
    app.container.retrieval_engine._embedder = Embedder(size=4)
    assert app.ask(OTHER_WORDS)["answer"] == KEYWORDS_ONLY_MESSAGE


def test_an_empty_library_keeps_its_own_message(tmp_path, monkeypatch):
    result = App(tmp_path, monkeypatch, {}).ask(OTHER_WORDS)
    assert "corpus is empty" in result["answer"]
    assert "search_mode" not in result["grounding"]


@pytest.mark.parametrize("answer", [
    "Employees must not include personal information in documents sent to customers [1].",
    "Employees must not include personal information in documents sent to customers.",
])
def test_a_negated_answer_about_documents_is_not_replaced_as_a_refusal(tmp_path, monkeypatch, answer):
    app = App(tmp_path, monkeypatch, {
        "Privacy Policy": "Employees must not include personal information in documents sent to customers.",
    })
    app.model.answer = answer
    result = app.ask("What must employees not include in documents sent to customers?")
    assert result["answer"] == answer
    assert result["grounding"] == FOUND
    assert result["confidence"]["support"] == "supported"


def test_rebuilding_index_reports_updating_instead_of_not_found(app):
    add_embedder(app)
    engine = app.container.retrieval_engine
    engine._index_building = True
    question = "How much paid time off do staff get?"

    during = app.ask(question, conversation_id="conv-rebuild")

    assert app.model.calls == []
    assert "limited corpus" not in during["answer"].lower()
    assert "index" in during["answer"].lower() and "updated" in during["answer"].lower()
    assert "again in a moment" in during["answer"].lower()
    assert during["confidence"]["support"] == "not_checked"
    assert during["answered"] is False
    assert "grounding" not in during
    assert during["metrics"]["memory_written"] is False
    assert app.container.orchestrator._memory.get_turns("conv-rebuild") == []
    assert QueryResponse(**during).grounding is None

    engine._index_building = False
    app.model.answer = "Permanent employees receive 25 days of annual leave each year."
    after = app.ask(question, conversation_id="conv-rebuild")

    assert not after.get("from_cache")
    assert after["answer"] == "Permanent employees receive 25 days of annual leave each year."
    assert after["confidence"]["support"] == "supported"


def test_source_changed_abort_reports_updating_instead_of_not_found(app):
    from app.core.documents import Document

    add_embedder(app)
    store = app.container.document_store
    doc = store.list()[0]
    store.upsert(Document(doc.id, doc.title, doc.text + "\nUpdated.", dict(doc.metadata)))

    result = app.ask(LEAVE)

    assert app.model.calls == []
    assert "limited corpus" not in result["answer"].lower()
    assert "updated" in result["answer"].lower()
    assert result["confidence"]["support"] == "not_checked"
    assert "grounding" not in result


def test_keyword_only_cached_answer_is_not_reused_after_embedder_returns(app):
    first = app.ask(LEAVE)
    assert first["answer"] == GOOD
    assert first["grounding"] == FOUND
    assert not first.get("from_cache")

    # Still keyword-only: cache is kept for people without an embedding model.
    cached = app.ask(LEAVE)
    assert cached.get("from_cache") is True
    assert cached["grounding"] == FOUND

    # Embedding model arrives: old keyword-only cached answer must not be served.
    add_embedder(app)
    after = app.ask(LEAVE)
    assert not after.get("from_cache")
    assert after["answer"] == GOOD
    assert "grounding" not in after


def test_a_comparison_with_one_stopped_search_is_not_answered_from_the_other_half(app, monkeypatch):
    add_embedder(app)
    gatherer = app.container.orchestrator._gatherer
    gather, stopped = gatherer.gather, []

    async def second_is_stopped(*args, **kwargs):
        evidence = await gather(*args, **kwargs)
        if kwargs.get("document_ids") and evidence.chunks and not stopped:
            stopped.append(True)
            evidence.chunks = []
            evidence.cache_info["index_changed"] = "retrieval_aborted"
        return evidence

    monkeypatch.setattr(gatherer, "gather", second_is_stopped)
    ids = [doc.id for doc in app.container.document_store.list()][:2]
    result = app.ask("Compare the rules on days in both documents.", document_ids=ids)
    assert stopped
    assert [role for role, _ in app.model.calls if role == "answer"] == []
    assert result["answered"] is False and "updated" in result["answer"]
