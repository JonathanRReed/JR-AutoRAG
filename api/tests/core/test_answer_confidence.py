"""What a response says about its own answer: four words, never a score made up for it."""

import pytest

from app.core.answer_confidence import OVERALL, build_confidence_block
from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.planner import Planner
from app.core.providers import ProviderError, ProviderFactory
from app.core.telemetry import TelemetryStore
from app.schemas.config import AppConfig, RetrievalDefaults

QUESTION = "Who approves refunds?"


def claim(status="supported", **facts):
    return {"status": status, "term_overlap": 0.8, "numeric_consistent": True, "polarity_consistent": True, **facts}


@pytest.mark.parametrize(("claims", "support"), [
    ([claim()], "supported"),
    ([claim(), claim("unsupported")], "partly_supported"),
    ([claim("unsupported", numeric_consistent=False)], "not_supported"),
    ([claim("unsupported", polarity_consistent=False)], "not_supported"),
    ([claim("invalid_citation")], "not_supported"),
    ([claim("unsupported", term_overlap=0.0)], "not_supported"),
    # Other words than the source: this check cannot tell, and says so.
    ([claim("unsupported", term_overlap=0.18)], "not_checked"),
    ([], "not_checked"),
])
def test_the_word_follows_from_the_checked_statements(claims, support):
    block = build_confidence_block(claims)
    assert block["support"] == support
    assert block["reason"]
    assert block["statements_checked"] == len(claims)
    assert block["overall"] == OVERALL[support]


def test_nothing_ever_reads_as_certain():
    assert max(OVERALL.values()) < 0.8


@pytest.mark.parametrize(("why", "overall"), [
    ({"check_failed": True}, 0.4), ({"no_generator_reason": "No provider configured."}, 0.0),
])
def test_without_a_check_there_is_no_support(why, overall):
    block = build_confidence_block([claim()], **why)
    assert block["support"] == "not_checked"
    assert block["overall"] == overall


class FakeProvider:
    def __init__(self, answer):
        self.answer = answer

    async def chat(self, messages, **kwargs):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)
    store = DocumentStore(tmp_path / "documents.db")
    store.add(title="Refund policy", text="Refunds are approved by the finance team after a signed request.")
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0, chunking_strategy=ChunkingStrategy.FIXED,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    config = AppConfig(retrieval=RetrievalDefaults(embedding_model="", use_reranking=False, planner_mode="simple"))
    orchestrator = Orchestrator(Planner(config), engine, Gatherer(engine),
                                ProviderFactory(), TelemetryStore(tmp_path / "traces.json"))
    orchestrator.rebuild(config)
    return orchestrator


@pytest.mark.parametrize(("answer", "support"), [
    ("Refunds are approved by the finance team [1].", "supported"),
    ("Refunds are approved by the finance team [1]. The office opens at 9 in Oslo [1].", "partly_supported"),
    ("Refunds are approved by the finance team within 14 days [1].", "not_supported"),
    ("Refunds are approved by the finance team [7].", "not_supported"),
    ("I cannot answer this question because the information is not available in the current knowledge base.",
     "not_checked"),
    (ProviderError("down"), "not_checked"),
    (None, "not_checked"),
])
@pytest.mark.asyncio
async def test_the_response_says_what_was_checked(pipeline, answer, support):
    pipeline._provider = None if answer is None else FakeProvider(answer)
    result = await pipeline.answer(QUESTION)
    assert result["confidence"]["support"] == support
    assert result["confidence"]["reason"]
    assert result["metrics"]["support"] == support
    expected = OVERALL[support] if isinstance(answer, str) else 0.0  # 0 is kept for "no model wrote this".
    assert result["metrics"]["answer_confidence"] == result["confidence"]["overall"] == expected


@pytest.mark.asyncio
async def test_a_right_refusal_is_not_a_failed_check(pipeline):
    pipeline._provider = FakeProvider(
        "I cannot answer this question because the information is not available in the current knowledge base."
    )
    result = await pipeline.answer(QUESTION)
    assert result["confidence"]["hallucination_pass"] is not False
    assert result["claim_verifications"] == []
    # This index has no embeddings, so the refusal can only be about the words of the question.
    assert "found no answer, so there was nothing to check" in result["confidence"]["reason"]


@pytest.mark.asyncio
async def test_a_crashed_check_is_no_result_not_a_pass(pipeline, monkeypatch):
    pipeline._provider = FakeProvider("Refunds are approved by the finance team [1].")

    def crash(answer, chunks, query):
        raise RuntimeError("the check is broken")

    monkeypatch.setattr(pipeline._hallucination_firewall, "verify", crash)
    result = await pipeline.answer(QUESTION)

    assert result["metrics"]["firewall_pass_rate"] is None
    verification = [step for step in result["steps"] if step["name"] == "verification"]
    assert verification and verification[0]["status"] == "failed"
    assert verification[0]["details"]["pass_rate"] is None
    assert result["confidence"]["hallucination_pass"] is None
    assert result["confidence"]["support"] == "not_checked"


def test_supported_reason_is_exact_and_reports_skipped_lines():
    exact = (
        "Every statement that was checked shares at least half of its words, "
        "and all of its numbers and names, with its source. "
        "That is not proof that it says the same."
    )
    clean = build_confidence_block([claim()])
    assert clean["reason"] == exact
    assert clean["statements_skipped"] == 0

    one_skipped = build_confidence_block([claim()], statements_skipped=1)
    assert one_skipped["statements_skipped"] == 1
    assert one_skipped["reason"].startswith(exact)
    assert "1 short line or heading was not checked." in one_skipped["reason"]

    two_skipped = build_confidence_block([claim()], statements_skipped=2)
    assert two_skipped["statements_skipped"] == 2
    assert "2 short lines or headings were not checked." in two_skipped["reason"]


@pytest.mark.asyncio
async def test_orchestrator_reports_skipped_headings_in_confidence(pipeline):
    pipeline._provider = FakeProvider("## Refund policy\n\nRefunds are approved by the finance team [1].")
    result = await pipeline.answer(QUESTION)
    assert result["confidence"]["support"] == "supported"
    assert result["confidence"]["statements_skipped"] == 1
    assert "1 short line or heading was not checked." in result["confidence"]["reason"]


@pytest.mark.asyncio
async def test_truncated_reply_keeps_text_marks_not_checked_and_skips_cache(pipeline):
    class TruncatedProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.last_finish_reason = "length"

        async def chat(self, messages, **kwargs):
            self.calls += 1
            return "Refunds are approved by the finance"

    provider = TruncatedProvider()
    pipeline._provider = provider
    first = await pipeline.answer(QUESTION)

    assert "Refunds are approved by the finance" in first["answer"]
    assert "cut off at the length limit" in first["answer"].lower()
    assert first["metrics"]["truncated"] is True
    assert first["confidence"]["support"] == "not_checked"
    assert first["metrics"]["cache_write_skipped"] == "truncated"

    # Must not be served from cache on a repeat call.
    second = await pipeline.answer(QUESTION)
    assert not second.get("from_cache")
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_open_mode_with_empty_library_uses_open_prompt_and_not_checked(tmp_path, monkeypatch):
    from app.core.query_mode import QueryMode

    cache = CacheManager()
    disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
    monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
    monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: disk_cache)
    store = DocumentStore(tmp_path / "documents.db")  # Empty library
    engine = HybridRetrievalEngine(store, HybridConfig(
        embedding_model="", use_reranking=False, recency_weight=0.0, chunking_strategy=ChunkingStrategy.FIXED,
    ), persist_path=None)
    engine._cache_manager = CacheManager()
    engine.build()
    config = AppConfig(retrieval=RetrievalDefaults(embedding_model="", use_reranking=False, planner_mode="simple"))
    orchestrator = Orchestrator(
        Planner(config), engine, Gatherer(engine), ProviderFactory(), TelemetryStore(tmp_path / "traces.json"),
    )
    orchestrator.rebuild(config)

    seen_messages: list[list[dict]] = []

    class RecordingProvider:
        async def chat(self, messages, **kwargs):
            seen_messages.append([dict(m) for m in messages])
            return "Water boils at 100 degrees Celsius at sea level."

    orchestrator._provider = RecordingProvider()
    result = await orchestrator.answer("At what temperature does water boil?", query_mode=QueryMode.OPEN_DOMAIN)

    assert seen_messages
    sent = "\n".join(m["content"] for m in seen_messages[0])
    assert "Use only the passages" not in sent
    assert "### Knowledge base" not in sent
    assert result["confidence"]["support"] == "not_checked"
    assert "no document" in result["confidence"]["reason"].lower()
