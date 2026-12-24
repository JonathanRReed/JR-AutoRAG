"""When the model cannot answer, the error text is shown once and kept nowhere."""

from __future__ import annotations

import pytest

from app.core.cache import CacheManager
from app.core.chunking import ChunkingStrategy
from app.core.documents import DocumentStore
from app.core.flare import FLAREGenerator
from app.core.gatherer import Gatherer
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.memory import ConversationMemory
from app.core.orchestrator import Orchestrator
from app.core.persistence import DiskQueryCache, QueryCacheConfig
from app.core.planner import Planner
from app.core.providers import ProviderError, ProviderFactory
from app.core.telemetry import PUBLIC_PROVIDER_ERROR_MESSAGE, TelemetryStore, is_provider_error_answer
from app.schemas.config import AppConfig, RetrievalDefaults

pytestmark = pytest.mark.asyncio

QUESTION = "Where do payroll questions go?"
ANSWER = "Payroll questions go to the service desk in building two [1]."
UNSUPPORTED = "Payroll questions go to the harbour office in Lisbon every winter [1]."


class Provider:
    """Answers in order. An exception is raised; the last item repeats."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.generations: list[list[dict]] = []

    async def chat(self, messages, **kwargs):
        system = str(messages[0].get("content", ""))
        if "query analyzer" in system:
            return "DECISION: SINGLE\nCONFIDENCE: 0.9\nREASONING: needs documents"
        if "retrieval quality evaluator" in system:
            return "VERDICT: CORRECT\nCONFIDENCE: 0.9\nREASONING: ok\nRELEVANT_PARTS: none\nSUGGESTED_QUERY: none"
        self.generations.append([dict(message) for message in messages])
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def complete(self, prompt, **kwargs):
        return await self.chat([{"role": "user", "content": prompt}])

    async def chat_stream(self, messages, **kwargs):
        for word in (await self.chat(messages)).split(" "):
            yield word + " "


class Pipeline:
    def __init__(self, tmp_path, monkeypatch, **retrieval) -> None:
        cache = CacheManager()
        self.disk_cache = DiskQueryCache(QueryCacheConfig(db_path=tmp_path / "query-cache.db"))
        monkeypatch.setattr("app.core.orchestrator.get_cache_manager", lambda: cache)
        monkeypatch.setattr("app.core.orchestrator.get_disk_query_cache", lambda: self.disk_cache)
        store = DocumentStore(tmp_path / "documents.db")
        store.add(title="Payroll handbook", text="Payroll questions go to the service desk in building two.")
        store.add(title="Travel rules", text="Trains are booked through the travel desk. Payroll questions are not.")
        engine = HybridRetrievalEngine(store, HybridConfig(
            embedding_model="", use_reranking=False, recency_weight=0.0,
            chunking_strategy=ChunkingStrategy.FIXED, chunk_size=60, chunk_overlap=0,
        ), persist_path=None)
        engine._cache_manager = CacheManager()
        engine.build()
        config = AppConfig(retrieval=RetrievalDefaults(**{
            "embedding_model": "", "use_reranking": False, "planner_mode": "simple", "multi_resolution": False,
            "enforce_evidence_contract": False, "flare_generation": False, **retrieval,
        }))
        self.memory = ConversationMemory()
        self.orchestrator = Orchestrator(
            Planner(config), engine, Gatherer(engine), ProviderFactory(),
            TelemetryStore(tmp_path / "traces.json"), memory_store=self.memory, document_store=store,
        )
        self.orchestrator.rebuild(config)

    async def ask(self, provider: Provider, **kwargs) -> dict:
        self.orchestrator._provider = provider
        return await self.orchestrator.answer(QUESTION, **kwargs)

    def cached(self) -> list[str]:
        rows = self.disk_cache._get_conn().execute("SELECT result FROM query_cache").fetchall()
        return [row[0] if isinstance(row[0], str) else row[0].decode() for row in rows]


@pytest.mark.parametrize("flare", [True, False])
@pytest.mark.parametrize("contract", [True, False])
@pytest.mark.parametrize("stream", [True, False])
async def test_a_failure_is_shown_once_and_saved_nowhere(tmp_path, monkeypatch, flare, contract, stream):
    pipeline = Pipeline(tmp_path, monkeypatch, flare_generation=flare, enforce_evidence_contract=contract)
    tokens = (lambda token: None) if stream else None
    down = Provider(ProviderError("connection refused by 10.1.2.3"))
    failed = await pipeline.ask(down, conversation_id="c", on_token=tokens)

    assert failed["answer"] == PUBLIC_PROVIDER_ERROR_MESSAGE
    assert failed["confidence"]["overall"] == 0.0
    assert failed["metrics"]["cache_write_skipped"] == "generation_failed"
    assert failed["metrics"]["firewall_pass_rate"] is None
    assert len(down.generations) == 1, "a model that is down is not asked again"
    assert pipeline.cached() == []
    assert pipeline.memory.get_turns("c") == []

    back = await pipeline.ask(Provider(ANSWER), conversation_id="c", on_token=tokens)
    assert back["answer"].strip().startswith(ANSWER)
    assert not back.get("from_cache")


async def test_an_error_saved_by_an_older_version_is_dropped(tmp_path, monkeypatch):
    pipeline = Pipeline(tmp_path, monkeypatch)
    await pipeline.ask(Provider(ANSWER))
    conn = pipeline.disk_cache._get_conn()
    old = pipeline.cached()[0].replace(ANSWER, f"{PUBLIC_PROVIDER_ERROR_MESSAGE}\\n\\nSome text was withheld.")
    assert PUBLIC_PROVIDER_ERROR_MESSAGE in old
    conn.execute("UPDATE query_cache SET result = ?", (old.encode(),))
    conn.commit()

    result = await pipeline.ask(Provider(ProviderError("still down")))
    assert not result.get("from_cache")
    assert pipeline.cached() == [], "the old entry is gone even when the model is still down"

    result = await pipeline.ask(Provider(ANSWER))
    assert result["answer"].strip().startswith(ANSWER)
    assert (await pipeline.ask(Provider(ProviderError("not needed"))))["from_cache"] is True


async def test_an_error_in_a_saved_chat_is_not_sent_to_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr("app.core.orchestrator.screen_history", lambda history, *args: (history, []))
    pipeline = Pipeline(tmp_path, monkeypatch)
    provider = Provider(ANSWER)
    await pipeline.ask(provider, history=[
        {"role": "user", "content": "Who runs the service desk?"},
        {"role": "assistant", "content": PUBLIC_PROVIDER_ERROR_MESSAGE},
    ])
    sent = [message["content"] for message in provider.generations[0]]
    assert "Who runs the service desk?" in sent
    assert not any(is_provider_error_answer(content) for content in sent)


async def test_a_retry_that_fails_keeps_the_first_draft(tmp_path, monkeypatch):
    pipeline = Pipeline(tmp_path, monkeypatch, enforce_evidence_contract=True)
    provider = Provider(UNSUPPORTED, ProviderError("went down in between"))
    result = await pipeline.ask(provider)
    assert len(provider.generations) > 1, "the retry must have run for this test to mean anything"
    assert result["answer"].startswith(UNSUPPORTED)
    assert result["confidence"]["overall"] > 0.0, "a model wrote this answer"
    assert result["sources"]


async def test_flare_raises_without_the_cause(tmp_path):
    with pytest.raises(ProviderError) as caught:
        await FLAREGenerator().generate_with_flare(
            query="q", initial_context="c", provider=Provider(RuntimeError("SECRET_DETAIL")), retriever=None,
        )
    assert "SECRET_DETAIL" not in str(caught.value)


async def test_empty_model_answer_stays_empty_and_is_not_cached(tmp_path, monkeypatch):
    pipeline = Pipeline(tmp_path, monkeypatch)
    empty = await pipeline.ask(Provider(""))

    assert empty["answer"] == ""
    assert empty["metrics"]["cache_write_skipped"] == "empty_answer"
    assert pipeline.cached() == []

    # Asking again when the model answers returns the real answer, not a cached "".
    answered = await pipeline.ask(Provider(ANSWER))
    assert answered["answer"].strip().startswith(ANSWER)
    assert not answered.get("from_cache")
