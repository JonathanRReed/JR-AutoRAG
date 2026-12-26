"""A part of a table can be twice as long as a passage. The model has to see all of it, also when the app searches again."""

import re

import pytest

from app.core.chunking import get_chunker
from app.core.citation_verifier import CitationVerifier
from app.core.documents import Document
from app.core.gatherer import EvidenceChunk
from app.core.hybrid_retrieval import RetrievalResult
from app.core.passages import cut_passages, repeat_table_heads, table_length
from app.core.retrieval_evaluator import RetrievalEvaluator
from app.core.self_rag import SelfRAGConfig, SelfRAGCritic

from test_screening_enforcement import ORDINARY_TEXT, RecordingProvider, ask, build_pipeline

FEES = "| Berth | Fee | Renewal |\n|---|---|---|\n" + "\n".join(f"| Berth number {i} | {i}0 euros | {i} weeks |" for i in range(10, 50))


def a_table_part(target):
    text = repeat_table_heads(FEES, table_length(target))
    chunker = get_chunker(strategy="fixed", target_size=target, overlap=0)
    part = cut_passages(Document("d", "Fees", text, {"filename": "fees.md", "stored_as_read": "true"}), chunker, target)[0].text
    assert table_length(target) - 60 < len(part) <= table_length(target)
    return part, re.findall(r"Berth number \d+", part)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [400, 600])
async def test_the_second_search_shows_every_row(tmp_path, monkeypatch, target):
    part, rows = a_table_part(target)
    pipeline, *_ = build_pipeline(
        tmp_path, monkeypatch, [("desk", "Service desk guide", ORDINARY_TEXT), ("fees", "Fees", FEES)], flare_generation=True, chunk_size=target)
    pipeline._config.retrieval.chunk_size = target
    pipeline._provider = provider = RecordingProvider()
    monkeypatch.setattr(pipeline._flare_generator._monitor, "should_trigger", lambda sentence: True)
    first_search = pipeline._retrieval.query

    async def query(text, *args, **kwargs):
        if "routing_params" in kwargs:
            return [found for found in await first_search(text, *args, **kwargs) if found.source_document_id != "fees"]
        return [RetrievalResult(document=Document("fees-0", "Fees", part, {}), score=1.0, chunk_text=part, chunk_id="fees-0", source_document_id="fees")]

    monkeypatch.setattr(pipeline._retrieval, "query", query)
    await ask(pipeline)
    shown = [str(call[-1]["content"]) for call in provider.calls if "Continue the answer after" in str(call[-1]["content"])]
    assert shown and all(row in shown[0] for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [400, 600])
async def test_the_checks_after_an_answer_show_every_row(tmp_path, monkeypatch, target):
    part, rows = a_table_part(target)
    pipeline, *_ = build_pipeline(tmp_path, monkeypatch, [("fees", "Fees", FEES)], chunk_size=target)
    pipeline._config.retrieval.chunk_size = target
    shown = pipeline._shown_letters()
    chunk = EvidenceChunk(id="c1", title="Fees", snippet=part, score=1.0)
    for step in (
        lambda p: CitationVerifier().verify_and_repair("The fee is 100 euros [7].", [chunk], p, shown_letters=shown),
        lambda p: RetrievalEvaluator().evaluate("What is the fee?", [chunk], p, shown_letters=shown),
        lambda p: SelfRAGCritic(SelfRAGConfig(use_llm_critic=True)).critique("What is the fee?", "100 euros", [chunk], p, shown_letters=shown),
    ):
        provider = RecordingProvider()
        await step(provider)
        assert provider.calls and all(row in str(provider.calls[0][-1]["content"]) for row in rows)
