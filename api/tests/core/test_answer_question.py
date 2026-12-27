"""Check what the generator receives. A recorded reply cannot measure model accuracy."""

import pytest

from app.core import orchestrator

from test_screening_enforcement import ask, build_pipeline


@pytest.mark.asyncio
@pytest.mark.parametrize("completed_claim", [True, False])
async def test_check_the_question_on_every_generation(tmp_path, monkeypatch, completed_claim):
    monkeypatch.setattr(orchestrator, "_CHECK_COMPLETED_CLAIM", completed_claim, raising=False)
    passage = "In 2023, the port paid the city a fee of 90 euros."
    question = "How much did the city pay the port in 2023?"
    pipeline, provider, _ = build_pipeline(
        tmp_path, monkeypatch, [("fees", "Port fees", passage)], enforce_evidence_contract=True,
    )
    provider.answer = "I cannot answer how much the city paid the port in 2023. The port paid the city 90 euros [1]."

    result = await ask(pipeline, question)

    assert result["answer"] == provider.answer
    calls = provider.generator_calls()
    assert any(step["name"] == "generation_contract_retry_1" for step in result["steps"])
    assert len(calls) > 1
    for call in calls:
        system, user = call[0]["content"], call[-1]["content"]
        assert question in user and passage in user
        assert "who did what to whom" in system
        assert "place, time and quantity" in system
        assert "name the missing detail" in system
        assert "cite what the passages do say" in system
        assert "Metadata not found" not in system
        assert ("complete statement" if completed_claim else "support what it assumes") in system


@pytest.mark.asyncio
async def test_unreadable_evaluation_does_not_block_a_plain_answer(tmp_path, monkeypatch):
    passage = "En 2024, el puerto recibió 999 barcos."
    pipeline, provider, _ = build_pipeline(
        tmp_path, monkeypatch, [("port", "Puerto", passage)], abstain_when_unverified=True,
    )
    reply = provider._reply

    def unreadable_verdict(messages):
        if "retrieval quality evaluator" in messages[0]["content"]:
            return "???"
        return reply(messages)

    monkeypatch.setattr(provider, "_reply", unreadable_verdict)
    provider.answer = "El puerto recibió un total de 999 barcos durante el año 2024 [1]."
    tokens = []
    result = await ask(pipeline, "¿Recibió el puetro unos 1000 barcos en 2024?", on_token=tokens.append)

    assert "retrieval quality evaluator" in provider.all_text()
    assert result["answer"].strip() == "".join(tokens).strip() == provider.answer
    [call] = provider.generator_calls()
    assert "typos, synonyms and rounding" in call[0]["content"]


def test_prompt_variants_do_not_share_cached_answers(tmp_path, monkeypatch):
    pipeline, _, _ = build_pipeline(tmp_path, monkeypatch, [("port", "Port", "The port opened in May.")])
    monkeypatch.setattr(orchestrator, "_CHECK_COMPLETED_CLAIM", True, raising=False)
    first = pipeline._cache_config_hash(None)
    monkeypatch.setattr(orchestrator, "_CHECK_COMPLETED_CLAIM", False)
    assert pipeline._cache_config_hash(None) != first
