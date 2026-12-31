"""Build the ``confidence`` block of a query response.

The reflection score is a heuristic about answer shape (length, citations,
overlap with context). It does not know whether the hallucination firewall or
the evidence contract passed, so on its own it can report full confidence for
an answer that a verification check rejected. This module caps the reflection
score by the checks that ran. Keep that score separate from what we show.
The display ceiling is applied only after the pipeline has chosen its answer.
"""

from __future__ import annotations

from typing import Any

# Console bands (src/components/features/ConfidenceIndicator.tsx):
# high >= 0.8, medium >= 0.5, low > 0.
#
# A failed hallucination check means claims in the answer are not supported by
# the retrieved text, so the answer must not read better than "low".
HALLUCINATION_FAIL_CAP = 0.4
# A failed evidence contract means too few claims are backed by quoted
# evidence. The answer may still be partly right, so it reads "medium" at most.
EVIDENCE_CONTRACT_FAIL_CAP = 0.7
# A hallucination check that crashed leaves the answer unverified, so it reads
# "medium" at most, like a failed evidence contract.
HALLUCINATION_ERROR_CAP = 0.7
# Score used when no reflection result exists.
DEFAULT_REFLECTION_CONFIDENCE = 0.5

CAPPED_BY_HALLUCINATION = "hallucination_check"
CAPPED_BY_EVIDENCE_CONTRACT = "evidence_contract"
CAPPED_BY_HALLUCINATION_ERROR = "hallucination_check_error"
CAPPED_BY_NO_GENERATOR = "no_generator"


def cap_confidence(
    score: float,
    *,
    hallucination_pass: bool | None,
    evidence_contract_pass: bool | None,
    hallucination_check_error: bool = False,
) -> tuple[float, list[str]]:
    """Cap ``score`` by failed checks. A check that did not run (None) caps nothing,
    unless it was meant to run and crashed (``hallucination_check_error``).

    Returns the capped score and the names of the checks that lowered it.
    """
    capped = float(score)
    capped_by: list[str] = []
    if hallucination_pass is False and capped > HALLUCINATION_FAIL_CAP:
        capped = HALLUCINATION_FAIL_CAP
        capped_by.append(CAPPED_BY_HALLUCINATION)
    elif hallucination_pass is None and hallucination_check_error and capped > HALLUCINATION_ERROR_CAP:
        capped = HALLUCINATION_ERROR_CAP
        capped_by.append(CAPPED_BY_HALLUCINATION_ERROR)
    if evidence_contract_pass is False and capped > EVIDENCE_CONTRACT_FAIL_CAP:
        capped = EVIDENCE_CONTRACT_FAIL_CAP
        capped_by.append(CAPPED_BY_EVIDENCE_CONTRACT)
    return capped, capped_by


# The most that is shown, by local model. Of 240 questions set aside for this, gemma4:e4b was right in 127 of the
# 160 answers shown at 0.7. Nothing that was tried told surer answers apart well enough to show more.
MEASURED = {"gemma4:e4b": 0.7}
UNMEASURED = 0.5


def _display_score(decision_score: float, generator_model: str | None) -> float:
    """Limit the displayed estimate without changing reflection or verification."""
    return min(decision_score, MEASURED.get(generator_model or "", UNMEASURED))


def build_confidence_block(
    *,
    reflection_confidence: float | None,
    factors: dict[str, Any],
    hallucination_pass: bool | None = None,
    hallucination_check_error: bool = False,
    evidence_contract_pass: bool | None = None,
    no_generator_reason: str | None = None,
    extra: dict[str, Any] | None = None,
    generator_model: str | None = None,
) -> dict[str, Any]:
    """Return the response ``confidence`` block.

    ``no_generator_reason`` is set when the answer text did not come from a
    model (no provider configured, or the provider failed and a fallback
    message was returned). Such an answer reports ``overall`` 0.0.
    """
    uncapped = (
        float(reflection_confidence)
        if reflection_confidence is not None
        else DEFAULT_REFLECTION_CONFIDENCE
    )
    decision_score, capped_by = cap_confidence(
        uncapped,
        hallucination_pass=hallucination_pass,
        evidence_contract_pass=evidence_contract_pass,
        hallucination_check_error=hallucination_check_error,
    )
    block: dict[str, Any] = {}
    if no_generator_reason is not None:
        # Named even when the score was already 0: readers use it to tell that no model answered.
        capped_by.append(CAPPED_BY_NO_GENERATOR)
        decision_score = 0.0
        block["reason"] = no_generator_reason
    block.update({
        "decision_score": decision_score,
        "overall": _display_score(decision_score, generator_model),
        "measured": generator_model in MEASURED,
        "factors": dict(factors),
        "hallucination_pass": hallucination_pass,
        "evidence_contract_pass": evidence_contract_pass,
        "capped_by": capped_by,
        "uncapped": uncapped,
    })
    if extra:
        block.update(extra)
    return block


def recap_cached_confidence(block: Any, *, generator_model: str | None = None) -> Any:
    """Apply caps to a confidence block cached before caps existed.

    Reapply the current display ceiling even to a previously capped answer.
    """
    if not isinstance(block, dict) or "overall" not in block:
        return block
    if "capped_by" in block:
        decision = block.get("decision_score", block["overall"])
        if not isinstance(decision, (int, float)):
            return block
        shown = _display_score(decision, generator_model)
        if "decision_score" in block and block["overall"] == shown:
            return block
        return {**block, "decision_score": decision, "overall": shown, "measured": generator_model in MEASURED}
    extra = {
        key: value
        for key, value in block.items()
        if key not in {"overall", "factors", "hallucination_pass", "evidence_contract_pass"}
    }
    return build_confidence_block(
        reflection_confidence=block.get("overall"),
        factors=block.get("factors") or {},
        hallucination_pass=block.get("hallucination_pass"),
        evidence_contract_pass=block.get("evidence_contract_pass"),
        generator_model=generator_model,
        extra=extra,
    )


def recap_cached_result(result: dict[str, Any], *, generator_model: str | None = None) -> dict[str, Any]:
    """Apply caps to a cached query result in place and return it.

    The response carries the score twice, as ``confidence.overall`` and as
    ``metrics.answer_confidence``. Both are updated, so a consumer reading
    either one sees the capped value.
    """
    if "confidence" not in result:
        return result
    recapped = recap_cached_confidence(result["confidence"], generator_model=generator_model)
    result["confidence"] = recapped
    metrics = result.get("metrics")
    if isinstance(recapped, dict) and isinstance(metrics, dict) and "answer_confidence" in metrics:
        metrics["answer_confidence"] = recapped.get("overall", metrics["answer_confidence"])
    return result
