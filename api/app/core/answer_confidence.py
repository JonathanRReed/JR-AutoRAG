"""Say in words how far the check after an answer got.

The check compares words, numbers and "not" in each statement with the passages
it cites. It cannot tell whether a statement is true, so the result is one of
four words and never a probability. This is the one place that turns the check
into something a person or a client reads: a calibrated "I don't know" belongs
here once there is one.
"""

from __future__ import annotations

from typing import Any

SUPPORTED = "supported"
PARTLY_SUPPORTED = "partly_supported"
NOT_SUPPORTED = "not_supported"
NOT_CHECKED = "not_checked"

# ``confidence.overall`` is kept for clients that read it. It is one fixed value
# per word, the ceilings earlier versions used, and says nothing the word does
# not. It is 0 only when no model wrote the answer.
OVERALL = {SUPPORTED: 0.7, PARTLY_SUPPORTED: 0.5, NOT_SUPPORTED: 0.4, NOT_CHECKED: 0.4}

# Below this share of common words a statement was not matched to its source at all.
_MATCHED_OVERLAP = 0.25


def _clashes(claim: dict[str, Any]) -> bool:
    """The source says something else, or there is no such source."""
    if claim.get("semantic_verdict") in ("contradicted", "conflicting"):
        return True
    overlap = claim.get("term_overlap", 0.0)
    return (
        claim["status"] == "invalid_citation"
        or not claim.get("numeric_consistent", True)
        or overlap == 0.0
        or (not claim.get("polarity_consistent", True) and overlap >= _MATCHED_OVERLAP)
    )


def build_confidence_block(
    claims: list[dict[str, Any]],
    *,
    declined: bool = False,
    keywords_only: bool = False,
    check_failed: bool = False,
    truncated: bool = False,
    no_documents_used: bool = False,
    no_generator_reason: str | None = None,
    hallucination_pass: bool | None = None,
    statements_skipped: int = 0,
) -> dict[str, Any]:
    """Return the response ``confidence`` block for the checked statements of an answer."""
    total = len(claims)
    supported = sum(claim["status"] == "supported" for claim in claims)
    if no_generator_reason is not None:
        support, reason = NOT_CHECKED, no_generator_reason
    elif truncated:
        support, reason = NOT_CHECKED, "The answer was cut off at the length limit, so it was not checked."
    elif no_documents_used:
        support, reason = NOT_CHECKED, "No document was used to write this answer, so it was not checked against any source."
    elif check_failed:
        support, reason = NOT_CHECKED, "The check of this answer against its sources failed to run."
    elif not total:
        support = NOT_CHECKED
        reason = (
            "Search ran without the embedding model and found no answer, so there was nothing to check."
            if declined and keywords_only else "The answer says the documents do not cover this, so there was nothing to check."
            if declined else "The answer makes no statement that could be checked against a source."
        )
    elif supported == total:
        support = SUPPORTED
        reason = (
            "Every statement that was checked shares at least half of its words, "
            "and all of its numbers and names, with its source. "
            "That is not proof that it says the same."
        )
    elif supported:
        support = PARTLY_SUPPORTED
        reason = f"{supported} of {total} statements match their source. Check the others yourself."
    elif any(_clashes(claim) for claim in claims):
        support, reason = NOT_SUPPORTED, "The sources do not say this. Check them before you rely on the answer."
    else:
        support = NOT_CHECKED
        reason = "The answer is worded too differently from its sources for this check to tell."
    if no_generator_reason is None and not check_failed and statements_skipped > 0:
        noun = "short line or heading was" if statements_skipped == 1 else "short lines or headings were"
        reason = f"{reason} {statements_skipped} {noun} not checked."
    return {
        "support": support,
        "reason": reason,
        "statements_checked": total,
        "statements_supported": supported,
        "statements_skipped": statements_skipped,
        "hallucination_pass": hallucination_pass,
        "overall": OVERALL[support] if no_generator_reason is None else 0.0,
    }
