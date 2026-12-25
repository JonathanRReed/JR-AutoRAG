"""Answers made to look supported: the check must not be fooled by a citation mark or by shared words."""

import pytest

from app.core.answer_confidence import build_confidence_block
from app.core.answer_prompt import REFUSAL
from app.core.gatherer import EvidenceChunk
from app.core.hallucination_firewall import HallucinationFirewall


def verify(answer, *texts, query=""):
    chunks = [EvidenceChunk(f"source-{n}", "Source", text, 1.0) for n, text in enumerate(texts, 1)]
    return HallucinationFirewall().verify(answer, chunks, query)


def test_citation_marker_is_not_evidence():
    result = verify("The moon is made of cheese [1].")
    assert result.flagged_claims
    assert result.claim_verifications[0]["term_overlap"] == 0


@pytest.mark.parametrize(("answer", "source"), [
    ("The annual contract price is $900.", "The annual contract price is $100."),
    ("The treatment is effective.", "The treatment is not effective."),
    ("The retention period is 30 years [1].", "The retention period is 30 days."),
    ("The retention period is 30 business days [1].", "The retention period is 30 days."),
    ("The annual subscription price is €100 [1].", "The annual subscription price is $100."),
    ("The annual subscription price is 100 percent [1].", "The annual subscription price is $100."),
])
def test_a_changed_number_unit_or_not_is_flagged(answer, source):
    assert verify(answer, source).flagged_claims


@pytest.mark.parametrize(("answer", "source"), [
    ("The annual contract price is $100 [1].", "The annual contract price is $100."),
    ("The retention period is 30 days [1]", "The retention period is 30 days. The price is $100."),
    ("18 weeks [1].", "Parental leave lasts 18 weeks at full pay."),
    ("[1] The annual price is $100. The product is available.", "The annual price is $100. The product is available."),
])
def test_a_right_statement_is_supported(answer, source):
    result = verify(answer, source)
    assert not result.flagged_claims
    assert result.verified_claims >= 1


def test_every_line_of_a_list_is_checked():
    result = verify("Two rules apply:\n\n- Leave is 25 days [1].\n- Leave is 90 days [1].", "Leave is 25 days.")
    assert [claim["status"] for claim in result.claim_verifications] == ["supported", "unsupported"]


@pytest.mark.parametrize("answer", [
    REFUSAL,
    "The documents do not say who the chief executive is.",
    "The provided documents do not contain information about the refund limit.",
    "There is no mention of a refund limit in the sources.",
    "I couldn't find any details about the refund limit in your documents.",
    "The available documents do not specify the refund limit.",
    "This information is not available in the current knowledge base.",
    "The refund limit is not mentioned in these passages.",
    "I cannot determine the refund limit from the provided sources.",
    "Your documents do not cover the refund limit.",
    "I am unable to find the refund limit in the documents.",
    "There is no information about the refund limit within the available documents.",
    "The documents do not mention a limit; I cannot answer this question.",
    "The documents do not mention a limit, and there is no mention of a cap in the sources.",
])
def test_saying_the_documents_do_not_cover_it_is_not_a_claim(answer):
    result = verify(answer, "Leave is 25 days.")
    assert result.declined
    assert result.total_claims == 0


def test_false_claim_next_to_refusal_is_checked():
    result = verify(
        "Refunds take 30 days [1]. The documents do not mention a limit, but the refund fee is 900 pounds [9].",
        "Refunds take 30 days. The refund fee is 25 pounds.",
        query="How long do refunds take and what is the refund limit?",
    )
    assert result.total_claims == 2
    assert len(result.flagged_claims) == 1
    assert result.claim_verifications[1]["status"] == "invalid_citation"
    assert build_confidence_block(result.claim_verifications)["support"] != "supported"


@pytest.mark.parametrize("answer", [
    "The documents do not mention a limit [1].",
    "The documents do not mention a limit of 900 pounds.",
    "The documents do not mention a limit; the refund fee is high.",
    "The documents do not mention a limit, and the refund fee is high.",
    "The documents do not mention a limit, or the manager decides.",
    "The documents do not mention a limit, but the fee applies.",
    "The documents do not mention a limit, however the fee applies.",
    "Although the documents do not mention a limit, refunds are free.",
    "The documents do not mention a limit, though refunds are free.",
    "While the documents do not mention a limit, refunds are free.",
    "The documents do not mention a limit, whereas fees apply.",
    "The documents do not mention a limit; instead, fees apply.",
    "The documents do not mention a limit, except for travel.",
    "The documents do not mention a limit and the fee applies.",
    "The documents do not mention a limit and it costs extra.",
    "The documents do not mention a limit and they charge a fee.",
    "The documents do not mention a limit and there is a fee.",
])
def test_refusal_with_citation_extra_number_or_claim_clause_is_checked(answer):
    result = verify(answer, "Refunds take 30 days.", query="What is the refund limit?")
    assert not result.declined
    assert result.total_claims == 1


def test_refusal_may_repeat_a_number_from_the_question():
    result = verify(
        "The documents do not mention a 900 pound limit.",
        "Refunds take 30 days.",
        query="Is there a 900 pound limit?",
    )
    assert result.declined
    assert result.total_claims == 0


def test_a_statement_with_cannot_in_it_is_still_a_claim():
    result = verify("Employees cannot answer calls at night [1].", "Employees cannot answer calls at night.")
    assert not result.declined
    assert result.verified_claims == 1


@pytest.mark.parametrize(("answer", "source"), [
    (
        "Employees must not include personal information in documents sent to customers [1].",
        "Employees must not include personal information in documents sent to customers.",
    ),
    (
        "Employees must not include personal information in documents sent to customers.",
        "Employees must not include personal information in documents sent to customers.",
    ),
    (
        "Contracts must not be found in shared documents.",
        "Contracts must not be found in shared documents.",
    ),
    (
        "Documents are not covered by the guarantee.",
        "Documents are not covered by the guarantee.",
    ),
    (
        "The fee is not stated on the invoice; it is 40 pounds.",
        "The fee is not stated on the invoice; it is 40 pounds.",
    ),
])
def test_negated_statements_about_documents_are_not_refusals(answer, source):
    result = verify(answer, source)
    assert not result.declined
    assert result.verified_claims == 1
    assert not result.flagged_claims


def test_a_bracketed_year_is_not_a_citation():
    result = verify("The [2024] standard asks for 14 characters [1].", "The standard asks for 14 characters. It is from 2024.")
    assert result.claim_verifications[0]["status"] != "invalid_citation"


@pytest.mark.parametrize("answer", [
    "Payroll questions go to the harbour office in Lisbon every winter [1].",
    "Payroll questions go to the service desk in Lisbon [1].",
])
def test_a_place_the_source_does_not_name_is_flagged(answer):
    assert verify(answer, "Payroll questions go to the service desk in building two.").flagged_claims


def test_another_form_of_the_same_word_counts():
    result = verify("Employees request their leave in writing [1].", "An employee's leave is requested in writing.")
    assert not result.flagged_claims
