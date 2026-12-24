"""Answers made to look supported: the check must not be fooled by a citation mark or by shared words."""

import pytest

from app.core.gatherer import EvidenceChunk
from app.core.hallucination_firewall import HallucinationFirewall


def verify(answer, *texts):
    chunks = [EvidenceChunk(f"source-{n}", "Source", text, 1.0) for n, text in enumerate(texts, 1)]
    return HallucinationFirewall().verify(answer, chunks, "")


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
    "I cannot answer this question because the information is not available in the current knowledge base.",
    "The documents do not say who the chief executive is.",
])
def test_saying_the_documents_do_not_cover_it_is_not_a_claim(answer):
    result = verify(answer, "Leave is 25 days.")
    assert result.declined
    assert result.total_claims == 0


def test_a_statement_with_cannot_in_it_is_still_a_claim():
    result = verify("Employees cannot answer calls at night [1].", "Employees cannot answer calls at night.")
    assert not result.declined
    assert result.verified_claims == 1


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
