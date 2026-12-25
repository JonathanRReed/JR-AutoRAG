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


def test_repeated_comma_range_and_adjacent_citations_are_read():
    r_dup = verify("Refunds take 30 days [1, 1].", "Refunds take 30 days.")
    assert not r_dup.flagged_claims
    assert r_dup.verified_claims == 1
    assert build_confidence_block(r_dup.claim_verifications)["support"] == "supported"

    r_pair = verify(
        "Refunds take 30 days and cost 25 pounds [1, 2].",
        "Refunds take 30 days.",
        "Refunds cost 25 pounds.",
    )
    assert not r_pair.flagged_claims
    assert r_pair.claim_verifications[0]["cited_source_ids"] == ["source-1", "source-2"]

    r_range = verify(
        "Refunds take 30 days, cost 25 pounds, and need a receipt [1-3].",
        "Refunds take 30 days.",
        "Refunds cost 25 pounds.",
        "Refunds need a receipt.",
    )
    assert not r_range.flagged_claims
    assert r_range.claim_verifications[0]["cited_source_ids"] == ["source-1", "source-2", "source-3"]

    r_adj = verify(
        "Refunds take 30 days and cost 25 pounds [1][2].",
        "Refunds take 30 days.",
        "Refunds cost 25 pounds.",
    )
    assert not r_adj.flagged_claims
    assert r_adj.claim_verifications[0]["cited_source_ids"] == ["source-1", "source-2"]


def test_trailing_citation_after_period_belongs_to_preceding_sentence():
    r_ok = verify("Refunds take 30 days. [1]", "Refunds take 30 days.")
    assert r_ok.total_claims == 1
    assert r_ok.verified_claims == 1
    assert not r_ok.flagged_claims
    assert r_ok.claim_verifications[0]["cited_source_ids"] == ["source-1"]
    assert build_confidence_block(r_ok.claim_verifications)["support"] == "supported"

    r_wrong = verify(
        "Refunds take 30 days. [1]",
        "Hotels cost 140 pounds.",
        "Refunds take 30 days.",
    )
    assert r_wrong.total_claims == 1
    assert len(r_wrong.flagged_claims) == 1
    assert r_wrong.claim_verifications[0]["cited_source_ids"] == ["source-1"]


def test_citation_range_limit_and_year_staying_text():
    from app.core.citation_verifier import CitationVerifier

    chunks = [EvidenceChunk(f"source-{n}", "Source", "Refunds take 30 days.", 1.0) for n in range(1, 13)]
    fw = HallucinationFirewall()
    cv = CitationVerifier()

    r_ten = fw.verify("Refunds take 30 days [1-10].", chunks, "")
    assert not r_ten.flagged_claims
    assert len(r_ten.claim_verifications[0]["cited_source_ids"]) == 10
    assert cv.verify("Refunds take 30 days [1-10].", chunks).final_pass

    r_eleven = fw.verify("Refunds take 30 days [1-11].", chunks, "")
    assert r_eleven.claim_verifications[0]["has_citation"] is False
    assert r_eleven.claim_verifications[0]["cited_source_ids"] == []
    assert cv.extract_citations("Refunds take 30 days [1-11].") == []

    year_chunk = EvidenceChunk("source-1", "Source", "In 2024 refunds take 30 days.", 1.0)
    r_year = fw.verify("In [2024] refunds take 30 days [1].", [year_chunk], "")
    assert not r_year.flagged_claims
    assert r_year.claim_verifications[0]["cited_source_ids"] == ["source-1"]
    assert fw.verify("In [2024] refunds take 30 days.", [year_chunk], "").claim_verifications[0]["has_citation"] is False
    assert cv.verify("Refunds take 30 days [1, 1] and [1, 2] and [1-3] in [2024].", chunks[:3]).final_pass
    assert not cv.verify("Refunds take 30 days [1, 9].", chunks[:2]).final_pass


def test_forty_percent_overlap_is_not_supported_by_default_firewall():
    result = verify(
        "Managers steal refunds from elderly customers [1].",
        "Refunds are approved for customers.",
    )
    assert result.flagged_claims
    assert result.claim_verifications[0]["term_overlap"] == pytest.approx(0.4)
    assert result.claim_verifications[0]["status"] == "unsupported"
    assert build_confidence_block(result.claim_verifications)["support"] != "supported"


@pytest.mark.parametrize("answer", [
    "**Managers steal refunds from elderly customers.**",
    "Note: Managers steal refunds from elderly customers.",
    "## Refunds take 90 days",
    "The 90 day rules:",
    "90 days.",
])
def test_bold_note_and_numbered_headings_or_short_lines_are_checked(answer):
    result = verify(answer, "Refunds take 30 days for customers.")
    assert result.total_claims == 1
    assert result.flagged_claims
    assert result.statements_skipped == 0


def test_unnumbered_headings_lead_ins_and_short_lines_are_counted_as_skipped():
    answer = (
        "## Refund policy\n\n"
        "The rules below apply:\n\n"
        "See below.\n\n"
        "Refunds take 30 days [1]."
    )
    result = verify(answer, "Refunds take 30 days.")
    assert result.total_claims == 1
    assert result.verified_claims == 1
    assert result.statements_skipped == 3


@pytest.mark.parametrize(("source", "true_claim", "false_claim"), [
    (
        "正式员工每年享有25天带薪年假。",
        "正式员工每年享有25天带薪年假 [1].",
        "外星人偷走了25只绿色小猫 [1].",
    ),
    (
        "Постоянные сотрудники получают 25 дней оплачиваемого отпуска каждый год.",
        "Постоянные сотрудники получают 25 дней оплачиваемого отпуска [1].",
        "Кошки украли 25 синих велосипедов на крыше [1].",
    ),
    (
        "يحصل الموظفون الدائمون على 25 يوما من الإجازة السنوية المدفوعة.",
        "يحصل الموظفون الدائمون على 25 يوما من الإجازة السنوية [1].",
        "سرقت القطط 25 دراجة زرقاء من المكتب [1].",
    ),
    (
        "Geschäftsführer prüfen Rückerstattungen für Überweisungen innerhalb von 25 Tagen.",
        "Geschäftsführer prüfen Rückerstattungen für Überweisungen innerhalb von 25 Tagen [1].",
        "Vögel stehlen Bücher über Bäume innerhalb von 25 Tagen [1].",
    ),
    (
        "正社員は毎年25日間の有給休暇を取得できます。",
        "正社員は毎年25日間の有給休暇を取得できます [1].",
        "宇宙人が25台の青い自転車を盗みました [1].",
    ),
    (
        "พนักงานประจำได้รับวันลาพักร้อน 25 วันต่อปี",
        "พนักงานประจำได้รับวันลาพักร้อน 25 วันต่อปี [1].",
        "แมวขโมยจักรยานสีฟ้า 25 คันบนหลังคา [1].",
    ),
])
def test_non_latin_and_umlaut_claims_are_checked_accurately(source, true_claim, false_claim):
    ok = verify(true_claim, source)
    assert ok.verified_claims == 1
    assert not ok.flagged_claims

    bad = verify(false_claim, source)
    assert bad.flagged_claims
    assert bad.verified_claims == 0


@pytest.mark.parametrize(("answer", "source"), [
    ("25 [1].", "Refunds take 25 days."),
    ("25% [1].", "Discount is 25%."),
])
def test_numbers_only_claim_is_never_supported(answer, source):
    result = verify(answer, source)
    assert result.total_claims == 1
    assert result.flagged_claims
    assert result.verified_claims == 0


@pytest.mark.parametrize(("query", "relevant", "unrelated"), [
    ("年假天数", "正式员工每年享有25天带薪年假。", "食堂每周五提供水果。"),
    ("оплачиваемого отпуска", "Сотрудники получают 25 дней оплачиваемого отпуска.", "Погода сегодня солнечная и теплая."),
    ("الإجازة السنوية", "يحصل الموظفون على 25 يوما من الإجازة السنوية.", "المطعم يفتح أبوابه صباحا."),
    ("Rückerstattungen Überweisungen", "Geschäftsführer prüfen Rückerstattungen für Überweisungen.", "Der Garten blüht im Frühling."),
])
def test_compression_handles_non_latin_scripts_and_keeps_best_passage(query, relevant, unrelated):
    from app.core.compression import ContextCompressor

    chunks = [
        EvidenceChunk("c-unrelated", "Other", unrelated, 0.5),
        EvidenceChunk("c-relevant", "Policy", relevant, 0.9),
    ]
    compressor = ContextCompressor(max_tokens=4)  # smaller than any single passage
    extracted = compressor.compress_extractive(chunks, query=query)
    assert extracted.chunks_used >= 1
    assert extracted.passages
    assert relevant in extracted.passages[0]["body"]

    simple = compressor.compress_simple(chunks)
    assert simple.chunks_used >= 1
    assert simple.passages


def test_markdown_table_header_row_is_not_a_claim_and_data_rows_are():
    table = (
        "| Employee Leave Category Name | Statutory Paid Days Allowed |\n"
        "| --- | --- |\n"
        "| Annual leave | 25 days [1] |\n"
        "| Sick leave | 90 days [1] |\n"
        "|Bonus|Unverified|"
    )
    result = verify(table, "Annual leave is 25 days.")
    assert [claim["status"] for claim in result.claim_verifications] == [
        "supported",
        "unsupported",
        "unsupported",
    ]
    assert result.total_claims == 3
    assert result.verified_claims == 1


def test_a_marker_after_the_full_stop_belongs_to_the_sentence_before():
    refunds, shipping = "Refunds take 30 days.", "Shipping takes 5 business days."
    result = verify("Refunds take 30 days. [1] Shipping takes 5 business days. [2]", refunds, shipping)
    assert [claim["status"] for claim in result.claim_verifications] == ["supported", "supported"]
    # The first sentence cites the wrong passage, and the second must not hide that.
    result = verify("Refunds take 30 days. [2] Shipping takes 5 business days. [2]", refunds, shipping)
    assert [claim["status"] for claim in result.claim_verifications] == ["unsupported", "supported"]


def test_markers_in_front_stay_with_their_own_sentence():
    refunds, shipping = "Refunds take 30 days.", "Shipping takes 5 business days."
    for answer in ("[1] Refunds take 30 days. [2] Shipping takes 5 business days.",
                   "[1] Refunds take 30 days.\n[2] Shipping takes 5 business days."):
        result = verify(answer, refunds, shipping)
        assert [claim["status"] for claim in result.claim_verifications] == ["supported", "supported"]


@pytest.mark.parametrize(("row", "status"), [
    ("| 2023 | $100M | 50% [1] |", "supported"),
    ("| 2023 | $900M | 50% [1] |", "unsupported"),
])
def test_a_table_row_of_numbers_is_read_with_its_headings(row, status):
    result = verify(f"| Year | Revenue | Margin |\n|---|---|---|\n{row}", "In the year 2023 revenue was $100M and the margin was 50%.")
    assert [claim["status"] for claim in result.claim_verifications] == [status]


def test_im_unable_is_a_refusal():
    assert verify("I'm unable to find the refund limit in the documents.", "Leave is 25 days.").declined


def test_arabic_with_and_without_vowel_signs_is_the_same_word():
    plain = "\u0645\u062f\u0629 \u0627\u0644\u0625\u062c\u0627\u0632\u0629 \u0627\u0644\u0633\u0646\u0648\u064a\u0629 25 \u064a\u0648\u0645\u0627"
    marked = ("\u0645\u064f\u062f\u0651\u064e\u0629\u064f \u0627\u0644\u0625\u0650\u062c\u064e\u0627\u0632\u064e\u0629\u0650 "
              "\u0627\u0644\u0633\u0651\u064e\u0646\u064e\u0648\u0650\u064a\u0651\u064e\u0629\u0650 25 \u064a\u064e\u0648\u0652\u0645\u064b\u0627")
    assert not verify(f"{marked} [1].", plain).flagged_claims


@pytest.mark.parametrize("answer", [
    "1. Refunds take 30 days [1].\n2. Shipping takes 5 business days [2].",
    "1) Refunds take 30 days [1].\n2) Shipping takes 5 business days [2].",
    "Here is what I found. [1] Refunds take 30 days. [2] Shipping takes 5 business days.",
])
def test_list_numbers_and_lead_ins_are_not_statements_of_their_own(answer):
    result = verify(answer, "Refunds take 30 days.", "Shipping takes 5 business days.")
    assert [claim["status"] for claim in result.claim_verifications if claim["status"] == "supported"] == ["supported"] * 2
    assert not any(claim["claim"].strip() in {"1.", "2."} for claim in result.claim_verifications)


@pytest.mark.parametrize("answer", [
    "90 days is the refund period for all customers [1].",
    "(90) days refunds take for all customers [1].",
    "Refunds take approx. 90. Refunds are for all customers [1].",
    "Refunds are for all customers [1].\n$900.",
    "Refunds are for all customers [1].\n90.",
    "| Period | Fee |\n|---|---|\n| (900) | 45 [1] |",
])
def test_a_wrong_figure_is_not_taken_for_a_list_number(answer):
    assert verify(answer, "Refunds take 45 days for all customers. The period is 45 and the fee is 45.").flagged_claims


def test_according_to_opens_a_statement_and_not_a_lead_in():
    texts = "According to the policy, refunds take 25 days.", "Shipping takes 5 business days.", "Parcels are insured."
    result = verify("According to the policy, refunds take 25 days. [1] Shipping takes 5 business days. [2] Parcels are insured. [3]", *texts)
    assert (result.verified_claims, result.total_claims) == (3, 3)


def test_a_table_of_right_numbers_under_invented_headings_is_flagged():
    result = verify("| Fraud | Arson | Theft |\n|---|---|---|\n| 2023 | 100 | 50 [1] |", "In 2023 revenue was 100 and costs were 50.")
    assert result.flagged_claims


def test_yes_with_a_source_is_left_unchecked():
    result = verify("Yes [1].", "Refunds take 30 days.")
    assert (result.total_claims, result.statements_skipped) == (0, 1)
