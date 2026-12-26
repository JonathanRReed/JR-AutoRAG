"""The checks of an answer knew only the letters a to z. A right answer in Arabic or Chinese was called unsupported."""

import asyncio
import random
import re
import time
from types import SimpleNamespace

import pytest

from app.core.compression import ContextCompressor
from app.core.evidence_contract import EvidenceContract
from app.core.hallucination_firewall import HallucinationFirewall
from app.core.reflection import SelfReflector
from app.core.retrieval_evaluator import RetrievalEvaluator
from app.core.uncertainty_monitor import compute_evidence_coverage
from app.core.words import count_words, is_other_alphabet, plain_numbers, sentence_parts, split_sentences, words_and_values

from test_answer_confidence import FakeProvider, answer_pipeline

# A text, a question, the right answer, an answer with another number, and one about something else.
HARBOUR = {
    "Russian": ("Порт открывается в шесть утра. Плата за стоянку судна составляет 130 евро.", "Какая плата за стоянку судна?",
                "Плата за стоянку судна составляет 130 евро [1].", "Плата за стоянку судна составляет 190 евро [1].",
                "Библиотека закрыта каждый понедельник зимой [1]."),
    "Greek": ("Το λιμάνι ανοίγει στις έξι το πρωί. Το τέλος στάθμευσης του πλοίου είναι 130 ευρώ.", "Ποιο είναι το τέλος στάθμευσης;",
              "Το τέλος στάθμευσης του πλοίου είναι 130 ευρώ [1].", "Το τέλος στάθμευσης του πλοίου είναι 190 ευρώ [1].",
              "Η βιβλιοθήκη κλείνει κάθε Δευτέρα χειμώνα [1]."),
    "Arabic": ("يفتح الميناء في السادسة صباحا. رسوم رسو السفينة هي ١٣٠ يورو.", "كم رسوم رسو السفينة؟",
               "رسوم رسو السفينة هي 130 يورو [1].", "رسوم رسو السفينة هي 190 يورو [1].", "المكتبة مغلقة كل اثنين شتاء [1]."),
    "Hindi": ("बंदरगाह सुबह छह बजे खुलता है। जहाज का लंगर शुल्क 130 यूरो है।", "जहाज का लंगर शुल्क कितना है?",
              "जहाज का लंगर शुल्क 130 यूरो है [1]।", "जहाज का लंगर शुल्क 190 यूरो है [1]।", "पुस्तकालय सर्दियों में हर सोमवार बंद रहता [1]।"),
    "Chinese": ("港口早上六点开放。船舶停泊费为130欧元。", "船舶停泊费是多少？", "船舶停泊费为130欧元[1]。", "船舶停泊费为190欧元[1]。", "图书馆冬季每周一闭馆休息[1]。"),
    "Japanese": ("港は朝六時に開きます。船の停泊料は130ユーロです。", "船の停泊料はいくらですか", "船の停泊料は130ユーロです[1]。", "船の停泊料は190ユーロです[1]。",
                 "図書館冬季毎週月曜休館[1]。"),
    "Thai": ("ท่าเรือเปิดหกโมงเช้า ค่าจอดเรือคือ 130 ยูโร", "ค่าจอดเรือเท่าไร", "ค่าจอดเรือคือ 130 ยูโร [1]", "ค่าจอดเรือคือ 190 ยูโร [1]",
             "ห้องสมุดปิดทุกวันจันทร์ฤดูหนาว [1]"),
}


def chunk(text):
    return SimpleNamespace(id="c1", title="Harbour", snippet=text, source_document_ids=("d",), doc_id="d")


def supported(answer, text, question):
    result = HallucinationFirewall(strict_mode=False, min_overlap=0.25, min_pass_rate=0.4).verify(answer, [chunk(text)], question)
    assert result.total_claims == 1
    return result.verified_claims == 1


@pytest.mark.parametrize("language", HARBOUR)
def test_an_answer_is_compared_with_its_source(language):
    text, question, right, wrong_number, elsewhere = HARBOUR[language]
    assert supported(right, text, question)
    assert not supported(wrong_number, text, question)
    assert not supported(elsewhere, text, question)

    contract = EvidenceContract(min_coverage=0.7)
    assert contract.verify_answer(right, [chunk(text)]).coverage_ratio == 1
    for wrong in (wrong_number, elsewhere):
        result = contract.verify_answer(wrong, [chunk(text)])
        assert result.verified_claims, "a sentence that is not looked at can't fail"
        assert result.coverage_ratio == 0


@pytest.mark.parametrize("language", HARBOUR)
def test_the_right_passage_is_seen_to_fit_the_question(language):
    text, question, right, _, elsewhere = HARBOUR[language]
    fits = RetrievalEvaluator()._compute_term_overlap
    assert fits(question, text) > 0.4
    assert fits(question, elsewhere) < 0.2
    assert compute_evidence_coverage(right, text) > 0.9
    assert compute_evidence_coverage(elsewhere, text) < 0.3
    issues = SelfReflector().reflect(right, question, [chunk(text)], text).issues
    assert "Low overlap between query and answer terms" not in issues


@pytest.mark.parametrize("language", HARBOUR)
def test_the_whole_app_trusts_a_right_answer_and_not_a_wrong_one(tmp_path, monkeypatch, language):
    text, question, right, wrong_number, _ = HARBOUR[language]
    pipeline = answer_pipeline(tmp_path, monkeypatch, enforce_evidence_contract=True)
    pipeline._retrieval._docs.add(title="Harbour", text=text)
    pipeline._retrieval.build()

    pipeline._provider = FakeProvider(right)
    good = asyncio.run(pipeline.answer(question))["confidence"]
    assert (good["hallucination_pass"], good["evidence_contract_pass"], good["capped_by"]) == (True, True, [])

    pipeline._provider = FakeProvider(wrong_number)
    bad = asyncio.run(pipeline.answer(question + " ?"))["confidence"]
    assert bad["hallucination_pass"] is False
    assert bad["overall"] < 0.5


def test_a_long_context_is_shortened_by_sentence_in_every_alphabet():
    filler = "图书馆冬季每周一闭馆休息。" * 60
    result = ContextCompressor().compress_extractive([chunk(filler + "船舶停泊费为130欧元。" + filler)], "船舶停泊费是多少？", 100)
    assert "130" in result.text


def test_sentences_end_without_a_space():
    assert split_sentences("他说：「关门了。」然后走了。") == ["他说：「关门了。」", "然后走了。", ""]
    assert split_sentences("كم الرسوم؟ مئة يورو. نعم.") == ["كم الرسوم؟", "مئة يورو.", "نعم."]


@pytest.mark.parametrize("text, cut", [
    ("The fee is 130 euros. [1] The office is closed. [2]", ["The fee is 130 euros. [1]", "The office is closed. [2]"]),
    ("The fee is 130 euros.[1] The office is closed.[2]", ["The fee is 130 euros.[1]", "The office is closed.[2]"]),
    ("The fee is 130 euros [1]. The office is closed [2].", ["The fee is 130 euros [1].", "The office is closed [2]."]),
    ("Is it 130? [1][2] It is! [1], [3] Good.", ["Is it 130? [1][2]", "It is! [1], [3]", "Good."]),
    ("It is 130. (Doc: Port rules, 2024) So pay. [Source: 2] (Source: a) End.",
     ["It is 130. (Doc: Port rules, 2024)", "So pay. [Source: 2] (Source: a)", "End."]),
    ("费用为130欧元。 [1]图书馆闭馆！[2] [3]好。", ["费用为130欧元。 [1]", "图书馆闭馆！[2] [3]", "好。", ""]),
    ("शुल्क 130 यूरो है। [1] पुस्तकालय बंद है। [2]", ["शुल्क 130 यूरो है। [1]", "पुस्तकालय बंद है। [2]"]),
    # The source comes first here.
    ("[1] The fee is 130 euros. [2] The office is closed.", ["[1] The fee is 130 euros.", "[2] The office is closed."]),
    ("The fee is 130 euros. [2] says that it is 120.", ["The fee is 130 euros.", "[2] says that it is 120."]),
    ("1. [1] The fee is 130 euros.", ["1.", "[1] The fee is 130 euros."]),
    # No citation of ours, or one on a line of its own.
    ("See there. [note] Go on. [1]: a list", ["See there.", "[note] Go on.", "[1]: a list"]),
    ("The fee is 130 euros.\n[1] Port rules", ["The fee is 130 euros.", "[1] Port rules"]),
])
def test_a_citation_after_the_full_stop_stays_with_its_sentence(text, cut):
    assert split_sentences(text) == cut
    assert "".join(sentence_parts(text)) == "".join(sentence_parts(text, lines=True)) == text


def test_a_source_named_first_on_a_later_line_stays_with_what_follows():
    assert split_sentences("Here are the rules:\n\n1. [1] The fee is 130 euros. [2] The office is closed.") == [
        "Here are the rules:\n\n1.", "[1] The fee is 130 euros.", "[2] The office is closed."]
    assert split_sentences("Rules:\n[1] The fee is 130 euros. [2] The office is closed.") == [
        "Rules:\n[1] The fee is 130 euros.", "[2] The office is closed."]
    assert split_sentences("[1] The fee is\n130 euros. [2] The office is closed.") == ["[1] The fee is\n130 euros.", "[2] The office is closed."]
    assert split_sentences("Is it open? No. [1] The office opens at nine. [2]") == ["Is it open?", "No. [1]", "The office opens at nine. [2]"]
    # A sentence can end in a short form. Its source must not go to the next one.
    assert split_sentences("The study is by Smith et al. [1] The museum is on Elm Street. [2]") == [
        "The study is by Smith et al. [1]", "The museum is on Elm Street. [2]"]
    assert split_sentences("It is due before noon. [1] The office is closed. [2]") == ["It is due before noon. [1]", "The office is closed. [2]"]


def test_a_text_without_citations_is_cut_as_before():
    old = re.compile(r"((?<=[.!?])\s+|\n+)")
    pick = random.Random(4)
    for _ in range(3000):
        text = "".join(pick.choice(["a", "B1", ".", "!", "?", " ", "\n", "[", "]", "(", "x.y", "1"]) for _ in range(pick.randint(0, 25)))
        if not re.search(r"\[1+\]", text):
            assert sentence_parts(text, lines=True) == old.split(text), text


@pytest.mark.parametrize("right, other, form", [
    (right, other, form)
    for right, other in [("The mooring fee for a boat is 130 euros.", "The library is closed every Monday in winter."),
                         ("Плата за стоянку судна составляет 130 евро.", "Библиотека закрыта каждый понедельник зимой."),
                         ("船舶停泊费用为130欧元。", "图书馆冬季每周一闭馆休息。")]
    for form in ("{0}{1} [{2}]", "{0}{1}[{2}]", "{0} [{2}]{1}")
])
def test_a_claim_is_checked_against_the_source_it_names(right, other, form):
    """The citation was cut off, so any source would do."""
    chunks = [chunk(other), chunk(right)]
    chunks[0].id, chunks[1].id = "a", "b"
    for slot, passes in (("1", False), ("2", True), ("9", False)):
        answer = form.format(right[:-1], right[-1], slot)
        # Last in the answer, and with a sentence after it.
        for text in (answer, f"{answer} {form.format(other[:-1], other[-1], '1')}"):
            claims = HallucinationFirewall().verify(text, chunks, "").claim_verifications
            assert (claims[0]["status"] == "supported") == passes, text
            assert all(claim["status"] == "supported" for claim in claims[1:]), text
            verified = EvidenceContract().verify_answer(text, chunks).verified_claims
            assert verified[0].supported == passes, text


def test_numbers_are_the_same_in_every_script():
    assert plain_numbers("费用为١٣٠欧元和-5度") == "费用为 130 欧元和 -5 度"
    assert plain_numbers("It costs 130€.") == "It costs 130€."
    # Signs in a number that are none of ours. A comma between two numbers, or at the end of a clause, stays one.
    assert plain_numbers("١٬٣٠٠ ١٢٫٥ ٥٠٪") == "1,300 12.5 50%"
    assert plain_numbers("１，３００円、１２．５％、－５度") == "1,300 円、12.5%、-5 度"
    assert plain_numbers("有５，１０和2024，共３．") == "有 5，10 和 2024，共 3．"


@pytest.mark.parametrize("source, right, wrong", [
    ("رسوم رسو السفينة هي ١٬٣٠٠ يورو.", ["رسوم رسو السفينة هي 1,300 يورو.", "رسوم رسو السفينة هي ١٣٠٠ يورو."], "رسوم رسو السفينة هي 300 يورو."),
    ("نسبة الخصم على السفينة هي ١٢٫٥٪.", ["نسبة الخصم على السفينة هي 12.5%."], "نسبة الخصم على السفينة هي 5%."),
    ("هزینه پهلوگیری کشتی ۱٬۳۰۰ یورو است.", ["هزینه پهلوگیری کشتی ۱۳۰۰ یورو است."], "هزینه پهلوگیری کشتی ۳۰۰ یورو است."),
    ("船の停泊料はすべて１，３００円です。", ["船の停泊料はすべて1,300円です。"], "船の停泊料はすべて300円です。"),
])
def test_a_number_keeps_its_value_with_the_signs_of_another_script(source, right, wrong):
    for answer in [source, *right, wrong]:
        assert supported(answer, source, source) == (answer != wrong), answer
        if "1300" in plain_numbers(answer):
            continue  # The contract wants the number as the source writes it, in English too.
        result = EvidenceContract(min_coverage=0.7).verify_answer(answer, [chunk(source)])
        assert result.verified_claims and result.coverage_ratio == (answer != wrong), answer
    assert words_and_values("费用v2.1版，2024-05-01起50%", "./%-", "%") >= {"费用", "v2.1", "2024-05-01", "50%"}


def test_english_words_and_values_are_the_same_as_before():
    text = "What's AutoRAG v2.1? It costs $1,300.50 (50%) from 2024-05-01, see foo-bar and A/B, up to 5%-10%."
    old = {t for t in re.findall(r"\b[a-z0-9]+(?:[./%-][a-z0-9]+)*%?", text.lower()) if len(t) > 2 or any(c.isdigit() for c in t)}
    assert words_and_values(text, "./%-", "%") == old


def test_what_counts_as_another_alphabet_and_as_a_word():
    assert is_other_alphabet("Плата за IPv6")
    assert not is_other_alphabet("Phí neo đậu là 130 euro") and not is_other_alphabet("Größe") and not is_other_alphabet("130 [1]")
    assert count_words("船舶停泊费为欧元") == 4
    assert count_words("The fee is 130 euros") == 5


@pytest.mark.parametrize("text", ["停" * 200_000, "。" * 200_000, "٣" * 200_000, "а.б-" * 50_000, "停1" * 100_000, "“。”" * 60_000,
                                  ". [1]" * 40_000, "[1] a. " * 30_000, ". " + " " * 200_000 + "x", ". (Doc: " * 25_000, "- " * 100_000 + ". [1] a"])
def test_a_long_text_is_judged_quickly(text):
    started = time.perf_counter()
    words_and_values(text, "./%-", "%")
    plain_numbers(text)
    sentence_parts(text)
    sentence_parts(text, lines=True)
    is_other_alphabet(text)
    assert time.perf_counter() - started < 3
