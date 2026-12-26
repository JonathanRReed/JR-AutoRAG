"""The checks of an answer knew only the letters a to z. A right answer in Arabic or Chinese was called unsupported."""

import asyncio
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
from app.core.words import SENTENCE_BREAK, count_words, is_other_alphabet, plain_numbers, words_and_values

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


def test_sentences_end_without_a_space_and_keep_their_citation():
    def cut(text: str) -> list[str]:
        return re.split(SENTENCE_BREAK, text)

    assert cut("港口开放。停泊费为130欧元。[1]图书馆闭馆！") == ["港口开放。", "停泊费为130欧元。[1]", "图书馆闭馆！", ""]
    assert cut("他说：「关门了。」然后走了。") == ["他说：「关门了。」", "然后走了。", ""]
    assert cut("كم الرسوم؟ مئة يورو. نعم.") == ["كم الرسوم؟", "مئة يورو.", "نعم."]
    assert cut("It costs 1.5 euros. Yes! [1] See v2.0.") == re.split(r"(?<=[.!?])\s+", "It costs 1.5 euros. Yes! [1] See v2.0.")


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


@pytest.mark.parametrize("text", ["停" * 200_000, "。" * 200_000, "٣" * 200_000, "а.б-" * 50_000, "停1" * 100_000, "“。”" * 60_000])
def test_a_long_text_is_judged_quickly(text):
    started = time.perf_counter()
    words_and_values(text, "./%-", "%")
    plain_numbers(text)
    re.split(SENTENCE_BREAK, text)
    is_other_alphabet(text)
    assert time.perf_counter() - started < 3
