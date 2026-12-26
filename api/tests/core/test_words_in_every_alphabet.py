"""Keyword search knew only the letters a to z. A text in Russian or Chinese had no word it could find."""

import asyncio
import re
import time

import pytest

from app.core.documents import DocumentStore
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.words import words

FEES = {  # a text about a fee, and a question that shares words with it, typed without accents or vowel signs
    "Russian": ("Порт открывается в шесть. Плата за стоянку ёлок составляет 130 евро.", "Какая плата за стоянку елок?"),
    "Greek": ("Το λιμάνι ανοίγει στις έξι. Το τέλος στάθμευσης είναι 130 ευρώ.", "Ποιο ειναι το τελος σταθμευσης;"),
    "Spanish": ("El puerto abre a las seis. La tarifa de atraque está en la página.", "tarifa de atraque pagina"),
    "Vietnamese": ("Cảng mở cửa lúc sáu giờ. Phí neo đậu là 130 euro.", "phi neo đau la bao nhieu"),
    "Arabic": ("يفتح الميناء في السادسة. رُسوم الرَّسو هي 130 يورو.", "كم رسوم الرسو؟"),
    "Hindi": ("बंदरगाह छह बजे खुलता है। लंगर शुल्क 130 यूरो है।", "लंगर शुल्क कितना है?"),
    "Chinese": ("港口六点开放。停泊费为一百三十欧元。", "停泊费是多少？"),
    "Japanese": ("港は六時に開きます。停泊料は百三十ユーロです。", "停泊料はいくらですか"),
    "Korean": ("항구는 여섯 시에 엽니다. 정박료는 130유로입니다.", "정박료가 얼마입니까?"),
    "Thai": ("ท่าเรือเปิดหกโมง ค่าจอดเรือ 130 ยูโร", "ค่าจอดเรือเท่าไร"),
}


@pytest.mark.parametrize("language", FEES)
def test_a_question_finds_its_text_by_words_only(tmp_path, language):
    store = DocumentStore(tmp_path / "documents.db")
    ids = {name: store.add(title=str(number), text=text).id for number, (name, (text, _)) in enumerate(FEES.items())}
    engine = HybridRetrievalEngine(store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None)
    engine.build()

    found = asyncio.run(engine.query(FEES[language][1], top_k=3))

    assert found[0].source_document_id == ids[language]


@pytest.mark.parametrize("others", [0, 1, 2])
@pytest.mark.parametrize("language", FEES)
def test_the_first_files_of_a_new_library_are_found_in_every_language(tmp_path, language, others):
    text, question = FEES[language]
    store = DocumentStore(tmp_path / "documents.db")
    wanted = store.add(title="1", text=text).id
    for number in range(others):
        store.add(title=str(number + 2), text=f"Refund {number} needs a signed request to the finance team.")
    engine = HybridRetrievalEngine(store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None)
    engine.build()

    assert [hit.source_document_id for hit in asyncio.run(engine.query(question, top_k=3))] == [wanted]
    # Nothing is made up from small words: no passage says anything about this.
    assert asyncio.run(engine.query("Is it so?", top_k=3)) == [] == asyncio.run(engine.query("天气", top_k=3))


def test_the_words_of_a_plain_english_text_are_the_same_as_before():
    text = "What's AutoRAG? It costs $1,300.50 in the U.S., see foo_bar-2 (A4)."
    assert words(text) == re.findall(r"[a-z0-9]+", text.lower())


def test_words_keep_their_vowel_signs_and_lose_their_accents():
    assert words("Größe, naïve ＡＢＣ") == ["grosse", "naive", "abc"]
    assert words("बंदरगाह खुला") == ["बंदरगाह", "खुला"]
    assert words("A4纸") == ["a4", "纸"]


def test_signs_that_hold_letters_stand_apart_from_the_word_beside_them():
    assert words("Zentrix™ deposit¹ №5 20℃ 2½") == ["zentrix", "tm", "deposit", "1", "no", "5", "20", "c", "2", "1", "2"]
    assert words("בית־ספר") == ["בית", "ספר"]
    assert words("47ª 38ºC XIXᵉ don\u02bct") == ["47", "a", "38", "o", "c", "xix", "e", "don", "t"]


def test_a_word_with_a_soft_hyphen_is_found_whole_and_in_parts():
    assert words("Ver\u00adtrag, non\u00adcompliance") == ["vertrag", "ver", "trag", "noncompliance", "non", "compliance"]
    assert words("ver\u00ad\u00adtrag") == ["vertrag", "ver", "trag"]


@pytest.mark.parametrize("word", ["अनु\u00adबंध", "U\u0308ber\u00adpru\u0308fung", "שָׁ\u00adלוֹם", "کتاب\u200cهای\u00adما"])
def test_a_word_with_a_soft_hyphen_and_signs_on_its_letters_is_found_whole(word):
    assert words(word)[0] == words(word.replace("\u00ad", ""))[0]


@pytest.mark.parametrize("ending", ["", " a\u00adb"])
@pytest.mark.parametrize("letter", ["ж", "合"])
def test_a_long_text_without_spaces_is_cut_quickly(letter, ending):
    started = time.perf_counter()
    words(letter * 200_000 + ending)
    assert time.perf_counter() - started < 5


def test_a_word_beside_an_emoji_is_found():
    assert words("⚠️Asbestos ☎️5550199 ©️2024 1️⃣ Step") == ["asbestos", "5550199", "2024", "1", "step"]


def test_what_cannot_be_seen_or_is_written_in_other_digits_makes_no_other_word():
    assert words("\u0915\u094d\u200d\u0937") == words("\u0915\u094d\u0937")
    assert words("١٣٠ १३०") == ["130", "130"]
