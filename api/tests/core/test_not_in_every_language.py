"""An answer that turns its source around with a "not" is not supported, in the languages the checks are measured in."""

import time

import pytest

from app.core.evidence_contract import EvidenceContract
from app.core.words import says_not

from test_judging_in_every_alphabet import chunk, supported

# The source, the same with "not", and sentences where that word means something else.
TURNED = {
    "German": ("Der Hafen ist im Winter für Boote geöffnet.", "Der Hafen ist im Winter für Boote nicht geöffnet.", ["Die Note ist gut."]),
    "Spanish": ("El puerto cobra la tasa a los barcos de pesca.", "El puerto nunca cobra la tasa a los barcos de pesca.",
                ["Sin embargo, el puerto abre a las seis.", "Las Vegas, also called Sin City, has 650,000 residents in the city.", "Sin dal 1990 la città cresce.",
                 "De tog sin båt till hamnen."]),
    "Romanian": ("Portul este deschis iarna pentru bărci și nave.", "Portul nu este deschis iarna pentru bărci și nave.", ["A nu metal band played."]),
    "Turkish": ("Liman kış aylarında tekneler için açıktır.", "Liman kış aylarında tekneler için açık değildir.",
                ["Yemekten önce bir saat bekleyin.", "El promedio de la cuenta.", "Bu firmadan bir tekne alındı.", "Sabah namaz için liman kapanır.", "Bu film bir komedi filmidir.",
                 "Bu yeni bir uygulamadır.", "Şirketin sermayesi büyüktür."]),
    "Turkish verb": ("Liman kış aylarında bütün teknelerden ücret alıyor.", "Liman kış aylarında bütün teknelerden ücret almıyor.", ["Bu adam için bir oda var."]),
    "Russian": ("Порт зимой открыт для лодок и судов.", "Порт зимой не открыт для лодок и судов.", ["Плата составляет не менее 130 евро."]),
    "Greek": ("Το λιμάνι είναι ανοιχτό τον χειμώνα.", "Το λιμάνι δεν είναι ανοιχτό τον χειμώνα.", ["Το δέντρο είναι ψηλό."]),
    "Arabic": ("الميناء مفتوح للقوارب في فصل الشتاء.", "الميناء ليس مفتوحا للقوارب في فصل الشتاء.", ["لا يزال الميناء مفتوحا.", "الميناء كبير لا سيما في الصيف."]),
    "Hindi": ("बंदरगाह सर्दियों में नावों के लिए खुला है।", "बंदरगाह सर्दियों में नावों के लिए खुला नहीं है।", ["नगर में एक बंदरगाह है।", "उन्हें सबसे अधिक मत मिले।"]),
    "Thai": ("ท่าเรือเปิดให้เรือเข้าในฤดูหนาว", "ท่าเรือไม่เปิดให้เรือเข้าในฤดูหนาว", ["ท่าเรือเปิดเมื่อไม่นานมานี้", "ถามว่าเปิดหรือไม่", "ท่าเรือมีอินเทอร์เน็ตไร้สาย"]),
    "Vietnamese": ("Cảng mở cửa cho thuyền vào mùa đông.", "Cảng không mở cửa cho thuyền vào mùa đông.",
                   ["Hãng hàng không này rất lớn.", "Không gian ở cảng rất rộng."]),
    "Chinese": ("港口冬季对船舶开放。", "港口冬季不对船舶开放。", ["不同的船舶停在港口。", "港口不仅很大。", "无论冬夏都开放。", "两个港口差不多大。", "船用不锈钢制造。", "駐車場は無料です。"]),
}


@pytest.mark.parametrize("language", TURNED)
def test_a_not_that_the_source_does_not_have_is_seen(language):
    source, turned, others = TURNED[language]
    end = "。" if language == "Chinese" else "."
    contract = EvidenceContract(min_coverage=0.7)
    for says, text, right in ((source, source, True), (turned, source, False), (source, turned, False), (turned, turned, True)):
        answer = f"{says.rstrip('.。।')} [1]{end}"
        assert supported(answer, text, "") is right, (says, text)
        assert (contract.verify_answer(answer, [chunk(text)]).coverage_ratio == 1) is right, (says, text)
    assert not any(says_not(other) for other in others)


@pytest.mark.parametrize("source, answer", [
    ("Portul nu este deschis iarna și vara.", "Portul nu este deschis iarna"),  # The answer lost the letter that shows its language.
    ("El hotel ofrece habitaciones sin desayuno y sin cena.", "Hotel ofrece habitaciones sin desayuno"),
    ("The graph of y = sin x has a period of two pi.", "The graph has a period of two pi"),
    ("وقع عُلم الميناء أوّلاً في الصيف الماضي.", "وقع علم الميناء أولا في الصيف الماضي"),  # Vowel signs are often left out.
    ("Οι δε επισκέπτες πληρώνουν εισιτήριο στην είσοδο.", "Οι επισκέπτες πληρώνουν εισιτήριο στην είσοδο"),
])
def test_a_right_answer_in_other_words_stays_supported(source, answer):
    assert supported(f"{answer} [1].", source, "")
    assert EvidenceContract(min_coverage=0.7).verify_answer(f"{answer} [1].", [chunk(source)]).coverage_ratio == 1


def test_other_ways_to_say_not():
    for text in ("Das ist keineswegs offen.", "港口不同意收费。", "港口不一定开放。", "名单不公开。", "Portul NU este închis iarna și vara.", "Die Tür ist für niemanden offen.",
                 "Cửa hàng không mở cửa vào chủ nhật.", "Bu liman her hafta açmaz."):
        assert says_not(text), text
    source = "The harbour is open in winter for boats."
    assert not supported("The harbour isn\u2019t open in winter for boats [1].", source, "")


@pytest.mark.parametrize("text", ["nu ă " * 60_000, "ma" * 150_000 + "ş", "olup " * 60_000 + "ğ", "sin el " * 40_000, "不得" * 150_000, "không " * 50_000, "หรือ" * 70_000])
def test_a_long_odd_text_is_searched_quickly(text):
    start = time.perf_counter()
    says_not(text)
    assert time.perf_counter() - start < 1
