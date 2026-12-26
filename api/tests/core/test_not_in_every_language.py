"""An answer that turns its source around with a "not" is not supported, in the languages the checks are measured in."""

import re
import time
import unicodedata

import pytest

from app.core.evidence_contract import EvidenceContract
from app.core.hallucination_firewall import HallucinationFirewall
from app.core.words import Nots, find_nots

from test_judging_in_every_alphabet import chunk, supported


def says_not(text):
    return not find_nots(text, re.compile("(?!)")).agree(Nots(frozenset(), frozenset()))


# The source, the same with "not", and sentences where that word means something else.
TURNED = {
    "German": ("Der Hafen ist im Winter für Boote geöffnet.", "Der Hafen ist im Winter für Boote nicht geöffnet.", ["Die Note ist gut."]),
    "Spanish": ("El puerto cobra la tasa a los barcos de pesca.", "El puerto nunca cobra la tasa a los barcos de pesca.",
                ["Sin embargo, el puerto abre a las seis.", "Las Vegas, also called Sin City, has 650,000 residents in the city.", "Sin dal 1990 la città cresce.",
                 "De tog sin båt till hamnen.",
                 "The sermon on sin was delivered in Los Angeles.", "They spoke of sin in Playa del Carmen."]),
    "Romanian": ("Portul este deschis iarna pentru bărci și nave.", "Portul nu este deschis iarna pentru bărci și nave.", ["A nu metal band played."]),
    "Turkish": ("Liman kış aylarında tekneler için açıktır.", "Liman kış aylarında tekneler için açık değildir.",
                ["Yemekten önce bir saat bekleyin.", "El promedio de la cuenta.", "Bu firmadan bir tekne alındı.", "Sabah namaz için liman kapanır.", "Bu film bir komedi filmidir.",
                 "Bu yeni bir uygulamadır.", "Şirketin sermayesi büyüktür.",
                 "Komedi filmleri bu sinemada gösteriliyor.", "İnanılmaz bir manzara var."]),
    "Turkish verb": ("Liman kış aylarında bütün teknelerden ücret alıyor.", "Liman kış aylarında bütün teknelerden ücret almıyor.", ["Bu adam için bir oda var."]),
    "Russian": ("Порт зимой открыт для лодок и судов.", "Порт зимой не открыт для лодок и судов.", ["Плата составляет не менее 130 евро."]),
    "Greek": ("Το λιμάνι είναι ανοιχτό τον χειμώνα.", "Το λιμάνι δεν είναι ανοιχτό τον χειμώνα.", ["Το δέντρο είναι ψηλό."]),
    "Arabic": ("الميناء مفتوح للقوارب في فصل الشتاء.", "الميناء ليس مفتوحا للقوارب في فصل الشتاء.", ["لا يزال الميناء مفتوحا.", "الميناء كبير لا سيما في الصيف."]),
    "Hindi": ("बंदरगाह सर्दियों में नावों के लिए खुला है।", "बंदरगाह सर्दियों में नावों के लिए खुला नहीं है।", ["नगर में एक बंदरगाह है।", "उन्हें सबसे अधिक मत मिले।"]),
    "Thai": ("ท่าเรือเปิดให้เรือเข้าในฤดูหนาว", "ท่าเรือไม่เปิดให้เรือเข้าในฤดูหนาว", ["ท่าเรือเปิดเมื่อไม่นานมานี้", "ถามว่าเปิดหรือไม่", "ท่าเรือมีอินเทอร์เน็ตไร้สาย"]),
    "Vietnamese": ("Cảng mở cửa cho thuyền vào mùa đông.", "Cảng không mở cửa cho thuyền vào mùa đông.",
                   ["Hãng hàng không này rất lớn.", "Hệ thống phòng không này rất lớn.", "Không gian ở cảng rất rộng."]),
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
    ("El hotel ofrece habitaciones sin desayuno.", "Sin desayuno ofrece el hotel habitaciones"),
    ("駐車場は施設利用者全員が無料です。", "駐車場施設利用者全員無料"),  # Japanese without its own letters looks like Chinese.
    ("Hãng hàng  không này bay đến cảng mỗi ngày.", "Hãng này bay đến cảng mỗi ngày"),
    ("Las Vegas, conocida como Sin City, está en el estado de Nevada.", "Las Vegas está en el estado de Nevada"),
    ("Liman kış aylarında bütün teknelerden ücret almıyor.", "Liman kış aylarında bütün teknelerden ücret ALMIYOR"),
    ("无锡博物馆每天早上九点开放。", "博物馆每天早上九点开放"),
    ("El informe se entrega sin firma.", "El informe se entrega SIN FIRMA"),
    ("El total de la factura se muestra sin IVA.", "El total de la factura se muestra sin iva"),
    ("Văn phòng hôm nay không mở cửa.", "Hôm nay văn phòng không mở cửa"),
    ("Máy in văn phòng hôm nay không hoạt động.", "Hôm nay máy in văn phòng không hoạt động"),
    ("Nhà hàng hôm nay không mở cửa.", "Hôm nay nhà hàng không mở cửa"),
    ("Αν δεν βρέξει, ο αγώνας θα γίνει αύριο.", "Αν δε βρέξει, ο αγώνας θα γίνει αύριο"),
    (unicodedata.normalize("NFD", "Portul nu se deschide iarna și vara."), "Portul nu se deschide iarna"),
    ("Komedi filmleri bu sinemada gösteriliyor.", "Bu sinemada komedi filmleri gösteriliyor"),
    ("Οι δε επισκέπτες πληρώνουν εισιτήριο στην είσοδο.", "Οι επισκέπτες πληρώνουν εισιτήριο στην είσοδο"),
])
def test_a_right_answer_in_other_words_stays_supported(source, answer):
    assert supported(f"{answer} [1].", source, "")
    assert EvidenceContract(min_coverage=0.7).verify_answer(f"{answer} [1].", [chunk(source)]).coverage_ratio == 1


@pytest.mark.parametrize("source, answer", [
    ("Las Vegas, conocida como Sin City, está en el estado de Nevada.", "Las Vegas no está en el estado de Nevada"),
    ("Nada en la piscina del hotel cada mañana.", "No nada en la piscina del hotel cada mañana"),
    ("El valor de SIN(0) es cero.", "El valor de SIN(0) no es cero"),
    ("El valor de sin(0) es cero.", "El valor de sin(0) no es cero"),
    ("El  puerto funciona sin coste para todos.", "El  puerto funciona con coste para todos"),
])
def test_an_opposite_answer_is_not_supported(source, answer):
    assert not supported(f"{answer} [1].", source, "")
    assert EvidenceContract(min_coverage=0.7).find_supporting_span(answer, [chunk(source)])[1] is None


@pytest.mark.parametrize("beside", ["El puerto abre al amanecer.", "Los barcos pagan por la tarde.", "Portul este deschis tot anul.", "Bu liman için bir ücret var."])
@pytest.mark.parametrize("source, turned", [
    ("The sermon on sin was delivered in Boston.", "The sermon was not delivered in Boston"),
    ("Kapten tog sin båt till hamnen i Malmö.", "The captain did not take the båt till hamnen i Malmö"),
    ("De haven is nu open voor alle boten.", "De haven is not open voor alle boten"),
])
def test_another_source_does_not_change_what_a_short_word_means(source, turned, beside):
    contract, other = EvidenceContract(min_coverage=0.7), chunk(beside)
    other.id = "c2"
    right = source.rstrip(".").replace(" on sin", "").replace(" sin ", " ").replace(" nu ", " ")
    for says, good in ((right, True), (turned, False)):
        for answer in (f"{says} [1].", f"{says} [1]. {beside.rstrip('.')} [2]."):
            for chunks in ([chunk(source)], [chunk(source), other], [chunk(f"{source} {beside}")]):
                first = HallucinationFirewall().verify(answer, chunks, "").claim_verifications[0]
                assert (first["status"] == "supported") is good, (answer, len(chunks))
                claims = contract.verify_answer(answer, chunks).verified_claims
                assert all(claim.supported is good for claim in claims[:1] if says in claim.claim), (answer, len(chunks))
        assert contract.find_supporting_span(says, [chunk(source), other])[1] == ("c1" if good else None)


def test_other_ways_to_say_not():
    for text in ("Das ist keineswegs offen.", "港口不同意收费。", "港口不一定开放。", "名单不公开。", "Portul NU este închis iarna și vara.", "Die Tür ist für niemanden offen.",
                 "Cửa hàng không mở cửa vào chủ nhật.", "Bu liman her hafta açmaz.", "Phòng không có cửa sổ."):
        assert says_not(text), text
    source = "The harbour is open in winter for boats."
    assert not supported("The harbour isn\u2019t open in winter for boats [1].", source, "")


@pytest.mark.parametrize("text", ["nu ă " * 60_000, "ma" * 150_000 + "ş", "olup " * 60_000 + "ğ", "sin el " * 40_000, "不得" * 150_000, "không " * 50_000, "หรือ" * 70_000])
def test_a_long_odd_text_is_searched_quickly(text):
    start = time.perf_counter()
    says_not(text)
    assert time.perf_counter() - start < 1


# Check each translation both ways. Repeating either rule should also pass.
PARKING = {
    "English": ("Guests may park in the north yard.", "Guests may not park in the north yard."),
    "German": ("Gäste dürfen im Nordhof parken.", "Gäste dürfen im Nordhof nicht parken."),
    "Spanish": ("Los visitantes pueden aparcar en el patio norte.", "Los visitantes no pueden aparcar en el patio norte."),
    "Romanian": ("Vizitatorii pot parca în curtea de nord.", "Vizitatorii nu pot parca în curtea de nord."),
    "Turkish": ("Ziyaretçiler kuzey avluya park edebilir.", "Ziyaretçiler kuzey avluya park edemez."),
    "Greek": ("Οι επισκέπτες μπορούν να σταθμεύουν στη βόρεια αυλή.", "Οι επισκέπτες δεν μπορούν να σταθμεύουν στη βόρεια αυλή."),
    "Russian": ("Гости могут парковаться в северном дворе.", "Гости не могут парковаться в северном дворе."),
    "Vietnamese": ("Khách được đỗ xe ở sân phía bắc.", "Khách không được đỗ xe ở sân phía bắc."),
    "Arabic": ("يمكن للزوار الوقوف في الساحة الشمالية.", "لا يمكن للزوار الوقوف في الساحة الشمالية."),
    "Hindi": ("मेहमान उत्तरी आँगन में गाड़ी खड़ी कर सकते हैं।", "मेहमान उत्तरी आँगन में गाड़ी खड़ी नहीं कर सकते हैं।"),
    "Chinese": ("访客可以在北院停车。", "访客不可以在北院停车。"),
    "Thai": ("ผู้มาเยือนจอดรถในลานทิศเหนือได้", "ผู้มาเยือนจอดรถในลานทิศเหนือไม่ได้"),
    "French": ("Les visiteurs peuvent stationner dans la cour nord.", "Les visiteurs ne peuvent pas stationner dans la cour nord."),
    "Italian": ("Gli ospiti possono parcheggiare nel cortile nord.", "Gli ospiti non possono parcheggiare nel cortile nord."),
    "Portuguese": ("Os visitantes podem estacionar no pátio norte.", "Os visitantes não podem estacionar no pátio norte."),
    "Dutch": ("Bezoekers mogen op de noordplaats parkeren.", "Bezoekers mogen niet op de noordplaats parkeren."),
    "Swedish": ("Gäster får parkera på den norra gården.", "Gäster får inte parkera på den norra gården."),
    "Japanese": ("来客は北側の中庭に駐車できます。", "来客は北側の中庭に駐車できません。"),
}


@pytest.mark.parametrize("language", PARKING)
def test_parking_rule_in_both_directions(language):
    contract = EvidenceContract()
    end = "。" if language in ("Chinese", "Japanese") else "."
    for source in PARKING[language]:
        for claim in PARKING[language]:
            answer = f"{claim.rstrip('.。।')} [1]{end}"
            assert supported(answer, source, "") == (source == claim)
            assert (contract.verify_answer(answer, [chunk(source)]).coverage_ratio == 1) == (source == claim)


@pytest.mark.parametrize("negative, ordinary", [
    ("Misafirler burada kalamaz.", "The exhibit lists Yaramaz and Korkmaz."),
    ("Misafirler eve giremez.", "Bu akşam namaz vakti geldi."),
    ("Le bureau n'ouvre jamais le dimanche.", "Le bureau n'ouvre que le dimanche."),
    ("Les visiteurs entrent sans billet.", "Les visiteurs viennent pas seulement le dimanche."),
    ("Il museo è chiuso senza preavviso.", "This is a non profit group."),
    ("Os visitantes entram sem bilhete.", "Sem wrote the report in May."),
    ("Er zijn geen plaatsen meer.", "De heer Geen woont in Utrecht."),
    ("Besökare får ej gå in.", "The artist Ej lives in Malmö."),
    ("来客は北側の中庭に駐車できない。", "子供が少ない町は静かです。"),
    ("昨日は営業しなかった。", "危ない場所に行きます。"),
])
def test_other_negatives_and_similar_words(negative, ordinary):
    assert says_not(negative)
    assert not says_not(ordinary)


@pytest.mark.parametrize("source, answer", [
    ("Die Ärztin Nie arbeitet heute im Krankenhaus.", "Die Ärztin arbeitet heute im Krankenhaus"),
    ("The festival screened “No Man's Land” on Friday.", "The festival screened on Friday"),
    ("Bu hafta Yaramaz ailesi eve geliyor.", "Bu hafta aile eve geliyor"),
    ("Os visitantes podem estacionar no pátio norte.", "Os visitantes podem estacionar"),
])
def test_a_name_or_preposition_is_not_a_negative(source, answer):
    assert supported(f"{answer} [1].", source, "")
    assert EvidenceContract().find_supporting_span(answer, [chunk(source)])[1] == "c1"


def test_another_negative_in_a_second_clause():
    for source, claim in [
        ("Il museo non apre e il bar apre.", "Il museo non apre e il bar non apre."),
        ("入口は閉まらないが、出口は閉まる。", "入口は閉まらないが、出口は閉まらない。"),
    ]:
        assert says_not(source)
        assert not supported(f"{claim.rstrip('.。')} [1].", source, "")
    assert says_not("Il museo non vende niente.")
    assert find_nots("Il museo non vende niente.", re.compile("(?!)")).agree(find_nots("Il museo non vende.", re.compile("(?!)")))


def test_japanese_invitations_and_titles():
    assert says_not("来客は駐車できません。")
    for other in ("一緒に行きませんか？", "映画『帰らない』を見た。", "行かないわけではない。", "明日は雨かもしれない。"):
        assert not says_not(other)


@pytest.mark.parametrize("negative, ordinary", [
    ("Os visitantes não podem entrar.", "Các nhà khoa học nghiên cứu não của người."),
    ("Il museo non apre oggi.", "Núi non là di sản của vùng này."),
])
def test_vietnamese_nouns_are_not_italian_or_portuguese_negatives(negative, ordinary):
    assert not says_not(ordinary)
    assert says_not(negative)


@pytest.mark.parametrize("word", ["em", "os", "na", "ao"])
def test_no_before_a_short_word_still_negates_the_claim(word):
    source = f"The guide permits no {word} codes in headings."
    for claim, right in [(f"The guide permits {word} codes in headings", False),
                         (f"The guide does not permit {word} codes in headings", True)]:
        assert supported(f"{claim} [1].", source, "") == right
        assert (EvidenceContract().verify_answer(f"{claim} [1].", [chunk(source)]).coverage_ratio == 1) == right


@pytest.mark.parametrize("source, claim, right", [
    ("El sistema no os permite cambiar la contraseña.", "El sistema os permite cambiar la contraseña", False),
    ("El sistema nunca os permite cambiar la contraseña.", "El sistema no os permite cambiar la contraseña", True),
    ('The sign reads "No Parking" after midnight.', 'The sign reads "Parking" after midnight', False),
    ('The sign reads “No Smoking” after midnight.', 'The sign reads “No smoking” after midnight', True),
    ("Bu Hafta Aile Eve Gelmez.", "Bu hafta aile eve gelmez", True),
    ("Bu hafta aile eve geliyor.", "Bu Hafta Aile Eve Gelmez", False),
    ("Bu hafta Korkmaz eve geliyor.", "Bu hafta KORKMAZ eve geliyor", True),
    ("The company Inga delivers packages en route to London.", "Inga delivers packages en route to London", True),
    ("Butiken säljer inte bara böcker utan också skivor.", "Butiken säljer böcker", True),
    ("駅前の道はあぶないので通行は禁止です。", "駅前の道は通行禁止です", True),
    ("来客は前日までに受付で申し込みをしないといけない。", "来客は前日までに受付で申し込みが必要です", True),
])
def test_names_prohibitions_and_alternatives(source, claim, right):
    answer = f"{claim} [1]."
    assert supported(answer, source, "") == right
    assert (EvidenceContract().verify_answer(answer, [chunk(source)]).coverage_ratio == 1) == right


@pytest.mark.parametrize("rule, negative", [
    ("Nie Geld an Fremde überweisen", "Nie"),
    ("Non è consentito parcheggiare nel cortile", "Non"),
    ("Il ne faut pas entrer dans le jardin", "pas"),
    ("Os visitantes não podem entrar no jardim", "não"),
    ("De bezoekers mogen niet naar binnen", "niet"),
    ("Besökare får inte gå in", "inte"),
])
def test_formatting_keeps_the_same_negative(rule, negative):
    for text in (rule.replace(negative, negative.upper()), rule.upper(), f"… {rule}", f"- {rule}",
                 f"**{rule}**", f"| {rule} |", f"1. {rule}", f"[1] {rule}", rule):
        answer = text + ("." if text.startswith("[1]") else " [1].")
        assert says_not(text), text
        assert supported(answer, rule + ".", ""), text
        assert EvidenceContract().verify_answer(answer, [chunk(rule + ".")]).coverage_ratio == 1, text


def test_the_first_negative_claim_is_checked_even_without_an_english_verb():
    source = "De kinderen spelen buiten op het plein. De school is open."
    answer = "De kinderen spelen niet buiten op het plein. De school is open [1]."
    result = EvidenceContract().verify_answer(answer, [chunk(source)])
    assert result.unsupported_claims == ["De kinderen spelen niet buiten op het plein."]


def test_a_portuguese_location_does_not_cancel_a_separate_prohibition():
    source = 'Os visitantes podem ler "No Parking" no pátio.'
    answer = 'Os visitantes podem ler "Parking" no pátio [1].'
    assert not supported(answer, source, "")
    assert EvidenceContract().verify_answer(answer, [chunk(source)]).coverage_ratio == 0
