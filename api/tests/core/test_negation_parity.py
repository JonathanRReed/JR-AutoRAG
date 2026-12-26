"""Main (4b51d13b) verdicts. Each pair gives firewall then contract: Y supported, N rejected, - skipped."""

from itertools import product

import pytest

from app.core.evidence_contract import EvidenceContract
from app.core.hallucination_firewall import HallucinationFirewall

from test_judging_in_every_alphabet import chunk


def verdict(firewall, contract, source, answer, question=""):
    evidence = [chunk(source)]
    result = firewall.verify(answer, evidence, question)
    verified = contract.verify_answer(answer, evidence)
    first = "-" if not result.total_claims else "Y" if result.verified_claims == result.total_claims else "N"
    second = "-" if not verified.verified_claims else "Y" if verified.coverage_ratio == 1 else "N"
    return first + second


@pytest.mark.parametrize("source, answer, expected", [
    ('The sign reads “No Driver’s License Required”.', 'The sign reads “No driver’s license required” [1].', "YY"),
    ('The sign reads “No Driver’s License Required”.', 'The sign reads “Driver’s License Required” [1].', "NN"),
    ('The sign reads "No Visitor\'s Pass Required".', 'The sign reads "No visitor\'s pass required" [1].', "YY"),
    ('The sign reads "No Visitor\'s Pass Required".', 'The sign reads "Visitor\'s Pass Required" [1].', "NN"),
    ('Die Regel lautet: Nie Geld an Fremde überweisen.', 'Die Regel lautet: nie Geld an Fremde überweisen [1].', "YY"),
    ('Die Regel lautet: Nie Geld an Fremde überweisen.', 'Die Regel lautet: Geld an Fremde überweisen [1].', "NN"),
    ('The value is non‑null per request.', 'The value is non-null per request [1].', "YY"),
    ('The value is non‑null per request.', 'The value is not non‑null per request [1].', "NN"),
    ('The flag is `NON‑NULL` per request.', 'The flag is `NON-NULL` per request [1].', "YY"),
    ('The flag is `NON‑NULL` per request.', 'The flag is not `NON‑NULL` per request [1].', "NN"),
    ('The artist Inga works till midnight.', 'Inga works till midnight [1].', "YY"),
    ('The artist Ej works till midnight.', 'Ej works till midnight [1].', "YY"),
    ('The artist Pas lives near La Brea in Los Angeles.', 'Pas lives near La Brea in Los Angeles [1].', "YY"),
    ('Dr Nie works at the hospital.', 'Nie works at the hospital [1].', "YY"),
    ('The directory lists Dr Nie in Berlin.', 'The directory lists Dr NIE in Berlin [1].', "YY"),
    ('Los Angeles hosts the Sin City festival.', 'Los Angeles Hosts The Sin City Festival [1].', "YY"),
    ('Inga arbetar på museet.', 'På museet arbetar Inga [1].', "YY"),
    ('Inga works till midnight.', 'Inga does not work till midnight [1].', "NN"),
    ('Ej works till midnight.', 'Ej does not work till midnight [1].', "NN"),
    ('Pas lives near La Brea in Los Angeles.', 'Pas does not live near La Brea in Los Angeles [1].', "NN"),
    ('LOS ANGELES HOSTS THE SIN CITY FESTIVAL.', 'LOS ANGELES DOES NOT HOST THE SIN CITY FESTIVAL [1].', "NN"),
    ("The festival screened “No Man's Land” on Friday.", "The festival screened No Man's Land on Friday [1].", "YY"),
    ('The policy states: Nie Geld an Fremde überweisen.', 'The policy states: Geld an Fremde überweisen [1].', "NN"),
    ('The fee is ten dollars per non member.', 'The fee is not ten dollars per non member [1].', "NN"),
    ('Bu hafta aile eve gelmez.', 'Bu hafta aile eve GELMEZ [1].', "YY"),
    ('Bu hafta aile eve geliyor.', 'Bu hafta aile eve GELMEZ [1].', "NN"),
    ('Bu hafta Korkmaz eve geliyor.', 'Bu Hafta Korkmaz Eve Geliyor [1].', "YY"),
    ('Bu hafta Korkmaz eve geliyor.', 'BU HAFTA KORKMAZ EVE GELİYOR [1].', "YY"),
    ('Guests do not need tickets.', "No, they don't. Guests do not need tickets [1].", "YY"),
    ('Guests do not need tickets.', '**No, they do not**. Guests do not need tickets [1].', "YY"),
    ('No refunds. Shipping is free.', '1) No refunds. Shipping is free [1].', "YY"),
    ('No refunds after delivery. Shipping is free.', '1) No refunds after delivery. Shipping is free [1].', "NY"),
    ('No refunds after delivery. Shipping is free.', '1. No refunds after delivery. Shipping is free [1].', "YY"),
    ('The bus leaves at noon.', '**Answer to your question**\nThe bus leaves at noon [1].', "YY"),
    ('The bus leaves at noon.', '**Answer to your question**', "--"),
])
def test_rules_names_and_formatting(source, answer, expected):
    firewall = HallucinationFirewall(min_overlap=0.25, min_pass_rate=0.4)
    question = "Do guests need tickets?" if source.startswith("Guests") else ""
    assert verdict(firewall, EvidenceContract(), source, answer, question) == expected


# FLORES-200 dev (CC BY-SA 4.0), deu_Latn and spa_Latn line 910, ita_Latn line 966.
@pytest.mark.parametrize("source", [
    'Vielmehr hat der Regionalcode gar keinen Effekt auf das Raubkopieren. Die Bit-für-Bit-Kopie einer CD läuft sich ohne Probleme auf allen Geräten, auf der sich das Original läuft.',
    'En efecto, los códigos de región no inciden en modo alguno sobre las copias ilícitas. Una réplica idéntica de un disco se reproducirá sin problemas en los mismos dispositivos que el original.',
    "L'intero quartiere è dichiarato patrimonio mondiale dall'UNESCO per il suo valore culturale e storico senza eguali. Inoltre, il suo valore immobiliare è tra i più alti del Paese.",
])
def test_numbered_sentence(source):
    firewall = HallucinationFirewall(min_overlap=0.25, min_pass_rate=0.4)
    assert verdict(firewall, EvidenceContract(), source, "1) " + source[:-1] + " [1].") == "NY"


# 216 hand-built practice sentences, each in the same six forms.
PRACTICE = [
    (("Inga", "Ej", "Pas", "Sam", "Lee", "Morgan"),
     ("works till midnight", "is never available", "does not work", "will be available"),
     ("at the station", "near La Brea", "in Los Angeles")),
    (("Inga", "Anna", "Emma", "Maria", "Lisa", "Peter"),
     ("arbeitet nicht", "arbeitet nie", "arbeitet jeden Tag", "arbeitet heute"),
     ("in der Schule", "in der Stadt", "in der Klinik")),
    (("Ali", "Korkmaz", "Ayşe", "Yılmaz", "Fatma", "Deniz"),
     ("bu hafta", "bu ay", "bu sabah", "bu akşam"),
     ("eve gelir", "eve gelmez", "eve geliyor")),
]


# All six forms have constant verdicts except for the cut, in product order.
CUTS = {
    "Ej": "YY YY YY YY YY YY YY YN YN YY YN YN",
    "Ali": "YY NN YY YN NN YN YY NN YY YY NN YY",
    "Korkmaz": "YY YY YY YN YN YN YY YY YY YY YY YY",
    "Ayşe": "YY NN YY YN NN YN YY NN YY YY NN YY",
    "Yılmaz": "YY YY YY YN YN YN YY YY YY YY YY YY",
    "Fatma": "YY NN YY YN NN YN YY NN YY YY NN YY",
    "Deniz": "YY NN YY YN NN YN YY NN YY YY NN YY",
}


def test_same_decisions_in_six_forms():
    firewall = HallucinationFirewall(min_overlap=0.25, min_pass_rate=0.4)
    contract = EvidenceContract()
    for subjects, verbs, modifiers in PRACTICE:
        for subject in subjects:
            cuts = CUTS.get(subject, "YY " * 12).split()
            for (verb, modifier), saved_cut in zip(product(verbs, modifiers), cuts, strict=True):
                body = f"{subject} {verb} {modifier}"
                words = body.split()
                cut = " ".join(words[:2 * len(words) // 3])
                forms = (body, cut, f"**{body}**", f"- {body}", f"**{body}** [1]. {body}", f"**Answer to your question**\n{body}")
                expected = ("YY", saved_cut, "-Y", "YY", "YY", "YY")
                for text, saved in zip(forms, expected):
                    assert verdict(firewall, contract, body + ".", text + " [1].") == saved, text
