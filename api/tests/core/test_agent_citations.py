"""A citation holds for one document and one place, and a quote is checked as a whole."""
from __future__ import annotations

import json
import time

import pytest
from agent_index import agent, either, folder, no_network, shelf_agent  # noqa: F401

from app.agent.contract import FOUND, NOTHING
from app.agent.show import as_text

LEASE = "The tenant pays 900 euros. The Tenant shall pay all costs of repair."


@pytest.fixture
def put(either, tmp_path):  # noqa: F811
    """Add a file, and give the citation of its whole text."""
    def add(name: str, text: str) -> str:
        path = tmp_path / "more" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        either.ask("index", paths=[str(path.parent)])
        return either.ask("read", place=either.id_of(path), start=0, tokens=50_000)["citation"]

    return add


def answered(either, answer):  # noqa: F811
    body = either.ask("verify", answer=answer)
    assert body["exit_code"] == (FOUND if body["all_found"] else NOTHING)
    return body["all_found"], [check["status"] for check in body["checks"]]


@pytest.mark.parametrize("either", ["index"], indirect=True)
@pytest.mark.parametrize("change", ["replace", "delete"])
def test_a_citation_never_moves_to_another_document(either, put, tmp_path, change):  # noqa: F811
    first = put("clientA/lease.txt", LEASE)
    put("clientB/lease copy.txt", LEASE)
    assert either.ask("cite", citation=first)["title"] == "lease.txt"
    if change == "replace":
        put("clientA/lease.txt", "Another text.")
    else:
        either.container.document_store.delete(either.ask("cite", citation=first)["document_id"])
    status = {"replace": "changed_document", "delete": "document_missing"}[change]
    body = either.ask("verify", citation=first, quote="The tenant pays 900 euros")
    check = body["checks"][0]
    assert (body["exit_code"], body["all_found"], check["status"], check["found"]) == (NOTHING, False, status, False)
    assert [one["title"] for one in check["same_text_in"]] == ["lease copy.txt"]
    for command, args in (("cite", {"citation": first}), ("read", {"place": first})):
        body = either.ask(command, **args)
        assert (body["exit_code"], body["error"]["code"]) == (NOTHING, status)
        assert [one["title"] for one in body["error"]["same_text_in"]] == ["lease copy.txt"]


@pytest.mark.parametrize("either", ["index"], indirect=True)
def test_the_same_text_is_only_named_when_the_caller_may_see_it(either, put):  # noqa: F811
    from app.core.document_acl import get_acl_enforcer

    first = put("clientA/lease.txt", LEASE)
    put("clientB/lease copy.txt", LEASE)
    get_acl_enforcer().create_acl_for_document(either.document("lease copy").id, owner="boss", public=False)
    either.container.document_store.delete(either.ask("cite", citation=first)["document_id"])
    _, body = either.raw("verify", user="intern", citation=first, quote="The tenant pays 900 euros")
    assert "lease copy" not in body and "same_text" not in body
    assert "lease copy" in either.raw("verify", user="boss", citation=first, quote="The tenant pays 900 euros")[1]


def test_marks_inside_a_quote_belong_to_it(either, put):  # noqa: F811
    one = put("lease.txt", LEASE)
    assert answered(either, f'"The "Landlord" shall pay all costs of repair" [{one}]')[0] is False
    assert answered(either, f'“The “Landlord” shall pay all costs of repair” [{one}]')[0] is False
    assert answered(either, f'"The Tenant shall pay all costs of repair" [{one}]') == (True, ["exact"])
    two = put("terms.txt", 'The "Buyer" pays the freight.')
    assert answered(either, f'"The "Buyer" pays the freight" [{two}]') == (True, ["exact"])
    assert answered(either, f'The text says "the Buyer pays [{two}].') == (False, ["unclear_quote"])


@pytest.mark.parametrize(("text", "quote"), [
    ("The tenant is unable to terminate this lease.", "able to terminate this lease"),
    ("A deposit of 13 months of rent is due.", "3 months of rent"),
    ("The price is 1,500,000 in total.", "500,000 in total"),
    ("The price is 1,500,000 in total.", "The price is 1,500"),
    ("The price is 1 500 000 in total.", "500 000 in total"),
    ("The fee rises by 12.5% a year.", "The fee rises by 12"),
    ("The fee rises by 12.5% a year.", "The fee rises by 12.5"),
    ("The balance is -500 euros.", "500 euros"),
    ("This is a non-exclusive licence.", "exclusive licence"),
    ("The tenant can't sublet.", "The tenant can"),
])
def test_a_quote_does_not_begin_or_end_inside_a_word_or_a_number(either, put, text, quote):  # noqa: F811
    citation = put("one.txt", text)
    assert either.ask("verify", citation=citation, quote=quote)["checks"][0]["status"] == "cut_short"
    assert either.ask("verify", citation=citation, quote=text)["checks"][0]["status"] == "exact"


def test_every_id_and_every_quote_counts(either, put):  # noqa: F811
    good = put("lease.txt", LEASE)
    quote = '"The tenant pays 900 euros"'
    made_up = "k3fa7q2m9x4t6b8c2d5e-1a4-9c"
    assert answered(either, f"{quote} [{good}]") == (True, ["exact"])
    assert answered(either, f"{quote} [{good}] [{made_up}]")[1][0] == "exact"
    assert answered(either, f"{quote} [{good}] [{made_up}]")[0] is False
    assert answered(either, f"{quote} [{good}]. They pay for repairs as well.\n\nSo it is [{good}].") == (False, ["exact", "no_quote"])
    assert answered(either, f"{quote} [{good}]\n\n\"Without a source\"") == (False, ["exact", "no_citation"])
    many = either.ask("verify", answer=f"{quote} [{good}]\n\n" * 200 + f'"The landlord pays 900 euros" [{good}]')
    assert (many["all_found"], many["exit_code"], len(many["checks"])) == (False, NOTHING, 201)
    assert many["checks"][-1]["status"] == "not_checked" and many["checks"][-1]["quote"] == "The landlord pays 900 euros"


@pytest.mark.parametrize(("answer", "wanted"), [
    ('"a b [{0}]"', [("a b", 0, True)]),
    ('"a b" ({0}, {1}).', [("a b", 0, True), ("a b", 1, True)]),
    ('„a „b“ c“ [{0}]', [("a „b“ c", 0, True)]),
    ('> "a b" [{0}]', [("a b", 0, True)]),
    ('"a b"\n\n[{0}]', [("a b", None, True), (None, 0, True)]),
    ('He said "a b [{0}].', [('"a b', 0, False)]),
    ("'a b' [{0}]", [(None, 0, True), ("'a b'", None, False)]),
    ('"a b"[^1] and *c*\n\n[^1]: {0}', [("a b", 0, True), ("*c*", None, False)]),
    ('"a b" [{0}] and `c`', [("a b", 0, True), ("`c`", None, False)]),
    ('> a b [{0}] c', [("a b", 0, True), ("c", None, False)]),
    ('> a b [{0}]\nc', [("a b", 0, True), ("c", None, False)]),
    ('> a b [{0}]\n- c', [("a b", 0, True)]),
    ('"a b" [{0}] and ″c″', [("a b", 0, True), ("″c″", None, False)]),
])
def test_which_id_belongs_to_which_quote(answer, wanted):
    from app.agent.quotes import pairs_in

    ids = ("k3fa7q2m9x4t6b8c2d5e-1a4-9c", "k3fa7q2m9x4t6b8c2d5e-1a4-9d")
    assert pairs_in(answer.format(*ids)) == [(quote, None if number is None else ids[number], clear) for quote, number, clear in wanted]


def test_an_answer_of_any_shape_is_answered_soon(either):  # noqa: F811
    one = "k3fa7q2m9x4t6b8c2d5e-1a4-9c"
    began = time.monotonic()
    for answer in ('"a ' * 5000 + f"[{one}] " * 1000, f"[{one}]" * 2000 + '"', ">a\n" * 5000 + "1a" * 5000 + "-" * 5000,
                   '"' * 20_000 + "`" * 20_000, f'"a"[^1]\n\n[^1]: "b" [{one}]\n' * 3000):
        assert either.ask("verify", answer=answer).get("all_found") is not True
    assert either.ask("verify", answer='"a" ' * 3000 + f"[{one}]" * 3000)["error"]["code"] == "answer_too_long"
    assert time.monotonic() - began < 15


def test_a_quote_has_to_stand_at_the_cited_place(either):  # noqa: F811
    first = either.ask("find", words="begins in March")["results"][0]
    third = either.ask("find", words="Dogs are allowed")["results"][0]
    body = either.ask("verify", answer=f'"Dogs are allowed in the garden" [{first["citation"]}]')
    check = body["checks"][0]
    assert (body["all_found"], check["status"], check["found"]) == (False, "elsewhere", False)
    assert (first["page"], check["actual"]["page"]) == (1, 3) and third["page"] == 3
    again = either.ask("verify", citation=check["actual"]["citation"], quote="Dogs are allowed in the garden")
    assert again["all_found"]


def test_a_quote_with_an_ellipsis_is_not_found_and_the_left_out_words_are_shown(either, put):  # noqa: F811
    citation = put("one.txt", "The buyer may withdraw within ten days. After that the price is due in full.")

    def status(quote):
        check = either.ask("verify", citation=citation, quote=quote)["checks"][0]
        return check["status"], [gap["text"].strip() for gap in check.get("left_out", [])]

    assert status("The buyer may withdraw … the price is due") == ("with_gap", ["within ten days. After that"])
    assert status("The buyer may withdraw [...] the price is due") == ("with_gap", ["within ten days. After that"])
    shown = as_text(json.loads(either.raw("verify", citation=citation, quote="The buyer may withdraw … the price is due")[1]))
    assert "with gap: " in shown and "Left out: within ten days. After that" in shown
    assert status("the price is due … The buyer may withdraw")[0] == "not_found"
    assert status("The buyer may withdraw … the price is low")[0] == "not_found"
    assert status("The buyer may withdraw the price is due")[0] == "not_found"


@pytest.mark.parametrize(("text", "quote", "kind"), [
    ("Die Ku\u0308ndigung gilt sofort.", "Die Kündigung gilt sofort.", "unicode_form"),
    ("The coil has 40 \u2126 at most.", "The coil has 40 \u03a9 at most.", "unicode_form"),
    ("A width of 3 \u212b is enough.", "A width of 3 Å is enough.", "unicode_form"),
    ("契約は\u304b\u3099必要です。", "契約は\u304c必要です。", "unicode_form"),
    ("The parties’ agreement ends.", "The parties' agreement ends.", "quotation_marks"),
    ("A claim for indem\u00ad\nnification fails.", "A claim for indemnification fails.", "invisible_signs"),
    ("The \ufb01nal o\ufb00er stands.", "The final offer stands.", "letter_forms"),
    ("A non\u2011exclusive right.", "A non-exclusive right.", "hyphens"),
    ("One right\nof way.", "One right of way.", "blanks"),
])
def test_the_same_words_in_other_signs_are_found_and_the_difference_is_named(either, put, text, quote, kind):  # noqa: F811
    citation = put("one.txt", text)
    own = either.ask("read", place=citation)["text"]
    assert either.ask("verify", citation=citation, quote=own)["checks"][0]["status"] == "exact"  # What the tool itself gave out.
    body = either.ask("verify", citation=citation, quote=quote)
    check = body["checks"][0]
    assert body["all_found"] and (check["status"], check["differences"]) == ("same_words", [kind])
    assert check["actual"]["text"] == own
    found = either.ask("find", words=quote)
    assert found["total"] == 1 and found["results"][0]["match"]["text"] == own


def test_find_uses_every_spelling_and_never_says_that_words_are_absent(either, put):  # noqa: F811
    put("one.txt", "The parties’ agreement ends 三月\n末. A claim for indem\u00ad\nnification fails.")
    for words in ("三月末", "indemnification", "parties' agreement"):
        assert either.ask("find", words=words)["total"] == 1, words
    hint = either.ask("find", words="arbitration")["hint"]
    assert "stand in no document" not in hint and "another form" in hint


def test_a_long_quote_on_a_text_that_repeats_itself_is_answered_soon(either, put):  # noqa: F811
    citation = put("long.txt", "the crane stops and the crane goes on and " * 1500)
    began = time.monotonic()
    body = either.ask("verify", citation=citation, quote="the crane stops and the boat goes on and " * 250)
    assert body["all_found"] is False and time.monotonic() - began < 8


def test_the_text_form_shows_the_same_decision(either, put):  # noqa: F811
    citation = put("one.txt", "The parties’ agreement ends.")
    shown = as_text(json.loads(either.raw("verify", citation=citation, quote="The parties' agreement ends")[1]))
    assert "same words (quotation marks): The parties' agreement ends" in shown and "The parties’ agreement ends" in shown
