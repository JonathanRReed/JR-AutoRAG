"""310 quotes and 80 forms of an answer, on made-up documents. ``verify`` accepts no false one, and says why it refuses a true one."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from agent_index import agent, folder, mistyped, no_network, shelf_agent  # noqa: F401
from scanned_files import reader, write_scan  # noqa: F401
from test_pdf_pages import pdf
from test_scan_reader import TEXT, tesseract  # noqa: F401

from app.agent.contract import FROM_PICTURE

CASES = json.loads((Path(__file__).parents[1] / "fixtures" / "quote_checks.json").read_text(encoding="utf-8"))


@pytest.fixture(params=["index", "shelf", "scans"])
def either(request):
    """The index of the app, the same on shelves, and shelves with a scanned copy of the documents."""
    one = request.getfixturevalue("agent" if request.param == "index" else "shelf_agent")
    one.ending = ".pdf" if request.param == "scans" else ".txt"
    if request.param == "scans":
        request.getfixturevalue("reader")
        add = one.add
        one.add = lambda root: add(root, scans="quick")
    return one


@pytest.fixture
def cite_whole(either, tmp_path):
    more = tmp_path / "cases"
    more.mkdir()
    for name, text in CASES["documents"].items():
        path = more / f"{name}{either.ending}"
        write_scan(path, text) if either.ending == ".pdf" else path.write_text(text, encoding="utf-8")
    either.ask("index", paths=[str(more)])
    return {name: either.ask("read", place=f"{name}{either.ending}", tokens=50_000)["citation"] for name in CASES["documents"]}


def test_no_false_quote_is_found(either, cite_whole):
    counted, wrong, silent = Counter(), [], []
    for name, kind, true, quote in CASES["quotes"]:
        check = either.ask("verify", citation=cite_whole[name], quote=quote)["checks"][0]
        counted[true, check["found"]] += 1
        assert check["found"] == (check["status"] in ((FROM_PICTURE,) if either.ending == ".pdf" else ("exact", "same_words"))), quote
        if check["found"] and not true:
            wrong.append((kind, quote, check["status"]))
        if true and not check["found"]:
            why = {"ellipsis": "with_gap", "punctuation of the sentence inside": "cut_short"}.get(kind, "not_found")
            shown = check.get("left_out") or re.search(r"^\W|\.\.\.$", quote) if why == "with_gap" else check.get("outside") if why == "cut_short" else "nearest" in check
            if check["status"] != why or not shown:
                silent.append((kind, quote, check["status"]))
    assert wrong == [] and silent == []
    assert counted[False, False] == 199 and counted[True, False] <= 29


def test_no_answer_with_a_false_quote_is_all_found(either, cite_whole):
    lease = cite_whole["lease"]
    one = either.ask("find", words="notice period of three months", document=f"lease{either.ending}")["results"][0]["citation"]
    places = {
        "A": one, "TYPO": mistyped(one), "HEAD": one.split("-")[0], "W": lease,
        "B": either.ask("find", words="bear all other costs", document=f"lease{either.ending}")["results"][0]["citation"],
        "C": either.ask("find", words="within 30 days", document=f"services{either.ending}")["results"][0]["citation"],
        "FOOTNOTE": either.ask("cite", citation=one, style="footnote")["line"],
        "LONG FOOTNOTE": either.ask("cite", citation=lease, style="footnote")["line"],
        "MARKDOWN": either.ask("cite", citation=one, style="markdown")["line"],
    }
    wrong, refused = [], []
    for name, true, answer in CASES["answers"]:
        body = either.ask("verify", answer=re.sub(r"<([A-Z ]+)>", lambda found: places[found[1]], answer))
        if body.get("all_found") and not true:
            wrong.append(name)
        elif true and not body.get("all_found"):
            refused.append(name)
            assert any(not check["found"] for check in body["checks"]), name  # Never without a word about it.
    assert wrong == [] and len(refused) <= 19, refused
    assert not {"footnote md", "footnote md with name", "footnote from cite", "long footnote from cite", "markdown link from cite"} & set(refused)


def test_what_cite_gives_out_passes_verify(either, cite_whole):
    found = [hit for words in ("Tenant", "euros", "the") for hit in either.ask("find", words=words, results=40, tokens=20_000)["results"]]
    assert len(found) > 30
    for hit in found:
        quote = " ".join(hit["quote"].split())
        lines = {style: either.ask("cite", citation=hit["citation"], style=style)["line"] for style in ("plain", "markdown", "footnote")}
        assert either.ask("verify", answer=lines["footnote"])["all_found"], lines["footnote"]
        if not re.search("[\"“”„]", quote) and either.ask("verify", citation=hit["citation"], quote=quote)["all_found"]:
            for style in ("plain", "markdown"):
                assert either.ask("verify", answer=f'"{quote}" {lines[style]}')["all_found"], lines[style]
                assert either.ask("verify", answer=f'It says "{quote}".[^1]\n\n[^1]: {lines[style]}')["all_found"], lines[style]


def test_the_app_does_not_call_a_quote_from_a_scan_exact(agent, tesseract, tmp_path):  # noqa: F811
    folder = tmp_path / "scans"  # noqa: F811
    folder.mkdir()
    (folder / "old lease.pdf").write_bytes(pdf(("typed", "The harbour office opens at nine every day. " * 12), ("scan", "The reader sees something else")))
    agent.ask("index", paths=[str(folder)])
    quote = " ".join(TEXT.split()[:4])
    hit = agent.ask("find", words=quote, document="old lease.pdf")["results"][0]
    assert (hit["page"], hit["scanned"]) == (2, True)
    assert agent.ask("verify", citation=hit["citation"], quote=quote)["checks"][0]["status"] == FROM_PICTURE
    typed = agent.ask("find", words="opens at nine", document="old lease.pdf")["results"][0]
    assert agent.ask("verify", citation=typed["citation"], quote="opens at nine")["checks"][0]["status"] == "exact"
