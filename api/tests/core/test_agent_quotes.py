"""310 quotes and 80 forms of an answer, on made-up documents. ``verify`` accepts no false one, and says why it refuses a true one."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from agent_index import agent, either, folder, no_network, shelf_agent  # noqa: F401

CASES = json.loads((Path(__file__).parents[1] / "fixtures" / "quote_checks.json").read_text(encoding="utf-8"))


@pytest.fixture
def cite_whole(either, tmp_path):  # noqa: F811
    more = tmp_path / "cases"
    more.mkdir()
    for name, text in CASES["documents"].items():
        (more / f"{name}.txt").write_text(text, encoding="utf-8")
    either.ask("index", paths=[str(more)])
    return {name: either.ask("read", place=f"{name}.txt", tokens=50_000)["citation"] for name in CASES["documents"]}


def test_no_false_quote_is_found(either, cite_whole):  # noqa: F811
    counted, wrong, silent = Counter(), [], []
    for name, kind, true, quote in CASES["quotes"]:
        check = either.ask("verify", citation=cite_whole[name], quote=quote)["checks"][0]
        counted[true, check["found"]] += 1
        if check["found"] and not true:
            wrong.append((kind, quote, check["status"]))
        if true and not check["found"]:
            why = {"ellipsis": "with_gap", "punctuation of the sentence inside": "cut_short"}.get(kind, "not_found")
            shown = check.get("left_out") or re.search(r"^\W|\.\.\.$", quote) if why == "with_gap" else check.get("outside") if why == "cut_short" else "nearest" in check
            if check["status"] != why or not shown:
                silent.append((kind, quote, check["status"]))
    assert wrong == [] and silent == []
    assert counted[False, False] == 199 and counted[True, False] <= 29


def test_no_answer_with_a_false_quote_is_all_found(either, cite_whole):  # noqa: F811
    lease = cite_whole["lease"]
    one = either.ask("find", words="notice period of three months", document="lease.txt")["results"][0]["citation"]
    places = {
        "A": one, "SHORT": one[:-1], "HEAD": one.split("-")[0], "W": lease,
        "B": either.ask("find", words="bear all other costs", document="lease.txt")["results"][0]["citation"],
        "C": either.ask("find", words="within 30 days", document="services.txt")["results"][0]["citation"],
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


def test_what_cite_gives_out_passes_verify(either, cite_whole):  # noqa: F811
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
