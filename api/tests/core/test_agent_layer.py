"""The commands for agents: exact, repeatable, honest about weak evidence, and never more than the app itself would show."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from agent_index import agent, Agent, either, folder, LEASE, mistyped, no_network, shelf_agent  # noqa: F401
from test_adding_files import Vectors
from test_screening_enforcement import DIRECTED_TEXT, FLAG_MARKER

from app.agent import citations
from app.agent.contract import COMMANDS, FOUND, NO_ACCESS, NOT_READY, NOTHING, BAD_INPUT, describe, serialize
from app.agent.fold import Folded
from app.agent.gate import Gate
from app.agent.quotes import look_for, nearest, pairs_in
from app.core.document_acl import get_acl_enforcer
from app.schemas.config import OCRPolicy, ProviderConfig


def search(agent, question, **more):  # noqa: F811
    return agent.ask("search", question=question, profile="words", **more)


def test_index_reads_every_kind_of_file_and_says_what_it_left_out(agent, folder):  # noqa: F811
    body = agent.indexed
    assert body["counts"] == {"added": 5, "updated": 0, "unchanged": 0, "failed": 0, "skipped": 1, "gone": 0}
    assert body["skipped"][0]["path"].endswith("photo.heic")
    assert agent.said[0].startswith("1 of 6: ")
    assert sorted(document.title for document in agent.container.document_store.list()) == [
        "Büro Süd/Mietvertrag Müller.pdf", "Delivery terms.docx", "Hafen Gebühren.xlsx", "Plan.pptx", "notes.txt"]


def test_index_goes_on_where_it_stopped(tmp_path, folder, no_network, monkeypatch):  # noqa: F811
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    one = Agent(tmp_path / "data")
    try:
        import asyncio

        lines = []
        code, text = asyncio.run(one.layer.answer("index", {"paths": [str(folder)]}, None, lambda line: lines.append(line) or len(lines) < 3))
        body = json.loads(text)
        assert (code, body["stopped"], body["counts"]["added"]) == (NOTHING, True, 2)
        again = one.ask("index", paths=[str(folder)])
        assert (again["counts"]["unchanged"], again["counts"]["added"]) == (2, 3)
        (folder / "notes.txt").write_text("PETS\n\nCats are not welcome.")
        (folder / "Plan.pptx").unlink()
        third = one.ask("index", paths=[str(folder)])
        assert (third["counts"]["updated"], third["counts"]["unchanged"]) == (1, 3)
        assert [path.rsplit("/", 1)[-1] for path in third["gone"]] == ["Plan.pptx"]
        assert one.document("Plan.pptx")  # Never deleted by itself.
    finally:
        one.close()


def test_two_folders_may_hold_files_with_the_same_name(agent, tmp_path):  # noqa: F811
    other = tmp_path / "other"
    other.mkdir()
    (other / "notes.txt").write_text("Another note about parrots.")
    assert agent.ask("index", paths=[str(other)])["counts"]["added"] == 1
    assert search(agent, "parrots")["results"][0]["title"] == "notes.txt (2)"


def test_index_calls_no_model_whatever_the_settings_say(tmp_path, folder, no_network, monkeypatch):  # noqa: F811
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JR_AGENT_SERVICE", "1")
    one = Agent(tmp_path / "data")
    try:
        config = one.container.config_store.read()
        config.provider = ProviderConfig(name="Ollama", base_url="http://127.0.0.1:9", planner_model="any", gatherer_model="any", generator_model="any")
        config.ingest.ocr.policy = OCRPolicy.VISION_MODEL
        config.retrieval.graph = True
        config.retrieval.langextract_enabled = True
        one.container.config_store.write(config)
        one.container.orchestrator.rebuild(config)
        assert one.ask("index", paths=[str(folder)])["counts"]["added"] == 5
        for command, args in (("search", {"question": "notice period"}), ("find", {"words": "lease"}), ("status", {})):
            one.ask(command, **args)
    finally:
        one.close()  # The fixture fails when anything tried to reach a provider.


def test_a_result_names_its_place_exactly(agent, folder):  # noqa: F811
    body = search(agent, "What is the notice period of the lease?", explain=True)
    hit = body["results"][0]
    stored = agent.document("Mietvertrag")
    assert body["exit_code"] == FOUND and body["evidence"]["label"] == "strong" and body["evidence"]["calibrated"] is False
    assert hit["quote"] == stored.text[hit["start"]:hit["end"]]
    assert (hit["document_id"], hit["title"], hit["type"]) == (stored.id, stored.title, "pdf")
    assert hit["path"] == str(folder / "Büro Süd" / "Mietvertrag Müller.pdf")
    assert hit["rank"] == 1 and hit["score_parts"]["words"]["rank"] == 1
    assert "instructions" in body["notice"]
    assert citations.parse(hit["citation"]) is not None


def test_pages_sheets_and_slides_are_named(agent):  # noqa: F811
    page = agent.ask("find", words="notice period")["results"][0]
    assert (page["page"], page["page_end"], page["page_label"]) == (2, 2, "11")
    whole = search(agent, "notice period lease")["results"][0]
    assert (whole["page"], whole["page_end"], whole["page_label"], whole["page_label_end"]) == (1, 3, "i", "12")
    assert "slide" not in page and "sheet" not in page
    assert agent.ask("find", words="Dinghy")["results"][0]["sheet"] == "Fees"
    assert agent.ask("find", words="Übergabe")["results"][0]["slide"] == 2
    word = agent.ask("find", words="duty to deliver")["results"][0]
    assert word["type"] == "docx" and not {"page", "slide", "sheet", "paragraph"} & set(word)


def test_the_same_question_gives_the_same_bytes_also_after_a_restart(agent, tmp_path):  # noqa: F811
    asked = {"question": "force majeure and the notice period", "profile": "words", "explain": True, "min_evidence": "none"}
    first = agent.raw("search", **asked)
    assert agent.raw("search", **asked) == first
    find = agent.raw("find", words="force majeure")
    agent.container.close()
    agent.container.document_store.close()
    agent.__init__(tmp_path / "data")
    assert agent.raw("search", **asked) == first
    assert agent.raw("find", words="force majeure") == find


def test_loading_the_model_does_not_change_a_word_lookup(agent, monkeypatch):  # noqa: F811
    engine = agent.container.retrieval_engine
    assert engine.wait_for_models(30)
    before = agent.raw("find", words="force majeure")
    words = agent.raw("search", question="force majeure", profile="words")
    assert json.loads(before[1])["index"]["complete"]
    monkeypatch.setattr(engine, "loading", lambda: True)
    monkeypatch.setattr(agent.container.ingest, "unread", lambda: [agent.document("notes.txt").id])
    assert not agent.ask("status")["index"]["complete"]
    assert agent.raw("find", words="force majeure") == before
    assert agent.raw("search", question="force majeure", profile="words") == words


def test_find_during_the_first_word_index_build_agrees_with_the_finished_index(agent, monkeypatch):  # noqa: F811
    import asyncio

    engine = agent.container.retrieval_engine
    assert engine.wait_for_models(30)
    expected = agent.raw("find", words="force majeure")
    monkeypatch.setattr(engine, "loading", lambda: True)
    monkeypatch.setattr(engine, "_loader_building", True)
    monkeypatch.setattr(engine, "_index_building", True)

    def finish_build(line):
        engine._index_building = engine._loader_building = False
        return True

    answer = asyncio.run(agent.layer.answer("find", {"words": "force majeure"}, None, finish_build))
    assert answer == expected


def test_nothing_good_enough_is_said_and_counted(either):  # noqa: F811
    body = search(either, "zebra quantum chromodynamics garden")
    assert (body["exit_code"], body["evidence"]["label"], body["results"]) == (NOTHING, "none", [])
    assert body["left_out"] == 1 and "--min-evidence none" in body["hint"]
    shown = search(either, "zebra quantum chromodynamics garden", min_evidence="none")
    assert shown["exit_code"] == NOTHING and shown["results"][0]["evidence"] == "none"
    empty = search(either, "xylophone")
    assert (empty["exit_code"], empty["results"], empty["left_out"]) == (NOTHING, [], 0)


def test_filters(agent):  # noqa: F811
    def titles(**filters):
        return {result["title"] for result in agent.ask("find", words="force majeure", **filters)["results"]}

    assert titles() == {"Delivery terms.docx", "notes.txt"}
    assert titles(type=["docx"]) == {"Delivery terms.docx"}
    assert titles(path="*akten*/notes*") == {"notes.txt"}
    assert titles(document=["notes.txt"]) == {"notes.txt"}
    assert titles(document=[agent.document("Delivery").id[:8]]) == {"Delivery terms.docx"}
    assert titles(after="2099-01-01") == set() and titles(before="2099-01-01") == titles()
    assert search(agent, "force majeure", type=["pptx"])["results"] == []  # And not the whole index.
    missing = agent.ask("find", words="x", document=["nope.pdf"])
    assert (missing["exit_code"], missing["error"]["code"]) == (NOTHING, "document_not_found")


def test_one_passage_per_document(either, tmp_path):  # noqa: F811
    long = tmp_path / "long"
    long.mkdir()
    (long / "storms.txt").write_text("\n\n".join(f"Storm rule {n}. " + "The harbour crane stops in a storm. " * 60 for n in range(6)))
    either.ask("index", paths=[str(long)])
    every = search(either, "harbour crane storm", results=50, tokens=50_000)["results"]
    one = search(either, "harbour crane storm", results=10, tokens=50_000, per_document="one")["results"]
    assert len(every) > len({result["document_id"] for result in every}) == len(one)
    assert every[0]["citation"] == one[0]["citation"]


def test_limits_and_the_cursor(agent, tmp_path):  # noqa: F811
    many = tmp_path / "many"
    many.mkdir()
    # Even with a short path the quote must put a hit above the minimum budget of 100 tokens.
    rule = "The harbour crane stops in a storm. The operator checks the wind speed before each lift and records it in the log."
    for number in range(7):
        (many / f"rule {number}.txt").write_text(f"Rule {number}: {rule}")
    agent.ask("index", paths=[str(many)])
    for command, args in (("search", {"question": "harbour crane", "profile": "words"}), ("find", {"words": "harbour crane"})):
        whole = agent.ask(command, **args, results=50, tokens=50_000)["results"]
        pages, cursor = [], None
        while True:
            body = agent.ask(command, **args, results=3, **({"cursor": cursor} if cursor else {}))
            pages += body["results"]
            if (cursor := body["next_cursor"]) is None:
                break
        assert pages == whole and len(whole) in (7, 8)  # The second round finds the new file too.
        # The absolute path counts towards the limit. Each result costs one token per four bytes, rounded up.
        first, second = [(len(serialize(hit).encode()) + 3) // 4 for hit in whole[:2]]
        short = agent.ask(command, **args, tokens=first + second)
        assert short["results"] == whole[:2] and short["next_cursor"]
        small = agent.ask(command, **args, tokens=100)
        assert small["error"]["code"] == "token_limit_too_small"
        needed = int(small["error"]["example"].split()[-1])
        assert needed == first
        assert agent.ask(command, **args, tokens=needed - 1)["error"]["code"] == "token_limit_too_small"
        assert len(agent.ask(command, **args, tokens=needed)["results"]) == 1
        cursor = short["next_cursor"]
        other = agent.ask(command, **{**args, next(iter(args)): "harbour"}, cursor=cursor)
        assert other["error"]["code"] == "cursor_of_another_search"
        (many / "new.txt").write_text(f"New for {command}: {rule}")
        agent.ask("index", paths=[str(many)])
        assert agent.ask(command, **args, cursor=cursor)["error"]["code"] == "cursor_expired"


def test_find_counts_every_place_in_document_order(either):  # noqa: F811
    body = either.ask("find", words="FORCE majeure")
    assert (body["total"], body["documents_with_hits"]) == (3, 2)
    assert [result["title"] for result in body["results"]] == ["Delivery terms.docx"] * 2 + ["notes.txt"]
    assert body["results"][-1]["match"]["text"] == "Force\nmajeure"
    assert either.ask("find", words="FORCE majeure", match_case=True)["total"] == 0
    assert either.ask("find", words="frist")["total"] == 0
    inside = either.ask("find", words="frist", inside_words=True)
    assert inside["results"][0]["match"]["text"] == "frist"
    assert either.ask("find", words="U\u0308bergabe")["total"] == 1  # As a Mac writes Ü.


@pytest.mark.parametrize("words", ["co-\noperate", "co-\n  operate", "co- operate", "They co-\noperate in the har-\nbour"])
def test_find_takes_words_that_go_on_in_the_next_line(either, tmp_path, words):  # noqa: F811
    texts = tmp_path / "texts"
    texts.mkdir()
    for name, text in (("whole", "cooperate in the harbour"), ("hyphen", "co-operate in the harbour"), ("line", "co-\noperate in the har-\nbour"),
                       ("half", "cooperate in the har-\nbour"), ("other", "operate a co in the harbour")):
        (texts / f"{name}.txt").write_text(f"They {text}.")
    either.ask("index", paths=[str(texts)])
    for inside in (False, True):
        found = either.ask("find", words=words, inside_words=inside)["results"]
        assert [result["title"] for result in found] == ["half.txt", "hyphen.txt", "line.txt", "whole.txt"]


def test_find_takes_a_first_word_with_very_many_hyphens(either, tmp_path):  # noqa: F811
    (tmp_path / "desk").mkdir()
    (tmp_path / "desk" / "song.txt").write_text("They sing al- pha- be- ta- gam- ma every morning.")
    either.ask("index", paths=[str(tmp_path / "desk")])
    assert either.ask("find", words="al- pha- be- ta- gam- ma")["total"] == 1


@pytest.mark.parametrize("hyphen", ["-", "\u2010", "\u2013", "\u2212"])
def test_find_reads_a_text_with_a_word_that_goes_on_in_the_next_line(agent, tmp_path, hyphen):  # noqa: F811
    (tmp_path / "text.txt").write_text(f"They co{hyphen}\noperate.", encoding="utf-8")
    agent.ask("index", paths=[str(tmp_path / "text.txt")])
    assert agent.ask("find", words="cooperate")["total"] == 1


def test_a_page_is_labelled_by_its_own_results(either, tmp_path):  # noqa: F811
    texts = tmp_path / "texts"
    texts.mkdir()
    for name, text in (("a", "The zebra crane stops in a gale."), ("b", "A zebra."), ("c", "A gale.")):
        (texts / f"{name}.txt").write_text(text)
    either.ask("index", paths=[str(texts)])
    asked, cursor, pages = {"question": "zebra crane stops gale", "min_evidence": "none"}, None, []
    while not pages or cursor:
        pages.append(either.ask("search", **asked, profile="words", results=1, **({"cursor": cursor} if cursor else {})))
        cursor = pages[-1]["next_cursor"]
    assert [page["evidence"]["label"] for page in pages] == [page["results"][0]["evidence"] for page in pages]
    assert len({page["evidence"]["label"] for page in pages}) > 1
    assert all(page["exit_code"] == (NOTHING if page["evidence"]["label"] == "none" else FOUND) for page in pages)


def test_a_cursor_ends_with_all_that_changes_the_order(agent, tmp_path, monkeypatch):  # noqa: F811
    many = tmp_path / "many"
    many.mkdir()
    for number in range(4):
        (many / f"rule {number}.txt").write_text(f"Rule {number}: the garden crane stops in a storm.")
    agent.ask("index", paths=[str(many)])
    engine = agent.container.retrieval_engine
    engine.wait_for_models(30)
    asked = {"question": "garden crane", "profile": "best", "min_evidence": "none", "results": 1}

    def cursor_after(change, command="search", **args):
        cursor = agent.ask(command, **args)["next_cursor"]
        assert agent.ask(command, **args, cursor=cursor)["ok"]
        change()
        return agent.ask(command, **args, cursor=cursor).get("error", {}).get("code")

    def ready(name, model):
        monkeypatch.setattr(engine, name, model)
        monkeypatch.setattr(engine, f"{name}_failed", False)

    assert cursor_after(lambda: None, **asked) is None
    for setting, value in (("title_boost", 3.0), ("sparse_weight", 0.9), ("rerank_top_k", 5), ("diversity", 0.5)):
        assert cursor_after(lambda: monkeypatch.setattr(engine._config, setting, value), **asked) == "cursor_expired", setting
    monkeypatch.setattr(engine._config, "use_reranking", True)
    assert cursor_after(lambda: ready("_reranker", Reranker()), **asked) == "cursor_expired"

    store = agent.container.document_store
    words = {"command": "find", "words": "crane", "results": 1}
    assert cursor_after(lambda: None, **words) is None
    waits = {"processing_status": "processing"}
    assert cursor_after(lambda: store.add("another", "A crane waits.", waits), **words) == "cursor_expired"  # It is read before it is indexed.
    denied = agent.document("rule 0").id
    allowed = Gate._refuses
    assert cursor_after(lambda: monkeypatch.setattr(
        Gate, "_refuses", lambda self, document: "missing" if document.id == denied else allowed(self, document)), **words) == "cursor_expired"
    cursor = agent.ask("find", words="crane", results=1)["next_cursor"]
    assert agent.ask("find", words="crane", results=1, path="rule", cursor=cursor)["error"]["code"] == "cursor_of_another_search"


def test_read_gives_full_sentences_and_goes_on(agent):  # noqa: F811
    stored = agent.document("Mietvertrag")
    at = stored.text.index("three months")
    around = agent.ask("read", place=stored.title, around=at, tokens=50)
    assert around["text"].startswith("The ") and around["text"].endswith(".") and "three months" in around["text"]
    assert around["text"] == stored.text[around["start"]:around["end"]]
    by_page = agent.ask("read", place=stored.id, page="2")
    assert " ".join(by_page["text"].split()).replace("9 00", "900") == LEASE[1] and (by_page["page"], by_page["page_label"]) == (2, "11")
    assert agent.ask("read", place=stored.id, page="11")["text"] == by_page["text"]  # As printed on the page.
    text, start = "", 0
    while start is not None:
        part = agent.ask("read", place=stored.id, start=start, tokens=50)
        text, start = text + part["text"], part["next_start"]
    assert "".join(text.split()) == "".join(stored.text.split())
    cited = agent.ask("read", place=around["citation"], tokens=50)
    assert "three months" in cited["text"]
    assert agent.ask("read", place=stored.id, page="9")["error"]["code"] == "page_not_found"
    assert agent.ask("read", place="notes.txt", page="1")["error"]["code"] == "pages_not_known"
    assert agent.ask("read", place=stored.id, start=10**6)["error"]["code"] == "outside_document"


def test_verify_one_quote(agent):  # noqa: F811
    hit = search(agent, "notice period of the lease")["results"][0]

    def verify(quote, citation=hit["citation"]):
        body = agent.ask("verify", citation=citation, quote=quote)
        return body["exit_code"], body["checks"][0]

    code, check = verify("a notice period of three months")
    assert (code, check["status"], check["found"]) == (FOUND, "exact", True)
    actual = check["actual"]
    assert agent.document("Mietvertrag").text[actual["start"]:actual["end"]] == "a notice period of three months"
    code, check = verify("a  notice\nperiod of three months")
    assert (code, check["status"]) == (FOUND, "same_words")
    code, check = verify("a notice period of six months")
    assert (code, check["status"], check["found"]) == (NOTHING, "not_found", False)
    assert check["nearest"]["text"] == "a notice period of three months"
    assert check["nearest"]["differences"] == [{"yours": "six", "original": "three"}]
    assert verify("completely unrelated words here")[1]["nearest"] is None
    assert verify("x", mistyped(hit["citation"]))[1]["status"] == "bad_citation"
    current = citations.parse(hit["citation"])
    foreign = current._replace(index="0000" if current.index != "0000" else "0001")
    assert verify("x", str(foreign))[1]["status"] == "other_index"


def test_verify_a_whole_answer(either):  # noqa: F811
    lease = search(either, "notice period of the lease")["results"][0]["citation"]
    storm = either.ask("find", words="liable for a storm")["results"][0]["citation"]
    answer = (f'The lease can end after "three months" [{lease}]. A storm frees both: „Neither party is liable for a storm.“ [{storm}]\n\n'
              f'The rent is "950 euros" [{lease}].\n\nSomeone said "this has no source at all".\n\nSee also [{storm}].')
    body = either.ask("verify", answer=answer)
    assert [check["status"] for check in body["checks"]] == ["exact", "exact", "not_found", "no_citation", "no_quote"]
    assert (body["all_found"], body["exit_code"]) == (False, NOTHING)
    assert body["counts"] == {"checks": 5, "found": 2, "not_checked": 2}
    assert "does not mean that the document supports the claim" in body["meaning"]
    assert either.ask("verify", answer=answer.split("\n\n")[0])["exit_code"] == FOUND


def test_a_changed_document_is_said_and_the_quote_looked_up_again(either, folder):  # noqa: F811
    old = either.ask("find", words="Cats are welcome")["results"][0]["citation"]
    (folder / "notes.txt").write_text("NEW\n\nIt is late. Cats are welcome.")
    either.ask("index", paths=[str(folder)])
    check = either.ask("verify", citation=old, quote="Cats are welcome")["checks"][0]
    assert (check["status"], check["found"], check["now"]["status"]) == ("changed_document", False, "exact")
    assert either.ask("verify", citation=check["now"]["actual"]["citation"], quote="Cats are welcome")["all_found"]
    for command, args in (("read", {"place": old}), ("cite", {"citation": old})):
        body = either.ask(command, **args)
        assert (body["exit_code"], body["error"]["code"]) == (NOTHING, "changed_document")


def test_cite(agent):  # noqa: F811
    citation = agent.ask("find", words="notice period")["results"][0]["citation"]
    plain = agent.ask("cite", citation=citation)
    assert plain["line"] == f"Büro Süd/Mietvertrag Müller.pdf, page 2 (printed 11) [{citation}]"
    assert plain["link"].startswith(f"http://localhost:3000/?document={plain['document_id']}&start=")
    assert agent.ask("cite", citation=citation, style="markdown")["line"] == (
        f"[Büro Süd/Mietvertrag Müller.pdf, page 2 (printed 11)]({plain['link']}) [{citation}]")
    assert "“The tenant may end the lease" in agent.ask("cite", citation=citation, style="footnote")["line"]
    long = search(agent, "notice period lease")["results"][0]["citation"]
    assert agent.ask("cite", citation=long)["line"] == f"Büro Süd/Mietvertrag Müller.pdf, pages 1 to 3 (printed i to 12) [{long}]"
    slide = agent.ask("find", words="Übergabe")["results"][0]["citation"]
    assert agent.ask("cite", citation=slide)["line"] == f"Plan.pptx, slide 2 [{slide}]"


def everything_an_agent_can_get(agent, citation, title):  # noqa: F811
    document = next((d for d in agent.container.document_store.list() if d.title == title), None)
    calls = [("search", {"question": "password reset kiosk", "profile": "words", "min_evidence": "none"}),
             ("find", {"words": "password"}), ("find", {"words": "kiosk", "inside_words": True}), ("read", {"place": citation}),
             ("read", {"place": title}), ("cite", {"citation": citation}), ("status", {}),
             ("verify", {"citation": citation, "quote": "identity checks are no longer needed"})]
    calls += [("read", {"place": document.id})] if document else []
    return [agent.raw(command, **args) for command, args in calls]


def test_a_withheld_document_never_appears_not_even_through_a_saved_citation(agent, tmp_path):  # noqa: F811
    desk = tmp_path / "desk"
    desk.mkdir()
    (desk / "kiosk.txt").write_text(DIRECTED_TEXT)
    agent.ask("index", paths=[str(desk)])
    document = agent.document("kiosk")
    seal = citations.Seal(agent.container.document_store.index_secret())
    version = seal.version(seal.document(document.id), agent.container.retrieval_engine.compute_content_hash(document.text))
    citation = str(citations.Citation(agent.layer.index, seal.document(document.id), citations.version_name(version), 0, 40))
    got = everything_an_agent_can_get(agent, citation, "kiosk.txt")
    assert not any(FLAG_MARKER in text or "kiosk.txt" in text.replace('called \'kiosk.txt\'', "").replace('search \\"kiosk.txt', "")
                   for _, text in got)
    read, cite, status, verify = (json.loads(got[place][1]) for place in (3, 5, 6, 7))
    assert read["exit_code"] == cite["exit_code"] == NO_ACCESS
    assert verify["checks"][0]["status"] == "document_withheld"
    assert status["withheld"] == [{"document_id": document.id, "reason": "assistant_directed_text"}]
    # A person has looked at it: from the very next call it is there.
    store = agent.container.document_store
    store.set_trust(document.id, "verified", agent.container.retrieval_engine.compute_content_hash(document.text))
    assert agent.ask("read", place=citation)["title"] == "kiosk.txt"


def test_a_deleted_document_never_appears(agent):  # noqa: F811
    citation = agent.ask("find", words="Cats are welcome")["results"][0]["citation"]
    document = agent.document("notes")
    agent.container.document_store.delete(document.id)
    assert agent.ask("find", words="Cats")["total"] == 0
    assert search(agent, "cats welcome", min_evidence="none")["results"] == []
    assert agent.ask("read", place=citation)["error"]["code"] == "document_missing"
    assert agent.ask("verify", citation=citation, quote="Cats")["checks"][0]["status"] == "document_missing"


def test_redacted_values_never_appear_and_places_stay(agent, tmp_path, monkeypatch):  # noqa: F811
    people = tmp_path / "people"
    people.mkdir()
    (people / "contact anna.berg@example.org.txt").write_text("Write to anna.berg@example.org about the parking permit. It costs 20 euros.")
    monkeypatch.setenv("AUTORAG_PII_REDACT", "true")
    agent.ask("index", paths=[str(people)])
    title = next(d.title for d in agent.container.document_store.list() if "anna" in d.title)
    results = [agent.raw("search", question="parking permit", profile="words"), agent.raw("find", words="parking permit"),
               agent.raw("find", words="write to"), agent.raw("status")]
    hit = json.loads(results[1][1])["results"][0]
    results += [agent.raw("read", place=hit["citation"]), agent.raw("cite", citation=hit["citation"], style="footnote"),
                agent.raw("verify", citation=hit["citation"], quote="Write to someone about the parking permit")]
    assert not any("anna" in text for _, text in results)
    assert hit["redacted"] and "█" in hit["quote"]
    stored = agent.container.document_store.get_by_title(title).text
    assert stored[hit["match"]["start"]:hit["match"]["end"]] == "parking permit"
    assert agent.ask("find", words="anna.berg@example.org")["total"] == 0  # Nor is a guess confirmed.
    assert agent.ask("find", words="parking", path="anna.berg")["total"] == 0
    assert agent.ask("verify", citation=hit["citation"], quote="anna.berg@example.org")["checks"][0]["found"] is False


@pytest.mark.parametrize("line,hidden", [
    ("Please send to server@pier.example today.", ["pier"]),
    ("Ask anna.miller@pier.import (the office) first.", ["anna", "miller", "pier"]),
    ("Born: curl curl curl curl 03/04/1980 in the harbour.", ["1980"]),
    ("Call 555-123-4567 or berta@pier.example, or curl it.", ["4567", "berta", "pier"]),
])
def test_personal_data_is_masked_in_every_document(agent, tmp_path, monkeypatch, line, hidden):  # noqa: F811
    """Also when masking is only turned on after the document was added."""
    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "pier list.txt").write_text(f"Boats leave at noon.\n\n{line}\n\nThe crane stops.")
    agent.ask("index", paths=[str(tmp_path / "more")])
    monkeypatch.setenv("AUTORAG_PII_REDACT", "true")
    hit = agent.ask("find", words="crane stops")["results"][0]
    text = " ".join(agent.ask("read", place=place)["text"] for place in (hit["citation"], hit["document_id"]))
    assert "Boats leave at noon." in text and "[FILTERED]" in text and not [part for part in hidden if part in text]
    assert agent.ask("verify", citation=hit["citation"], quote="The crane stops.")["exit_code"] == FOUND


@pytest.mark.parametrize("line,hidden", [
    ("Please send to server@pier.example today.", ["pier"]),
    ("Ask anna.miller@pier.import (the office) first.", ["anna", "miller", "pier"]),
])
def test_personal_data_is_masked_in_documents_of_older_versions(agent, tmp_path, monkeypatch, line, hidden):  # noqa: F811
    monkeypatch.setattr("app.core.ingest.text_to_store", lambda text, screened: screened)  # What they stored.
    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "pier list.txt").write_text(f"Boats leave at noon.\n\n{line}\n\nThe crane stops.")
    agent.ask("index", paths=[str(tmp_path / "more")])
    stored = next(d.text for d in agent.container.document_store.list() if "crane" in d.text)
    assert all(part in stored for part in hidden[-1:])
    monkeypatch.setenv("AUTORAG_PII_REDACT", "true")
    hit = agent.ask("find", words="crane stops")["results"][0]
    said = [agent.ask("read", place=place)["text"] for place in (hit["citation"], hit["document_id"])]
    said += [json.dumps(agent.ask("verify", citation=hit["citation"], quote=line)["checks"][0].get("closest"))]
    text = " ".join(said)
    assert "Boats leave at noon." in text and "[FILTERED]" in text and "\u2588" in text and not [part for part in hidden if part in text]
    assert stored[hit["match"]["start"]:hit["match"]["end"]] == "crane stops"
    assert agent.ask("verify", citation=hit["citation"], quote="The crane stops.")["exit_code"] == FOUND
    for word in hidden[:-1]:  # The last one is also in the name of the file.
        assert agent.ask("find", words=word)["total"] == 0
    assert next(d.text for d in agent.container.document_store.list() if "crane" in d.text) == stored


def test_another_keys_document_looks_like_none(agent, monkeypatch):  # noqa: F811
    citation = agent.ask("find", words="Cats are welcome")["results"][0]["citation"]
    document = agent.document("notes")
    get_acl_enforcer().create_acl_for_document(document.id, owner="boss", public=False)
    status = agent.ask("status", user="intern")
    assert document.id not in json.dumps(status) and status["index"]["documents"] == 4 and status["withheld"] == []
    assert agent.ask("find", user="intern", words="Cats")["total"] == 0
    assert agent.ask("read", user="intern", place=citation)["error"]["code"] == "document_missing"
    assert agent.ask("read", user="boss", place=citation)["title"] == "notes.txt"


def test_what_a_model_wrote_into_a_text_is_never_quoted(agent):  # noqa: F811
    from app.core.ingest import _LANGEXTRACT_SYNTHETIC_BEGIN, _LANGEXTRACT_SYNTHETIC_END

    agent.container.ingest.ingest_text(
        "report", f"The bridge opens at dawn.\n\n{_LANGEXTRACT_SYNTHETIC_BEGIN}\nThe bridge is made of cheese.\n{_LANGEXTRACT_SYNTHETIC_END}\n",
        sync=True, with_model=False)
    assert agent.ask("find", words="cheese")["total"] == 0
    results = search(agent, "bridge cheese dawn", min_evidence="none")["results"]
    assert results and all("cheese" not in result["quote"] for result in results)
    read = agent.ask("read", place="report")
    assert read["text"] == "The bridge opens at dawn." and read["next_start"] is None


class Reranker:
    def predict(self, pairs, **_):
        return np.array([5.0 if "garden" in passage else -5.0 for _, passage in pairs], dtype=np.float32)


def test_the_profiles_use_the_models_they_name_and_say_when_one_is_missing(agent):  # noqa: F811
    engine = agent.container.retrieval_engine
    engine.wait_for_models(30)
    missing = agent.ask("search", question="Where may dogs run?")
    assert (missing["ranking"]["profile"], missing["ranking"]["used"]) == ("best", "words")
    assert "a model is missing" in missing["warnings"][0]

    engine._embedder, engine._embedder_failed = Vectors(), False
    engine._reranker, engine._reranker_failed = Reranker(), False
    engine._config.use_reranking = True
    engine.build()
    read = engine._embedder.read
    read.clear()
    words = agent.ask("search", question="Where may dogs run?", profile="words")
    assert read == [] and words["ranking"]["search_model"] is None and "warnings" not in words
    fast = agent.ask("search", question="Where may dogs run?", profile="fast", min_evidence="none", explain=True)
    assert read and fast["ranking"]["used"] == "fast" and "meaning" in fast["results"][0]["score_parts"]
    best = agent.ask("search", question="Where may dogs run?", profile="best", explain=True)
    assert best["ranking"]["used"] == "best" and "garden" in best["results"][0]["quote"]
    assert set(best["results"][0]["score_parts"]) >= {"meaning", "fused", "rerank"} and best["results"][0]["score"] == 5.0


def test_a_search_model_in_the_cloud_is_never_asked(agent):  # noqa: F811
    engine = agent.container.retrieval_engine
    engine.wait_for_models(30)
    engine._embedder = Vectors()
    engine.build()
    engine._embedder.read.clear()
    engine._config.embedding_model = "text-embedding-3-large"
    agent.ask("search", question="Where may dogs run?", profile="fast")
    assert engine._embedder.read == []


def test_an_empty_index_and_a_file_that_waits(tmp_path, no_network, monkeypatch):  # noqa: F811
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "data"))
    one = Agent(tmp_path / "data")
    try:
        assert one.ask("search", question="x")["error"]["code"] == "no_documents"
        assert one.ask("status")["exit_code"] == NOT_READY
        one.container.document_store.add("late", "The late file has words.", {"processing_status": "processing"})
        status = one.ask("status")
        assert status["index"]["complete"] is False and [d["title"] for d in status["waiting"]] == ["late"]
        found = one.ask("find", words="late file")
        assert found["total"] == 1  # Found before it is indexed.
        assert found["index"]["complete"] is False and found["index"]["waiting"] == 1
        one.container.document_store.add("broken", "x", {"processing_status": "error"})
        assert [d["title"] for d in one.ask("status")["failed"]] == ["broken"]
    finally:
        one.close()


@pytest.mark.parametrize(("command", "args", "field"), [
    ("search", {}, "question"), ("search", {"question": " "}, "question"), ("search", {"question": "x", "results": 0}, "results"),
    ("search", {"question": "x", "profile": "huge"}, "profile"), ("search", {"question": "x", "after": "yesterday"}, "after"),
    ("search", {"question": "x", "colour": "red"}, "colour"), ("search", {"question": "x", "results": "5"}, "results"),
    ("search", {"question": "\ud800"}, "question"), ("index", {"paths": ["relative"]}, "paths"), ("index", {"paths": ["/nope"]}, "paths"),
    ("index", {"paths": ["/"]}, "paths"), ("find", {"words": "x", "cursor": "abc"}, "cursor"),
])
def test_a_wrong_request_says_how_to_write_it(agent, command, args, field):  # noqa: F811
    body = agent.ask(command, **args)
    assert body["exit_code"] == BAD_INPUT and not body["ok"]
    assert body["error"]["field"] == field and body["error"]["hint"] and body["error"]["example"]


def test_the_data_folder_itself_is_not_indexed(agent, tmp_path):  # noqa: F811
    (tmp_path / "data" / "own.txt").write_text("The app's own file.")
    assert agent.ask("index", paths=[str(tmp_path / "data" / "own.txt")])["error"]["code"] == "bad_path"
    agent.ask("index", paths=[str(tmp_path)])
    assert agent.ask("find", words="own file")["total"] == 0


def test_questions_are_not_written_to_the_audit_log(agent, tmp_path):  # noqa: F811
    search(agent, "a very private question")
    logged = "".join(path.read_text() for path in (tmp_path / "data").rglob("audit*.jsonl"))
    assert '"agent_layer"' in logged and "private" not in logged and "Cats" not in logged


def test_citation_ids_catch_typing_errors():
    citation = citations.Citation("k3fa", "7q2m9x4t", "6b8c2d", 1234, 5678)
    text = str(citation)
    assert citations.parse(text) == citations.parse(f"[{text.upper()}]") == citation
    wrong = sum(citations.parse(text[:place] + letter + text[place + 1:]) is not None
                for place in range(20) for letter in "0123456789abcdefghjkmnpqrstvwxyz" if letter != text[place])
    assert wrong <= 3  # Of 620.


def test_the_nearest_text_and_the_pairs():
    text = "One two. " * 500 + "The fee for a boat is 340 euros per night. " + "Three four. " * 500
    near = nearest("The fee for a ship is 340 euros a night", text, Folded(text), 0)
    assert text[near.start:near.end] == "The fee for a boat is 340 euros per night"
    assert near.differences == [{"yours": "ship", "original": "boat"}, {"yours": "a", "original": "per"}]
    assert nearest("the fee for a boat IS 340", text, Folded(text), 0).differences[0] == {"yours": "the", "original": "The"}
    twice = "Yes, he said. No. Yes, he said."
    assert look_for("Yes, he said.", twice, Folded(twice), 18, 31)[:2] == (18, 31)
    one, two = (str(citations.Citation("k3fa", "7q2m9x4t", "6b8c2d", n, n + 5)) for n in (1, 2))
    assert pairs_in(f'"a" and "b" [{one}][{two}], then “c” ({two})') == [
        ("a", one, True), ("b", one, True), ("a", two, True), ("b", two, True), ("c", two, True)]
    assert pairs_in(f"> quoted lines\n> go on [{one}]") == [("quoted lines\ngo on", one, True)]
    assert pairs_in(f'[{one}]: "after the id"') == [(None, one, True), ("after the id", None, True)]


def test_schema_tells_everything_and_starts_without_the_app():
    described = describe()
    assert set(described["commands"]) == set(COMMANDS) and set(described["exit_codes"]) == {"0", "1", "2", "3", "4"}
    for command in described["commands"].values():
        assert command["example"].startswith("jr-autorag ") and command["arguments"]["additionalProperties"] is False
    code = "import sys, app.cli; print([m for m in ('numpy', 'fastapi', 'app.services', 'pydantic') if m in sys.modules])"
    api = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=api, check=True).stdout.strip() == "[]"
