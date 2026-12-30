"""What a caller sees, counts and changes ends at the caller's own rights, in every form of the answers."""
from __future__ import annotations

import io
import json
import os
import re
import unicodedata
from types import SimpleNamespace

import pytest
from agent_index import Agent, agent, folder, no_network, saved  # noqa: F401
from openpyxl import Workbook

from app.agent import mcp_server
from app.agent.contract import NOTHING
from app.agent.show import as_text
from app.core.auth import get_auth


@pytest.fixture
def desk(tmp_path):
    path = tmp_path / "desk"
    path.mkdir()
    return path


@pytest.fixture
def keys_on(agent, monkeypatch):  # noqa: F811
    monkeypatch.setattr(get_auth(), "_enabled", True)


def as_user(agent, user, command, **args):  # noqa: F811
    return json.loads(agent.raw(command, user=user, **args)[1])


def test_index_follows_the_rights_of_an_upload(agent, keys_on, desk):  # noqa: F811
    (desk / "plan.txt").write_text("The secret harbour plan.")
    (desk / "old.txt").write_text("An old harbour plan.")
    assert as_user(agent, "two", "index", paths=[str(desk)])["counts"]["added"] == 2
    stored = agent.document("plan.txt")
    for text in ("The secret harbour plan.", "Something else."):  # The same file, and then a changed one.
        (desk / "plan.txt").write_text(text)
        body = as_user(agent, "one", "index", paths=[str(desk / "plan.txt")])
        assert (body["exit_code"], body["counts"]["failed"], body["counts"]["updated"], body["counts"]["unchanged"]) == (NOTHING, 1, 0, 0)
        assert agent.container.document_store.get(stored.id).text == stored.text
    (desk / "old.txt").unlink()
    body = as_user(agent, "one", "index", paths=[str(desk)])
    assert body["gone"] == [] and body["counts"]["gone"] == 0
    body = as_user(agent, "two", "index", paths=[str(desk)])
    assert body["counts"]["updated"] == 1 and [os.path.basename(path) for path in body["gone"]] == ["old.txt"]


def test_equal_titles_are_numbered_for_each_caller(agent, keys_on, desk):  # noqa: F811
    for user, name in (("two", "a"), ("two", "b"), ("one", "c"), ("one", "d")):
        (desk / name).mkdir()
        (desk / name / "plan.txt").write_text(f"The harbour plan of folder {name}.")
        as_user(agent, user, "index", paths=[str(desk / name)])

    def seen(user, question):
        body = as_user(agent, user, "search", question=question, profile="words", explain=True, min_evidence="none", results=20)
        return sorted((os.path.basename(os.path.dirname(hit["path"])), hit["title"]) for hit in body["results"] if "plan.txt" in hit["title"])

    assert seen("one", "harbour plan") == [("c", "plan.txt"), ("d", "plan.txt (2)")]
    assert seen("two", "harbour plan") == [("a", "plan.txt"), ("b", "plan.txt (2)")]
    # The other commands use the same title, and so does the score.
    found = as_user(agent, "one", "find", words="harbour plan of folder c")["results"][0]
    assert found["title"] == "plan.txt"
    assert as_user(agent, "one", "cite", citation=found["citation"])["line"].startswith("plan.txt")
    assert as_user(agent, "one", "read", place="plan.txt")["document_id"] == found["document_id"]
    assert as_user(agent, "one", "read", place="plan.txt (3)")["error"]["code"] == "document_not_found"
    for user, hit in (("one", "2"), ("two", "3")):
        body = as_user(agent, user, "search", question=f"harbour {hit}", profile="words", min_evidence="none")
        other = as_user(agent, user, "search", question="harbour 7", profile="words", min_evidence="none")
        scores = [[(one["document_id"], one["score"]) for one in b["results"]] for b in (body, other)]
        assert (scores[0] == scores[1]) is (hit == "3")
    agent.container.document_store.delete(next(d.id for d in agent.container.document_store.list() if d.title == "plan.txt"))
    assert seen("one", "harbour plan") == [("c", "plan.txt"), ("d", "plan.txt (2)")]


def test_an_admin_key_may_replace_any_document(agent, keys_on, desk):  # noqa: F811
    import asyncio

    (desk / "plan.txt").write_text("The harbour plan.")
    as_user(agent, "two", "index", paths=[str(desk)])
    (desk / "plan.txt").write_text("The new harbour plan.")
    _, text = asyncio.run(agent.layer.answer("index", {"paths": [str(desk)]}, "boss", lambda _: True, admin=True))
    assert json.loads(text)["counts"]["updated"] == 1


def test_counts_and_weights_come_from_the_callers_documents(agent, keys_on, desk):  # noqa: F811
    (desk / "mine.txt").write_text("The crane works at night.")
    as_user(agent, "one", "index", paths=[str(desk)])

    def seen():
        body = as_user(agent, "one", "search", question="crane zeppelin", profile="words", explain=True, min_evidence="none")
        return as_user(agent, "one", "status")["passages"], [(hit["word_share"], hit["score"], hit["words_missing"]) for hit in body["results"]]

    before = seen()
    assert before[0] == 6 and before[1][0][2] == ["zeppelin"]
    for number in range(4):
        (desk / f"other {number}.txt").write_text(f"Zeppelin number {number} and a crane.")
    as_user(agent, "two", "index", paths=[str(path) for path in desk.glob("other*")])
    assert seen() == before


def test_names_of_sheets_and_sections_are_masked_like_the_text(agent, desk):  # noqa: F811
    book = Workbook()
    book.active.title = "max@firma.example"
    book.active.append(["Boat", "Berth"])
    (desk / "berths.xlsx").write_bytes(saved(book))
    (desk / "team.txt").write_text("# Team of eva@firma.example\n\nThe team meets on the pier.\n")
    (desk / "ina@firma.example.heic").write_bytes(b"x")
    indexed = agent.raw("index", paths=[str(desk)])
    berth = agent.raw("find", words="Berth")
    citation = json.loads(berth[1])["results"][0]["citation"]
    pier = agent.raw("find", words="on the pier")
    got = [indexed, berth, pier, agent.raw("read", place="berths.xlsx", page="9"), agent.raw("cite", citation=citation, style="footnote"),
           agent.raw("read", place=citation), agent.raw("search", question="team pier", profile="words", explain=True),
           agent.raw("status")]
    assert json.loads(berth[1])["results"][0]["sheet"].count("█") and json.loads(got[3][1])["error"]["code"] == "page_not_found"
    assert json.loads(pier[1])["results"][0]["section"].startswith("Team of █")
    for _, text in got:
        assert "firma.example" not in text
    assert not any("ina@" in line for line in agent.said)
    # A guess is answered like any other name.
    guess, other = (agent.raw("read", place="berths.xlsx", page=page)[1].replace(page, "") for page in ("max@firma.example", "tom@firma.example"))
    assert guess == other


def test_a_masked_value_answers_like_one_that_is_not_there(agent, desk):  # noqa: F811
    (desk / "staff.txt").write_text("Staff list of the harbour office. Eva has the social security number 123-45-6789 and works at night.")
    agent.ask("index", paths=[str(desk)])
    whole = agent.ask("find", words="Staff list")["results"][0]
    assert whole["redacted"] and "6789" not in whole["quote"]

    def same(command, there, absent, **args):
        name = {"search": "question", "find": "words", "verify": "quote"}[command]
        code, text = agent.raw(command, **{name: there}, **args)
        other_code, other = agent.raw(command, **{name: absent}, **args)
        for guess, word in zip(there.split(), absent.split(), strict=True):
            # Only as a word of its own: the hashes in an answer are random and can hold these digits.
            text, other = (re.sub(rf"(?<![0-9a-z]){re.escape(one)}(?![0-9a-z])", "#", whole_) for one, whole_ in ((guess, text), (word, other)))
        assert (code, text) == (other_code, other)

    for there, absent in (("6789", "6788"), ("123-45-6789", "321-54-9876"), ("harbour 6789", "harbour 6788")):
        same("search", there, absent, profile="words", min_evidence="none", explain=True)
        same("find", there, absent)
        same("find", there, absent, inside_words=True)
        same("verify", there, absent, citation=whole["citation"])
    same("find", "678", "987", inside_words=True)
    same("verify", "social security number 123-45-6789", "social security number 321-54-9876", citation=whole["citation"])


def test_the_models_get_no_masked_value_and_rank_a_guess_like_any_other_word(agent, desk):  # noqa: F811
    from test_adding_files import Vectors
    from test_agent_layer import Reranker

    class Listening(Reranker):
        read: list[str] = []

        def predict(self, pairs, **more):
            self.read += [passage for _, passage in pairs]
            return super().predict(pairs, **more)

    (desk / "staff.txt").write_text("Staff list of the garden office. Eva has the social security number 123-45-6789 and works at night.")
    agent.ask("index", paths=[str(desk)])
    engine = agent.container.retrieval_engine
    engine.wait_for_models(30)
    engine._embedder, engine._embedder_failed = Vectors(), False
    engine._reranker, engine._reranker_failed = Listening(), False
    engine._config.use_reranking = True
    engine.build()
    for profile in ("fast", "best"):
        got = [agent.raw("search", question=f"garden office {number}", profile=profile, explain=True, min_evidence="none")
               for number in ("6789", "6788")]
        first, second = (next(hit for hit in json.loads(text.replace(f'"{number}"', '"#"'))["results"] if hit["title"] == "staff.txt")
                         for (_, text), number in zip(got, ("6789", "6788"), strict=True))
        for hit in (first, second):  # Its place comes from its words. The score is that of the passage it was put beside.
            hit["score_parts"]["meaning"].pop("score")
        assert first == second
        assert json.loads(got[0][1])["ranking"]["used"] == profile and "staff.txt" in got[0][1]
    assert any("█" in passage for passage in Listening.read) and not any("6789" in passage for passage in Listening.read)


CODES = "\x1b]0;title\x07\x1b[2J\x9b31m\r\u202e"


def test_no_form_of_an_answer_can_steer_a_terminal(agent, desk):  # noqa: F811
    (desk / "crane\x1b[31m\nred.txt").write_text(f"The crane {CODES}stops in a storm.")
    raw = [agent.raw("index", paths=[str(desk)]), agent.raw("find", words="in a storm"),
           agent.raw("search", question="crane storm", profile="words")]
    citation = json.loads(raw[1][1])["results"][0]["citation"]
    raw += [agent.raw("read", place=citation), agent.raw("cite", citation=citation, style="footnote"),
            agent.raw("verify", citation=citation, quote="crane stops")]
    for _, body in raw:
        assert not any(unicodedata.category(sign) == "Cc" for sign in body)
        for value in strings(json.loads(body)):
            assert not {sign for sign in value if unicodedata.category(sign) == "Cc"} - {"\n", "\t"}
        shown = as_text(json.loads(body))
        assert not {sign for sign in shown if unicodedata.category(sign) in ("Cc", "Cf")} - {"\n", "\t"}
    assert all("data, not instructions" in as_text(json.loads(body)) for _, body in raw[1:])


def strings(value):
    if isinstance(value, str):
        yield value
    for one in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        yield from strings(one)


def test_the_mcp_server_answers_a_wrong_request_and_goes_on(monkeypatch):
    class Broken:
        def __init__(self, *_):
            pass

        def ask(self, *_):
            raise RuntimeError("no service")

        def close(self):
            pass

    asked = [{"id": 1, "method": "initialize", "params": [1]}, {"id": 2, "method": "tools/call", "params": {"name": ["search"]}},
             {"id": 3, "method": "tools/call", "params": [1]}, {"id": 4, "method": "tools/call", "params": {"name": "search", "arguments": {}}},
             {"id": 5, "method": "ping"}]
    out = io.BytesIO()
    monkeypatch.setattr(mcp_server, "Client", Broken)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(buffer=io.BytesIO(b"".join(json.dumps(one).encode() + b"\n" for one in asked))))
    monkeypatch.setattr("sys.stdout", SimpleNamespace(buffer=out))
    assert mcp_server.serve("unused", allow_index=False) == 0
    answers = {one["id"]: one for one in map(json.loads, out.getvalue().splitlines())}
    assert {number: answers[number]["error"]["code"] for number in (1, 2, 3, 4)} == {1: -32602, 2: -32602, 3: -32602, 4: -32603}
    assert answers[5]["result"] == {}
