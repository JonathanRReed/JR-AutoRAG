"""The names and versions in an answer are made with a secret of the index, and only its owner can read that index."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat

import pytest
from agent_index import Agent, agent, folder, no_network  # noqa: F401

from app.agent import citations
from app.core.paths import keep_private

rights = pytest.mark.skipif(not hasattr(os, "getuid"), reason="Windows has no such rights")


def everything(agent, citation):  # noqa: F811
    calls = [("search", {"question": "notice period", "profile": "words", "min_evidence": "none", "explain": True, "results": 2}),
             ("find", {"words": "the"}), ("read", {"place": citation}), ("cite", {"citation": citation}), ("status", {}),
             ("verify", {"citation": citation, "quote": "The rent is 900 euros"})]
    return "\n".join(agent.raw(command, **args)[1] for command, args in calls)


def test_no_answer_holds_a_hash_that_somebody_else_could_make(agent, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    citation = agent.ask("find", words="notice period")["results"][0]["citation"]
    said = everything(agent, citation)
    letters = citations.parse(citation)
    plain = []
    for document in agent.container.document_store.list():
        plain += [hashlib.sha256(document.text.encode()).hexdigest(), str(document.metadata.get("file_sha256") or "0" * 64)]
        plain += [hashlib.sha256(document.id.encode()).hexdigest()]
    for digest in plain:
        assert digest[:8] not in said
        assert citations.version_name(digest) != letters.version
    secret = agent.container.document_store.index_secret()
    logged = "\n".join([caplog.text, *agent.said])
    assert len(secret) == 32 and not any(secret.hex()[:16] in text for text in (said, logged, repr(agent.layer._seal)))


def test_the_same_text_has_another_version_in_another_document_and_index(agent, tmp_path):  # noqa: F811
    more = tmp_path / "more"
    more.mkdir()
    for name in ("one.txt", "two.txt"):
        (more / name).write_text("The very same words.")
    agent.ask("index", paths=[str(more)])
    one, two = (agent.ask("read", place=name) for name in ("one.txt", "two.txt"))
    assert one["text"] == two["text"]
    assert one["text_version"] != two["text_version"] and one["file_version"] != two["file_version"]
    assert citations.parse(one["citation"]).version != citations.parse(two["citation"]).version
    seals = [citations.Seal(secret) for secret in (b"1" * 32, b"2" * 32)]
    assert len({seal.index for seal in seals}) == len({seal.version("a", "b") for seal in seals}) == 2
    assert seals[0].of("ab", "c") != seals[0].of("a", "bc")


def test_a_copied_index_keeps_its_citations(agent, tmp_path, monkeypatch):  # noqa: F811
    before = agent.ask("find", words="notice period")["results"]
    agent.container.document_store.close()
    shutil.copytree(tmp_path / "data", tmp_path / "moved")
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path / "moved"))
    moved = Agent(tmp_path / "moved")
    try:
        assert moved.ask("find", words="notice period")["results"] == before
        assert moved.ask("verify", citation=before[0]["citation"], quote="notice period")["all_found"]
    finally:
        moved.close()


def test_the_console_gets_the_version_that_a_link_names(agent):  # noqa: F811
    from app.routers.documents import _document_out

    document = agent.document("notes.txt")
    link = agent.ask("cite", citation=agent.ask("read", place=document.id)["citation"])["link"]
    shown = _document_out(document, None, None, citations.Seal(agent.container.document_store.index_secret()))
    assert shown.citation_version.startswith(re.search(r"version=(\w+)", link)[1])


@rights
def test_the_data_folder_belongs_to_its_owner_from_the_first_start_on(agent, tmp_path, monkeypatch):  # noqa: F811
    data = tmp_path / "data"
    agent.close()
    data.chmod(0o755)
    (data / "documents.db").chmod(0o644)
    again = Agent(data)
    try:
        assert stat.S_IMODE(data.stat().st_mode) == 0o700
        assert {stat.S_IMODE(path.stat().st_mode) for path in data.glob("documents.db*")} == {0o600}
        assert json.loads(again.raw("find", words="notice period")[1])["total"] == 1
    finally:
        again.close()


@rights
def test_rights_that_cannot_be_changed_stop_nothing(tmp_path, monkeypatch):
    path = tmp_path / "shelf"
    path.mkdir(mode=0o755)
    path.chmod(0o755)

    def refuse(*_args, **_kwargs):
        raise OSError(30, "Read-only file system")

    with monkeypatch.context() as patch:
        patch.setattr("pathlib.Path.chmod", refuse)
        keep_private(path)
    with monkeypatch.context() as patch:
        patch.setattr(os, "getuid", lambda: path.stat().st_uid + 1)
        keep_private(path)
    keep_private(tmp_path / "missing")
    assert stat.S_IMODE(path.stat().st_mode) == 0o755
    path.chmod(0o500)
    keep_private(path)  # A folder that is read-only on purpose stays so.
    assert stat.S_IMODE(path.stat().st_mode) == 0o500
    path.chmod(0o755)
    keep_private(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
