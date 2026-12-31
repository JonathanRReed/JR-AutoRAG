"""The app opens first and makes a missing index in the background. It says how far it is, and it leaves nothing old on the disk.

All values are made up.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_search_on_masked_text import GUEST, ONE, Model, Reader, _library, _open, keys  # noqa: F401

from app.agent import layer
from app.agent.contract import NOT_READY
from app.core import auth as auth_module
from app.core import hybrid_retrieval
from app.core.auth import APIKeyAuth
from app.core.document_view import MaskedStore
from app.core.hybrid_retrieval import HybridRetrievalEngine
from app.core.chunking import Chunk
from app.core.documents import Document
from app.core.leftovers import Leftovers
from app.core.own_files import OwnList
from app.core.passages import searched_text
from app.core.persistence import DiskEmbeddingCache, DiskQueryCache, IndexMetadata, IndexPersistence, get_disk_embedding_cache, get_disk_query_cache
from app.core.providers import ProviderFactory
from app.main import app
from app.services import ServiceContainer, get_container

OWNER = {"X-API-Key": "owner"}
VALUES = [value for name, value in ONE.items() if name != "born"]


class Gate:
    """Lets the index read so many documents, and then waits."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, open_for: int = 0) -> None:
        self._free, self.read = threading.Semaphore(open_for), 0
        real = hybrid_retrieval.cut_passages

        def cut(*args: Any, **more: Any) -> Any:
            assert self._free.acquire(timeout=30)
            self.read += 1
            return real(*args, **more)

        monkeypatch.setattr(hybrid_retrieval, "cut_passages", cut)

    def let(self, number: int = 1000) -> None:
        self._free.release(number)


def _reads(monkeypatch: pytest.MonkeyPatch) -> Reader:
    """A search model that a start finds on the computer."""
    model = Reader()
    model.supports_semantic_chunking = False
    model.texts, model.may_read = [], threading.Event()
    model.may_read.set()
    encode = model.encode

    def noted(texts: Any, **more: Any) -> np.ndarray:
        assert model.may_read.wait(30)
        model.texts.extend([texts] if isinstance(texts, str) else texts)
        return encode(texts, **more)

    model.encode = noted

    def load(engine: HybridRetrievalEngine) -> None:
        if engine._config.embedding_model:
            engine._embedder = model

    monkeypatch.setattr(HybridRetrievalEngine, "_load_embedder", load)
    return model


def _start(folder: Path) -> ServiceContainer:
    return ServiceContainer(base_path=folder / "data")


def _client(container: ServiceContainer) -> TestClient:
    app.dependency_overrides[get_container] = lambda: container
    return TestClient(app)


def _show_pages(container: ServiceContainer, folder: Path, shows: bool) -> None:
    config = container.config_store.read()
    config.data_policy.show_original_pages = shows
    container.config_store.write(config)


def _until(true: Any) -> None:
    give_up = time.monotonic() + 20
    while not true():
        assert time.monotonic() < give_up
        time.sleep(0.005)


def _in_index(container: ServiceContainer) -> str:
    return " ".join(chunk.text for _, chunk in container.retrieval_engine._chunks)


def _old_folder(folder: Path, **settings: Any) -> None:
    """A data folder whose index was made from the stored texts, with masking turned on since."""
    container = _open(folder, _library(ONE), masked=False, **settings)
    container.retrieval_engine.save_index()
    _show_pages(container, folder, False)
    container.close()


@pytest.mark.parametrize("shows", [False, True])
def test_the_setting_is_saved_at_once_and_the_index_follows(tmp_path, monkeypatch, shows) -> None:
    container = _open(tmp_path, _library(ONE), masked=shows)
    client, gate = _client(container), Gate(monkeypatch)
    try:
        config = client.get("/config", headers=OWNER).json()
        config["data_policy"]["show_original_pages"] = shows
        began = time.monotonic()
        assert client.put("/config", headers=OWNER, json=config).status_code == 200
        assert time.monotonic() - began < 5 and gate.read == 0
        assert container.config_store.read().data_policy.show_original_pages is shows
        assert _in_index(container) == "" and not container.orchestrator._chunk_records
        assert not list((tmp_path / "data" / "indexes").glob("default_*"))
        preview = client.get("/documents/letter/preview", headers=GUEST).text
        assert (ONE["ssn"] in preview) is shows
        assert (client.get("/documents/letter/page", headers=GUEST, params={"start_char": 0, "end_char": 9}).status_code == 403) is not shows
        assert "are being prepared" in client.post("/query", headers=GUEST, json={"question": "Payroll?"}).json()["answer"]
        gate.let()
        assert container.retrieval_engine.wait_for_models(20)
        assert (ONE["ssn"] in _in_index(container)) is shows
        assert client.post("/query", headers=GUEST, json={"question": "Payroll?"}).json()["chunks"]
    finally:
        gate.let()
        container.close()


def test_a_stop_after_the_setting_was_saved_keeps_it(tmp_path, monkeypatch) -> None:
    _reads(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test")
    assert container.retrieval_engine.save_index()
    config = container.config_store.read()
    config.data_policy.show_original_pages = False
    gate = Gate(monkeypatch)
    container.apply_config(config, persist=lambda: container.config_store.write(config))
    _until(lambda: container.retrieval_engine._index_building)
    # Nothing more is written by it: the next start finds what a stop at this moment leaves.
    monkeypatch.setattr(container.retrieval_engine, "save_index", lambda *_: False)
    container.close(seconds=0.01)
    gate.let()
    container = _start(tmp_path)
    try:
        assert container.retrieval_engine.masks and container.retrieval_engine.wait_for_models(20)
        assert "Payroll" in _in_index(container) and ONE["ssn"] not in _in_index(container)
    finally:
        container.close()


def test_a_setting_that_could_not_be_saved_changes_nothing(tmp_path, monkeypatch) -> None:
    _reads(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test")
    try:
        engine = container.retrieval_engine
        assert engine.save_index()
        before = (engine._chunks, engine._embeddings, engine._bm25, engine.index_version(), sorted(p.name for p in Path(engine._persist_path).iterdir()))
        config = container.config_store.read()
        config.data_policy.show_original_pages = False

        def full() -> None:
            raise OSError("No space left on device")

        with pytest.raises(OSError):
            container.apply_config(config, persist=full)
        assert not engine.masks and engine.preparing() is None and not engine.loading()
        after = (engine._chunks, engine._embeddings, engine._bm25, engine.index_version(), sorted(p.name for p in Path(engine._persist_path).iterdir()))
        assert all(one is other for one, other in zip(before[:3], after[:3], strict=True)) and before[3:] == after[3:]
        assert container.orchestrator._chunk_records
    finally:
        container.close()


@pytest.mark.parametrize("step", ["words", "meaning"])
def test_the_setting_does_not_wait_for_work_on_the_old_index(tmp_path, monkeypatch, step) -> None:
    model = _reads(monkeypatch)
    _old_folder(tmp_path, embedding_model="test")
    gate = Gate(monkeypatch, open_for=3 if step == "words" else 1000)
    model.may_read.clear()
    container = _start(tmp_path)
    try:
        engine = container.retrieval_engine
        _until(lambda: gate.read == 3 if step == "words" else engine.preparing().step == "meaning")
        config = container.config_store.read()
        config.data_policy.show_original_pages = True
        threading.Timer(0.3, lambda: (gate.let(), model.may_read.set())).start()
        assert _client(container).put("/config", headers=OWNER, json=json.loads(config.model_dump_json())).status_code == 200
        assert not engine.masks and engine.wait_for_models(20)
        assert ONE["ssn"] in _in_index(container) and not engine._missing() and engine.preparing() is None
    finally:
        gate.let()
        model.may_read.set()
        container.close()


def test_the_setting_waits_for_one_question_of_the_graph_at_most(tmp_path, monkeypatch) -> None:
    asked = []

    class Slow:
        async def chat(self, messages: Any, **_: Any) -> str:
            asked.append(messages)
            await asyncio.sleep(0.4)
            return "{}"

    monkeypatch.setattr(ProviderFactory, "get_default_provider", lambda _: Slow())
    monkeypatch.setattr(hybrid_retrieval, "WAIT_FOR_STOP", 2.0)
    _old_folder(tmp_path)
    config = json.loads((tmp_path / "data" / "config.json").read_text())
    config["retrieval"]["graph"] = True
    (tmp_path / "data" / "config.json").write_text(json.dumps(config))
    container = _start(tmp_path)
    try:
        _until(lambda: asked)
        config = container.config_store.read()
        config.data_policy.show_original_pages = True
        assert _client(container).put("/config", headers=OWNER, json=json.loads(config.model_dump_json())).status_code == 200
        assert not container.retrieval_engine.masks and len(_library(ONE)) > 8
    finally:
        container.close()


def test_the_app_opens_first_and_reads_the_words_once(tmp_path, monkeypatch) -> None:
    model = _reads(monkeypatch)
    _old_folder(tmp_path, embedding_model="test")
    model.texts.clear()
    gate = Gate(monkeypatch)
    masked, view = [], MaskedStore.list
    monkeypatch.setattr(MaskedStore, "list", lambda store: masked.append(threading.current_thread().name) or view(store))
    container = _start(tmp_path)
    try:
        assert gate.read == 0 and "MainThread" not in masked  # Neither read nor masked before the app is there.
        gate.let()
        engine = container.retrieval_engine
        assert engine.wait_for_models(20)
        assert gate.read == len(_library(ONE)) and not engine._missing()
        assert not any(value in text for value in VALUES for text in model.texts)
        assert engine.preparing() is None and _client(container).get("/documents/preparing", headers=GUEST).json() == {"ready": True}
    finally:
        container.close()
    # An index that is fine is loaded, and nothing is made.
    container = _start(tmp_path)
    try:
        assert container.retrieval_engine._chunks and container.retrieval_engine.preparing() is None
        assert container.retrieval_engine.wait_for_models(20) and gate.read == len(_library(ONE))
    finally:
        container.close()


def test_who_asks_while_the_words_are_read_is_told_how_far_it_is(tmp_path, monkeypatch) -> None:
    _old_folder(tmp_path)
    get_disk_query_cache().clear()
    gate = Gate(monkeypatch, open_for=4)
    monkeypatch.setattr(layer, "_MODEL_WAIT", 0.1)
    monkeypatch.setattr(layer, "_STATUS_WAIT", 0.1)
    container = _start(tmp_path)
    try:
        container.orchestrator._provider = container.orchestrator._planner._provider = model = Model()
        engine, client = container.retrieval_engine, _client(container)
        _until(lambda: gate.read == 4 and engine.preparing().done == 7)  # All 11 are masked and 4 are read, which is half of each.
        state, notice = {"ready": False, "step": "words", "percent": 60}, "Your documents are being prepared: 60%."
        assert client.get("/documents/preparing", headers=GUEST).json() == state

        began = time.monotonic()
        answers = [client.post("/query", headers=GUEST, json={"question": "Who handles payroll?"}).json()]
        streamed = client.post("/query/stream", headers=GUEST, json={"question": "Who handles payroll?"}).text
        answers += [event["data"] for event in map(json.loads, re.findall(r"^data: (\{.*\})$", streamed, re.M)) if event["type"] == "result"]
        answers += client.post("/evaluation", headers=OWNER, json={"name": "one", "questions": ["Who handles payroll?"]}).json()["responses"]
        assert time.monotonic() - began < 3
        assert len(answers) == 3
        for answer in answers:
            assert answer["answer"] == f"{notice} Ask again in a moment." and answer["chunks"] == [] and answer["not_ready"] == state
            assert answer["screening_proof"] is None  # So it is never sent on as history.
        assert model.sent == [] and get_disk_query_cache().stats()["total_entries"] == 0

        commands = layer.Layer(container)
        for command, args in (("search", {"question": "payroll"}), ("find", {"words": "payroll"})):
            code, body = asyncio.run(commands.answer(command, args, "guest", lambda *_: None))
            error = json.loads(body)["error"]
            assert code == NOT_READY and (error["code"], error["message"], error["preparing"]) == ("index_is_being_built", notice, state)
        code, body = asyncio.run(commands.answer("status", {}, "guest", lambda *_: None))
        status = json.loads(body)
        assert code == NOT_READY and status["index"]["preparing"] == state
        assert (status["index"]["complete"], status["index"]["waiting"], status["documents"]["ready"]) == (False, 10, 0)  # One is held back.

        gate.let()
        assert engine.wait_for_models(20)
        found = client.post("/query", headers=GUEST, json={"question": "Who handles payroll?"}).json()
        assert found["chunks"] and "not_ready" not in found and model.sent
    finally:
        gate.let()
        container.close()


def test_the_counts_are_only_said_without_access_keys(monkeypatch) -> None:
    state = hybrid_retrieval.Preparing("words", 312, 1000)
    assert (state.notice, state.as_field()) == ("Your documents are being prepared: 30%.", {"ready": False, "step": "words", "percent": 30})
    monkeypatch.setattr(auth_module, "_auth_instance", APIKeyAuth(enabled=False))
    assert state.notice == "Your documents are being prepared: 312 of 1,000."
    assert state.as_field() == {"ready": False, "step": "words", "done": 312, "total": 1000}


@pytest.mark.parametrize("step", ["words", "meaning"])
def test_nothing_is_measured_before_the_index_stands(tmp_path, monkeypatch, step) -> None:
    model = _reads(monkeypatch)
    _old_folder(tmp_path, embedding_model="test")
    gate = Gate(monkeypatch, open_for=4 if step == "words" else 1000)
    model.may_read.clear()
    container = _start(tmp_path)
    try:
        client = _client(container)
        case = {"id": "a", "question": "Who handles payroll?", "expected_answer_points": ["The office"], "expected_source_ids": ["letter"]}
        assert client.post("/evaluation/golden-sets", headers=OWNER, json={"name": "mine", "cases": [case]}).status_code == 200
        _until(lambda: container.retrieval_engine.preparing().step == step and (step == "meaning" or gate.read == 4))
        runs = len(client.get("/evaluation/runs", headers=OWNER).json())
        questions = [{"question": f"Who handles payroll {n}?", "document_id": "letter", "validation": n > 3} for n in range(8)]
        for path, sent in (("/evaluation/batch/mine", None), ("/evaluation/gates/mine", None), ("/exam/run", {}), ("/exam/build", {}),
                           ("/experiments", {"examples": questions})):
            reply = client.post(path, headers=OWNER, json=sent)
            assert reply.status_code == 409, (path, reply.text)
            assert reply.json()["detail"].startswith("Not ready yet. ") and reply.json()["not_ready"]["step"] == step, path
        assert len(client.get("/evaluation/runs", headers=OWNER).json()) == runs
        if step == "meaning":  # The words are in, so questions are answered by words.
            assert container.retrieval_engine.preparing().notice == "Search by meaning is being prepared: 0%."
            answered = client.post("/query", headers=GUEST, json={"question": "Who handles payroll?"})
            assert "not_ready" not in answered.json()
    finally:
        gate.let()
        model.may_read.set()
        container.close()


def test_a_deletion_while_the_words_are_read_does_not_wait_for_all_of_them(tmp_path, monkeypatch) -> None:
    _old_folder(tmp_path)
    gate = Gate(monkeypatch, open_for=4)
    container = _start(tmp_path)
    try:
        _until(lambda: gate.read == 4)
        assert _client(container).delete("/documents/letter", headers=OWNER).status_code in (200, 204)
        gate.let()
        assert container.retrieval_engine.wait_for_models(20)
        assert {doc_id for doc_id, _ in container.retrieval_engine._chunks} == {doc.id for doc in container.document_store.list()}
        assert not container.retrieval_engine.has_document("letter")
    finally:
        gate.let()
        container.close()


# Names that the app gives to files, in this version and the ones before. Whose file it is, ``test_own_files`` tests in full.
OWN = ("artifacts/graph_1767150000.123456:4.json", "artifacts/hierarchy_1767150000.5:0:no-vectors:no-reranker.json", "artifacts/graph_updating:7.json",
       "artifacts/hierarchy_manual_trigger.json", "artifacts/.graph_1767150000.123456:4.json.a1b2c3_4.tmp", "indexes/.default_chunks.json.abcdefgh.tmp",
       "indexes/.default_embeddings.npy.a_cdef12.tmp", "indexes/.default_trees_metadata.json.12345678.tmp", ".config.json.abcdefgh.tmp",
       ".eval_runs.json.abcdefgh.tmp", ".traces-abcdefgh.json", "experiments.0123456789abcdef0123456789abcdef.tmp")
# Names that others gave, some of them almost the same.
OTHERS = (".journal.tmp", ".private-report.tmp", "upload.tmp", ".config.json.abcdefg.tmp", ".config.json.ABCDEFGX.tmp", ".config.json.abcdefgh.tmp.old",
          "config.json.abcdefgh.tmp", ".notes.json.abcdefgh.tmp", ".traces-notes.json", "experiments.old.tmp", "indexes/.foreign.tmp",
          "indexes/.default_notes.tmp", "indexes/.default_notes.json.abcdefgh.tmp", "indexes/default_notes.json", "indexes/.default_chunks.json.a.tmp",
          "artifacts/.foreign.tmp", "artifacts/graph_notes.json", "artifacts/hierarchy_notes.json", "artifacts/graph-notes.json", "artifacts/graph_1.json",
          "artifacts/graph_2026.12:30.json.bak", "artifacts/graph_manual_trigger_notes.json", "artifacts/.graph_notes.json.abcdefgh.tmp")


def _as_written(name: str, text: str) -> str:
    """This text as the app holds it in a file of this name."""
    if name.startswith("artifacts/graph_"):
        entity = {"name": "Dana", "type": "person", "description": text, "mentions": []}
        return json.dumps({"entities": {"Dana": entity}, "relationships": [], "chunk_documents": {}, "communities": []})
    return json.dumps({text: {"doc_id": text, "node_count": 1}}) if name.startswith("artifacts/hierarchy_") else text


@pytest.mark.parametrize("while_running", [False, True])
def test_only_files_with_a_name_of_the_app_are_deleted(tmp_path, monkeypatch, while_running) -> None:
    _reads(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test")
    assert container.retrieval_engine.save_index()
    data, old = tmp_path / "data", time.time() - 3600
    (data / "artifacts").mkdir(exist_ok=True)
    for name in (*OWN, *OTHERS):
        (data / name).write_text(_as_written(name, "text") if name in OWN else name)
        os.utime(data / name, (old, old))
    for folder, name in (("", ".golden_sets.json.abcdefgh.tmp"), ("artifacts", "graph_9.5:1.json"), ("indexes", ".default_graph.json.abcdefgh.tmp")):
        (data / folder / name).mkdir()  # Folders and links stay, also with such a name.
        (data / folder / name / "inside").write_text("inside")
    for name in (".preset_metrics.json.abcdefgh.tmp", "artifacts/hierarchy_9.5:1.json", "indexes/.default_trees.json.abcdefgh.tmp"):
        (data / name).symlink_to(data / "upload.tmp")

    def others() -> dict[str, tuple[bool, str]]:
        made = {"config.json", "documents.db", "traces.json", "document_view.json"}
        return {name: (path.is_symlink(), path.read_text()) for path in data.rglob("*")
                if path.is_file() and (name := path.relative_to(data).as_posix()) not in OWN
                and (name in OTHERS or path.is_symlink() or path.name == "inside") and name not in made}

    before = others()
    assert len(before) == len(OTHERS) + 6
    if while_running:
        config = container.config_store.read()
        config.data_policy.show_original_pages = False
        container.apply_config(config, persist=lambda: container.config_store.write(config))
    else:
        _show_pages(container, tmp_path, False)
        container.close()
        container = _start(tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(20) and container.retrieval_engine.masks
        assert not container.retrieval_engine.old_files_left
        assert others() == before and not [name for name in OWN if (data / name).exists()]
    finally:
        container.close()


@pytest.mark.parametrize("while_running", [False, True])
def test_what_could_not_be_deleted_is_said_and_tried_again(tmp_path, monkeypatch, while_running) -> None:
    _reads(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test")
    assert container.retrieval_engine.save_index()
    container.orchestrator._provider = container.orchestrator._planner._provider = Model()
    ask = {"question": "Who handles payroll?"}
    get_disk_query_cache().clear()
    assert _client(container).post("/query", headers=GUEST, json=ask).json()["chunks"]
    assert get_disk_query_cache().stats()["total_entries"] == 1
    get_disk_embedding_cache().set("an old text", [1.0, 2.0], "test")
    full, clear = threading.Event(), DiskQueryCache.clear
    full.set()

    def cleared(cache: DiskQueryCache) -> None:
        if full.is_set():
            raise sqlite3.OperationalError("database or disk is full")
        clear(cache)

    monkeypatch.setattr(DiskQueryCache, "clear", cleared)
    if while_running:
        config = container.config_store.read()
        config.data_policy.show_original_pages = False
        container.apply_config(config, persist=lambda: container.config_store.write(config))
    else:
        _show_pages(container, tmp_path, False)
        container.close()
        container = _start(tmp_path)
    try:
        engine, client = container.retrieval_engine, _client(container)
        assert engine.wait_for_models(20)
        assert client.get("/documents/preparing", headers=GUEST).json() == {"ready": True, "old_files_left": True}
        assert get_disk_embedding_cache().get("an old text", "test") is None  # The other parts don't wait.
        container.orchestrator._provider = container.orchestrator._planner._provider = model = Model()
        answer = client.post("/query", headers=GUEST, json=ask).json()
        assert answer["chunks"] and model.sent  # Not the kept one.
        full.clear()
        _until(lambda: not engine.old_files_left)
        assert client.get("/documents/preparing", headers=GUEST).json() == {"ready": True}
        assert get_disk_query_cache().stats()["total_entries"] == 0
    finally:
        container.close()


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("list_works", [True, False])
def test_old_files_on_a_disk_that_is_away_go_when_it_is_back(tmp_path, monkeypatch, list_works, stopped) -> None:
    _reads(monkeypatch)
    data, disk = tmp_path / "data", tmp_path / "disk"
    for folder in ("artifacts", "indexes"):
        (disk / folder).mkdir(parents=True)
        data.mkdir(exist_ok=True)
        (data / folder).symlink_to(disk / folder, target_is_directory=True)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test", raptor=True)
    try:
        engine = container.retrieval_engine
        assert engine.save_index() and (disk / "indexes" / "default_trees.json").exists()
        builder = container.orchestrator._artifact_builder
        graph = _as_written("artifacts/graph_", ONE["ssn"])
        builder._own.note("graph_1.5:1.json", graph)
        (disk / "artifacts" / "graph_1.5:1.json").write_text(graph)
        half, foreign = (disk / "indexes" / f".default_chunks.json.{name}.tmp" for name in ("abcdefgh", "foreign_"))
        with pytest.raises(KeyboardInterrupt), OwnList(data / "indexes").saving() as begin:
            half.write_text(ONE["ssn"])
            begin(half.name)
            raise KeyboardInterrupt
        foreign.write_text("Not from here")
        disk.rename(tmp_path / "away")
        if not list_works:
            def full(*_args: Any, **_more: Any) -> None:
                raise OSError("No space left on device")

            monkeypatch.setattr(OwnList, "mark", full)
        config = container.config_store.read()
        config.data_policy.show_original_pages = False
        container.apply_config(config, persist=lambda: container.config_store.write(config))
        assert engine.wait_for_models(20) and engine.old_files_left
        changed_at = engine._masking_changed_at
        client = _client(container)
        assert client.get("/documents/preparing", headers=GUEST).json() == {"ready": True, "old_files_left": True}
        assert client.post("/query", headers=GUEST, json={"question": "Who handles payroll?"}).json()["chunks"]
        if stopped:
            container.close()
        (tmp_path / "away").rename(disk)
        if stopped:
            container = _start(tmp_path)
            engine = container.retrieval_engine
            assert engine.wait_for_models(20)
        _until(lambda: not engine.old_files_left)
        assert not (disk / "artifacts" / "graph_1.5:1.json").exists() and not half.exists()
        assert [path for path in disk.rglob("*") if path.is_file() and path.stat().st_mtime < changed_at] == [foreign]
        assert _in_index(container) and engine.save_index()
        assert not any(value.encode() in path.read_bytes() for value in VALUES for path in disk.rglob("*") if path.is_file())
    finally:
        container.close()


def test_a_half_written_file_that_stays_is_tried_again(tmp_path, monkeypatch) -> None:
    _reads(monkeypatch)
    (tmp_path / "data").mkdir()
    (tmp_path / "disk").mkdir()
    (tmp_path / "data" / "indexes").symlink_to(tmp_path / "disk", target_is_directory=True)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test")
    half = tmp_path / "disk" / ".default_chunks.json.abcdefgh.tmp"
    unlink, locked = Path.unlink, threading.Event()
    locked.set()

    def unlinked(path: Path, **more: Any) -> None:
        if path.name == half.name and locked.is_set():
            raise PermissionError(1, "Operation not permitted")
        unlink(path, **more)

    monkeypatch.setattr(Path, "unlink", unlinked)
    try:
        with pytest.raises(KeyboardInterrupt), OwnList(tmp_path / "data" / "indexes").saving() as begin:
            half.write_text(ONE["ssn"])
            begin(half.name)
            raise KeyboardInterrupt
        config = container.config_store.read()
        config.data_policy.show_original_pages = False
        container.apply_config(config, persist=lambda: container.config_store.write(config))
        engine = container.retrieval_engine
        assert engine.wait_for_models(20) and engine.old_files_left and _in_index(container)
        locked.clear()
        _until(lambda: not engine.old_files_left)
        assert not half.exists()
    finally:
        container.close()


def test_an_old_index_that_cannot_be_read_is_tried_again(tmp_path) -> None:
    (tmp_path / "disk").mkdir()
    (tmp_path / "indexes").symlink_to(tmp_path / "disk", target_is_directory=True)
    index = IndexPersistence(tmp_path / "indexes")
    saved = IndexMetadata(corpus_version="v", config_hash="c", chunk_count=1, created_at=1.0)
    index.save_dense_index("default", np.ones((1, 4), dtype=np.float32), [("a", Chunk("Alpha", 0, 0, 5))], saved)
    metadata = tmp_path / "disk" / "default_metadata.json"
    metadata.chmod(0)
    try:
        index.delete_index("default")
        with pytest.raises(PermissionError):
            index.delete_marked()
    finally:
        metadata.chmod(0o600)
    index.delete_marked()
    assert not list((tmp_path / "disk").iterdir())


def test_a_later_start_keeps_the_answers_kept_since(tmp_path, monkeypatch) -> None:
    _reads(monkeypatch)
    _old_folder(tmp_path, embedding_model="test")
    container = _start(tmp_path)
    assert container.retrieval_engine.wait_for_models(20) and not container.retrieval_engine.old_files_left
    get_disk_query_cache().set("weekday", {"answer": "Tuesday", "chunks": []})
    container.close()
    container = _start(tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(20)
        assert get_disk_query_cache().stats()["total_entries"] == 1
    finally:
        container.close()


def test_a_broken_search_model_does_not_keep_old_files(tmp_path, monkeypatch) -> None:
    model = _reads(monkeypatch)
    _old_folder(tmp_path, embedding_model="test")
    get_disk_embedding_cache().set("an old text", [1.0, 2.0], "test")

    def broken(*_args: Any, **_more: Any) -> None:
        raise ValueError("broken")

    model.encode = broken
    container = _start(tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(20) and not container.retrieval_engine.old_files_left
        assert get_disk_embedding_cache().get("an old text", "test") is None
    finally:
        container.close()


@pytest.mark.parametrize("masked", [False, True])
def test_a_document_that_cannot_be_split_is_named_and_the_others_are_found(tmp_path, monkeypatch, masked) -> None:
    _reads(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=masked, embedding_model="test")
    container.close()
    for path in (tmp_path / "data" / "indexes").iterdir():
        path.unlink()
    real = hybrid_retrieval.cut_passages

    def cut(doc: Any, *args: Any) -> Any:
        if doc.id == "letter":
            raise ValueError("too deep")
        return real(doc, *args)

    monkeypatch.setattr(hybrid_retrieval, "cut_passages", cut)
    container = _start(tmp_path)
    try:
        engine, client = container.retrieval_engine, _client(container)
        assert engine.wait_for_models(20) and engine.preparing() is None
        for question in ("Who handles payroll?", "Payroll closes when?"):
            found = client.post("/query", headers=GUEST, json={"question": question})
            assert found.status_code == 200 and found.json()["chunks"]
        letter = container.document_store.get("letter")
        assert letter.metadata["processing_status"] == "error"
        assert letter.metadata["processing_error"] == "Couldn't be split into passages: too deep"
        status = json.loads(asyncio.run(layer.Layer(container).answer("status", {}, "guest", lambda *_: None))[1])
        assert [one["document_id"] for one in status["failed"]] == ["letter"]
        assert {doc_id for doc_id, _ in engine._chunks} >= {doc.id for doc in container.document_store.list() if doc.text.strip()} - {"letter"}
        monkeypatch.setattr(hybrid_retrieval, "cut_passages", real)
        engine.build()
        letter = container.document_store.get("letter")
        assert letter.metadata["processing_status"] == "ready" and not letter.metadata["processing_error"] and engine._doc_slots["letter"]
    finally:
        container.close()


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("change", ["start", "deletion", "new document"])
def test_a_document_is_only_ready_once_its_passages_are_in_the_index(tmp_path, monkeypatch, change, masked) -> None:
    _reads(monkeypatch)
    words = ("maple", "birch", "cedar", "aspen", "larch", "alder", "hazel")
    documents = [Document(word, f"About {word}", f"The {word} stands in row {n} of the garden.", {}) for n, word in enumerate(words)]
    container = _open(tmp_path, documents[:6], masked=masked, embedding_model="test")
    container.close()
    for path in (tmp_path / "data" / "indexes").iterdir():
        path.unlink()
    real, broken, tried = hybrid_retrieval.cut_passages, threading.Event(), []
    broken.set()

    def cut(doc: Any, *args: Any) -> Any:
        tried.append(doc.id)
        if doc.id == "aspen" and broken.is_set():
            raise ValueError("too deep")
        return real(doc, *args)

    def state() -> tuple[str, bool]:
        assert container.retrieval_engine.wait_for_models(20)
        found = _client(container).post("/query", headers=GUEST, json={"question": "What stands in the rows of the garden?"}).json()["chunks"]
        in_index = "aspen" in {doc_id for doc_id, _ in container.retrieval_engine._chunks}
        assert in_index == any("The aspen stands" in json.dumps(chunk) for chunk in found)
        return container.document_store.get("aspen").metadata.get("processing_status"), in_index

    monkeypatch.setattr(hybrid_retrieval, "cut_passages", cut)
    container = _start(tmp_path)
    try:
        assert state() == ("error", False)
        container.close()
        tried.clear()
        if change == "start":
            broken.clear()
        container = _start(tmp_path)
        assert state() == (("ready", True) if change == "start" else ("error", False))
        assert set(tried) == {"aspen"}  # The others are read from the saved index.
        assert _client(container).delete("/documents/birch", headers=OWNER).status_code in (200, 204)
        assert state() == (("ready", True) if change == "start" else ("error", False))
        broken.clear()
        if change == "deletion":
            assert _client(container).delete("/documents/cedar", headers=OWNER).status_code in (200, 204)
        elif change == "new document":
            container.document_store.upsert(documents[6])
            container.retrieval_engine.index_documents([documents[6]])
        assert state() == ("ready", True)
        container.close()
        tried.clear()
        container = _start(tmp_path)
        assert state() == ("ready", True) and not tried
    finally:
        container.close()


def test_what_was_kept_while_masking_was_off_goes_after_a_stop(tmp_path, monkeypatch) -> None:
    _reads(monkeypatch)
    _open(tmp_path, _library(ONE), embedding_model="test").close()
    container = _start(tmp_path)

    def kept() -> set[bytes]:
        return {bytes(row[0]) if isinstance(row[0], bytes) else row[0] for row in get_disk_embedding_cache()._get_conn().execute("SELECT key FROM embeddings")}

    def turn(shows: bool) -> None:
        config = container.config_store.read()
        config.data_policy.show_original_pages = shows
        container.apply_config(config, persist=lambda: container.config_store.write(config))

    def full(_leftovers: Leftovers) -> None:
        raise OSError("Input/output error")

    try:
        engine = container.retrieval_engine
        assert engine.wait_for_models(20) and not engine.old_files_left
        masked = kept()
        with monkeypatch.context() as failing:
            failing.setattr(Leftovers, "expect", full)
            with pytest.raises(OSError):
                turn(True)
        assert engine.masks and not container.config_store.read().data_policy.show_original_pages and kept() == masked
        turn(True)
        assert engine.wait_for_models(20)
        container.orchestrator._provider = container.orchestrator._planner._provider = Model()
        get_disk_query_cache().clear()
        assert _client(container).post("/query", headers=GUEST, json={"question": "Who handles payroll?"}).json()["chunks"]
        old = kept() - masked
        assert old and get_disk_query_cache().stats()["total_entries"] == 1
        gate = Gate(monkeypatch)
        turn(False)
        _until(lambda: engine._index_building)
        monkeypatch.setattr(engine, "save_index", lambda *_: False)
        container.close(seconds=0.01)
        gate.let()
        for _ in range(2):
            container = _start(tmp_path)
            assert container.retrieval_engine.masks and container.retrieval_engine.wait_for_models(20)
            assert not container.retrieval_engine.old_files_left
            assert not old & kept() and get_disk_query_cache().stats()["total_entries"] == 0
            container.close()
    finally:
        container.close()


@pytest.mark.parametrize("reason", ["masking was changed", "there are many by now"])
def test_status_says_at_once_how_far_it_is(tmp_path, monkeypatch, reason) -> None:
    documents = _library(ONE)
    monkeypatch.setattr(layer, "_FEW", len(documents))
    if reason == "masking was changed":
        container, gate = _open(tmp_path, documents, masked=False), Gate(monkeypatch)
        config = container.config_store.read()
        config.data_policy.show_original_pages = False
        container.apply_config(config, persist=lambda: container.config_store.write(config))
    else:
        _old_folder(tmp_path)
        gate = Gate(monkeypatch)
        container = _start(tmp_path)
    try:
        _until(lambda: container.retrieval_engine.preparing().total == len(documents))
        if reason != "masking was changed":
            container.document_store.upsert(Document("late", "Late", "This one came later.", {}))
        began = time.monotonic()
        code, _ = asyncio.run(layer.Layer(container).answer("status", {}, "guest", lambda *_: None))
        assert code == NOT_READY and time.monotonic() - began < 3
    finally:
        gate.let()
        container.close()


def test_one_thread_tidies_however_often_masking_is_changed(tmp_path, monkeypatch) -> None:
    def tidying() -> int:
        return sum(thread.name == "autorag-tidy" for thread in threading.enumerate())

    container = _open(tmp_path, _library(ONE), masked=False)
    full, clear = threading.Event(), DiskQueryCache.clear
    full.set()

    def cleared(cache: DiskQueryCache) -> None:
        if full.is_set():
            raise sqlite3.OperationalError("database or disk is full")
        clear(cache)

    try:
        engine, before = container.retrieval_engine, tidying()
        monkeypatch.setattr(DiskQueryCache, "clear", cleared)
        for turn in range(9):
            config = container.config_store.read()
            config.data_policy.show_original_pages = turn % 2 == 1
            container.apply_config(config, persist=lambda config=config: container.config_store.write(config))
            assert engine.wait_for_models(20)
            assert tidying() <= before + 1
        assert engine.old_files_left and tidying() == before + 1
        full.clear()
        _until(lambda: not engine.old_files_left)
        _until(lambda: tidying() == before)
    finally:
        container.close()


def test_with_nothing_to_say_answers_have_no_field_for_it(tmp_path) -> None:
    container = _open(tmp_path, _library(ONE), masked=False)
    try:
        client = _client(container)
        replies = [client.post("/query", headers=GUEST, json={"question": "Who handles payroll?"}),
                   client.post("/query/stream", headers=GUEST, json={"question": "Who handles payroll?"}),
                   client.post("/evaluation", headers=OWNER, json={"name": "one", "questions": ["Who handles payroll?"]}),
                   client.get("/documents/preparing", headers=GUEST)]
        assert all(reply.status_code == 200 for reply in replies)
        assert not any("not_ready" in reply.text or "old_files_left" in reply.text for reply in replies)
    finally:
        container.close()


def _hash(text: str) -> bytes:
    return hashlib.sha256(text.encode()).hexdigest()[:32].encode()


@pytest.mark.parametrize("while_running", [False, True])
def test_nothing_made_from_the_stored_texts_stays_on_the_disk(tmp_path, monkeypatch, while_running) -> None:
    model, data = _reads(monkeypatch), tmp_path / "data"
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test", raptor=True)
    engine = container.retrieval_engine
    assert engine.save_index()
    stored = {searched_text(chunk) for _, chunk in engine._chunks}
    client = _client(container)
    assert ONE["email"] in str(engine._trees["letter"].to_dict())
    assert client.post("/query", headers=GUEST, json={"question": "Who handles payroll?"}).json()["chunks"]
    vectors = get_disk_embedding_cache()
    vectors.set_rows(["Her number is 123-45-6789."], np.ones((1, 8), dtype=np.int8), "light")
    old_key = vectors._row_key("Her number is 123-45-6789.", "light")
    old = time.time() - 3600
    for name in OWN:
        (data / name).write_text(_as_written(name, json.dumps(ONE)))
        os.utime(data / name, (old, old))
    if while_running:
        config = container.config_store.read()
        config.data_policy.show_original_pages = False
        model.texts.clear()
        container.apply_config(config, persist=lambda: container.config_store.write(config))
        engine = container.retrieval_engine
    else:
        _show_pages(container, tmp_path, False)
        container.close()
        model.texts.clear()
        container = _start(tmp_path)
        engine = container.retrieval_engine
    try:
        assert engine.wait_for_models(30) and not engine._missing()
        kept = {searched_text(chunk) for _, chunk in engine._chunks}
        assert stored & kept and not (stored & kept) & set(model.texts)  # What didn't change is not read again.
    finally:
        container.close()
    from app.core.persistence import close_disk_caches
    close_disk_caches()
    gone = [value.encode() for value in VALUES] + [_hash(text) for text in stored - kept] + [old_key]
    # The documents themselves stay as they are.
    files = {path.relative_to(data).as_posix(): path.read_bytes() for path in data.rglob("*") if path.is_file() and not path.name.startswith("documents.db")}
    assert {name: [part for part in gone if part in held] for name, held in files.items() if any(part in held for part in gone)} == {}
    assert _hash(next(iter(stored & kept))) in files["embedding_cache.db"]
    assert not files.keys() & set(OWN)


def test_without_masking_kept_files_are_left_alone(tmp_path, monkeypatch) -> None:
    _reads(monkeypatch)
    container = _open(tmp_path, _library(ONE), masked=False, models=True, embedding_model="test")
    container.retrieval_engine.save_index()
    get_disk_embedding_cache().set("another text", [1.0, 2.0], "test")
    container.close()
    (tmp_path / "data" / "artifacts" / "graph_1.json").write_text("{}")
    container = _start(tmp_path)
    try:
        assert container.retrieval_engine.wait_for_models(20)
        assert get_disk_embedding_cache().get("another text", "test") == [1.0, 2.0]
        assert (tmp_path / "data" / "artifacts" / "graph_1.json").exists()
    finally:
        container.close()


def test_only_the_vectors_of_these_texts_are_kept(tmp_path) -> None:
    from app.core.persistence import CacheConfig

    vectors = DiskEmbeddingCache(CacheConfig(db_path=tmp_path / "vectors.db"))
    rows = np.arange(16, dtype=np.int8).reshape(2, 8)
    vectors.set_rows(["old", "new"], rows, "light")
    vectors.set_many(["old", "new"], [[1.0], [2.0]], model="light")
    vectors.keep_only(["new"], "light")
    vectors.leave_nothing_behind()
    assert list(vectors.get_rows(["old", "new"], "light", 8)) == ["new"]
    assert list(vectors.get_many(["old", "new"], model="light")) == ["new"]
    vectors.close()
