"""The app deletes only files that it wrote. Everything else in its data folder stays as it is."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from filelock import FileLock, Timeout

from app.core import artifact_builder, own_files, retention
from app.core.artifact_builder import ArtifactBuilder
from app.core.audit import AuditAction, get_audit_log
from app.core.chunking import Chunk
from app.core.decision_logger import RAGDecisionLogger, get_decision_logger
from app.core.documents import Document
from app.core.gatherer import EvidenceChunk
from app.core.hybrid_retrieval import HybridRetrievalEngine
from app.core.langextract_enricher import LangExtractEnricher
from app.core.own_files import LIST, OwnList, finish_deletions, not_deleted
from app.core.persistence import IndexMetadata, IndexPersistence
from app.main import app
from app.routers import ragfuzz_audit
from app.services import ServiceContainer, get_container

GRAPH = {"entities": {"Harbour": {"name": "Harbour", "type": "location", "description": "", "mentions": ["a-0"]}},
         "relationships": [], "chunk_documents": {"a-0": "a"}, "communities": []}
TREES = {"a": {"doc_id": "a", "node_count": 3}}
GONE = str(uuid.UUID(int=7))
FACTS = {"document_id": GONE, "title": "A", "created_at": "2026-12-01T00:00:00+00:00", "status": "ok", "profile": None, "model_source": None,
         "model_id": None, "provider": None, "entities_count": 0, "relations_count": 0, "claims_count": 0, "warnings_count": 0, "error": None,
         "synthetic_sections": [], "raw": {}}

# What versions up to 0.3.2 and this one left behind. None of it is in a list.
OLD = {
    "artifacts/graph_3.json": GRAPH, "artifacts/hierarchy_3.json": TREES,
    "artifacts/graph_1767150000.123456:4.json": GRAPH, "artifacts/hierarchy_1767150000.123456:4.json": TREES,
    "artifacts/graph_0.0:1:no-vectors:no-reranker.json": GRAPH, "artifacts/graph_updating:7.json": GRAPH, "artifacts/hierarchy_manual_trigger.json": {},
    "artifacts/.graph_1767150000.123456:4.json.a1b2c3_4.tmp": "half a gra",
    f"extractions/{GONE}.json": FACTS, "extractions/imported 7.json": {**FACTS, "document_id": "imported 7"},
    "indexes/.default_chunks.json.abcdefgh.tmp": "half", "indexes/.default_embeddings.npy.a_cdef12.tmp": "half",
}
# What others left there. Some have a name of the app or its content, never both.
OTHERS = {
    ".journal.tmp": "", "notes.json": {}, "artifacts/graph_notes.json": GRAPH, "artifacts/hierarchy_notes.json": TREES, "artifacts/graph-3.json": GRAPH,
    "artifacts/graph_4.json": {"nodes": [], "links": []}, "artifacts/graph_5.json": {**GRAPH, "mine": 1}, "artifacts/graph_6.json": "not json",
    "artifacts/graph_7.json": {**GRAPH, "entities": {"a": {"name": "a", "type": []}}}, "artifacts/hierarchy_4.json": {"a": {"node_count": 3}},
    "artifacts/graph_1.5:2:notes.json": GRAPH, "artifacts/graph_3.json.bak": GRAPH, "artifacts/Graph_3.json.old": GRAPH,
    "artifacts/graph_8.json": "[" * 100_000, "artifacts/.graph_notes.json.abcdefgh.tmp": "", "artifacts/.graph_3.json.ABCDEFGH.tmp": "",
    "artifacts/.graph_3.json.abcdefg.tmp": "", "artifacts/.foreign.tmp": "",
    "extractions/notes.json": {"title": "mine"}, "extractions/other name.json": FACTS, f"extractions/{uuid.UUID(int=8)}.json": {"title": "mine"},
    f"extractions/{uuid.UUID(int=9)}.json": {**FACTS, "document_id": str(uuid.UUID(int=9)), "mine": 1}, "extractions/list.json": [],
    "indexes/.default_notes.tmp": "", "indexes/.default_notes.json.abcdefgh.tmp": "", "indexes/.default_chunks.json.a.tmp": "",
    "indexes/default_notes.json": "", "rag_training_logs/gate_decisions_notes.jsonl": "", "rag_training_logs/mine_20260101_120000.jsonl": "",
}


def _fill(data: Path, files: dict) -> None:
    for name, content in files.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_text(content if isinstance(content, str) else json.dumps(content, indent=2, sort_keys=True))


def _links_and_folders(data: Path) -> None:
    """Links and folders with names that the app gives, all outside of what it wrote."""
    kept = data.parent / "elsewhere"
    kept.mkdir()
    (kept / "graph.json").write_text(json.dumps(GRAPH))
    (kept / "facts.json").write_text(json.dumps({**FACTS, "document_id": str(uuid.UUID(int=10))}))
    for name, target in (("artifacts/graph_90.json", "graph.json"), (f"extractions/{uuid.UUID(int=10)}.json", "facts.json"),
                         ("indexes/.default_trees.json.abcdefgh.tmp", "graph.json"), ("rag_training_logs/gate_decisions_20260101_120000.jsonl", "graph.json")):
        (data / name).symlink_to(kept / target)
    for name in ("artifacts/hierarchy_91.json", f"extractions/{uuid.UUID(int=11)}.json", "indexes/.default_graph.json.abcdefgh.tmp"):
        (data / name).mkdir()
        (data / name / "inside.json").write_text(json.dumps(GRAPH))


def _held(folder: Path) -> dict[str, tuple[bool, bytes]]:
    """Everything that the app has no business with, as it is."""
    mine = {"config.json", "documents.db", "documents.db-wal", "documents.db-shm"}
    return {name: (path.is_symlink(), path.read_bytes()) for path in folder.rglob("*")
            if path.is_file() and (name := path.relative_to(folder).as_posix()) not in mine
            and (name in OTHERS or path.is_symlink() or "elsewhere" in name or path.name == "inside.json")}


def _listed(data: Path) -> list[str]:
    return [line.split(" ", 1)[1] for line in (data / LIST).read_text().splitlines() if line]


@pytest.mark.parametrize("what", ["one", "all", "new index"])
def test_only_the_files_of_the_app_go(tmp_path, monkeypatch, what) -> None:
    container = ServiceContainer(base_path=tmp_path / "data")
    data = tmp_path / "data"
    monkeypatch.setitem(app.dependency_overrides, get_container, lambda: container)
    try:
        for name in ("First", "Second"):
            container.ingest.ingest_text(name, f"{name}: the harbour crane was painted green in May.", sync=True)
        doc_id = container.document_store.list()[0].id
        _fill(data, {**OLD, **OTHERS, f"extractions/{doc_id}.json": {**FACTS, "document_id": doc_id}})
        _links_and_folders(data)
        before, elsewhere = _held(data), _held(tmp_path / "elsewhere")
        assert len(before) == len(OTHERS) + 7
        client = TestClient(app)
        if what == "one":
            assert client.delete(f"/documents/{doc_id}").status_code < 300
            gone = [name for name in OLD if not name.startswith("extractions/")] + [f"extractions/{doc_id}.json"]
        elif what == "all":
            assert client.delete("/documents").status_code < 300
            gone = [*OLD, f"extractions/{doc_id}.json"]
        else:
            container.retrieval_engine.build()
            gone = [name for name in OLD if name.startswith("indexes/")]
        assert _held(data) == before and _held(tmp_path / "elsewhere") == elsewhere
        assert [name for name in gone if (data / name).exists()] == []
    finally:
        container.close()


def test_what_is_in_the_list_goes_whatever_it_holds(tmp_path) -> None:
    facts = LangExtractEnricher(tmp_path)
    for number in range(3):
        facts.persist_artifact(str(uuid.UUID(int=number)), {"status": "ok"})
    builder = ArtifactBuilder(tmp_path / "artifacts")
    builder._own.note("graph_1767150000.5:2.json", "cut off in the middle")
    (tmp_path / "artifacts" / "graph_1767150000.5:2.json").write_text("cut off in the mid")
    assert len(_listed(tmp_path)) == 4
    facts.delete_artifact(str(uuid.UUID(int=0)))
    assert len(_listed(tmp_path)) == 3 and len(list((tmp_path / "extractions").iterdir())) == 2
    facts.delete_all_artifacts()
    builder.reset()
    assert (tmp_path / LIST).read_text() == "" and not [*(tmp_path / "extractions").iterdir(), *(tmp_path / "artifacts").iterdir()]


def test_the_builder_puts_its_files_into_the_list_first(tmp_path, monkeypatch) -> None:
    from app.core import artifact_builder

    def killed(path: Path, _text: str) -> None:
        assert f"artifacts/{path.name}" in (tmp_path / LIST).read_text()
        raise OSError("killed before it was written")

    monkeypatch.setattr(artifact_builder, "_atomic_write_text", killed)
    builder = ArtifactBuilder(tmp_path / "artifacts")
    chunk = EvidenceChunk(id="a-0", title="A", snippet="The harbour crane was painted green.", score=1.0, doc_id="a")
    asyncio.run(builder._build_hierarchy_async([chunk], None, "1767150000.5:2"))
    assert _listed(tmp_path) == ["artifacts/hierarchy_1767150000.5:2.json"]
    builder.reset()
    assert (tmp_path / LIST).read_text() == ""


@pytest.mark.parametrize("damage", ["gone", "garbage", "cut", "forged", "folder", "link", "locked"])
def test_a_damaged_list_deletes_no_more_and_stops_nothing(tmp_path, damage) -> None:
    facts, listed = LangExtractEnricher(tmp_path), tmp_path / LIST
    builder = ArtifactBuilder(tmp_path / "artifacts")
    ours = str(uuid.UUID(int=1))
    facts.persist_artifact(ours, {**FACTS, "document_id": ours})
    _fill(tmp_path, OTHERS)
    text = listed.read_bytes()
    listed.unlink()
    if damage == "garbage":
        listed.write_bytes(os.urandom(5000))
    elif damage == "cut":
        listed.write_bytes(text[:-9])
    elif damage == "forged":
        listed.write_text("\n".join(f"+{'0' * 64} {name}" for name in ["../elsewhere", "/etc/hosts", ".", "", "extractions/", *(name for name in OTHERS if "0000" not in name and name not in {
            "artifacts/graph_4.json", "artifacts/graph_5.json", "artifacts/graph_6.json", "artifacts/graph_7.json", "artifacts/graph_8.json",
            "artifacts/hierarchy_4.json"})]))
    elif damage == "folder":
        listed.mkdir()
    elif damage == "link":
        (tmp_path / "mine.txt").write_text("extractions/notes.json\n")
        listed.symlink_to(tmp_path / "mine.txt")
    elif damage == "locked":
        listed.write_bytes(text)
        listed.chmod(0)
    try:
        before = _held(tmp_path)
        facts.persist_artifact(str(uuid.UUID(int=2)), {**FACTS, "document_id": str(uuid.UUID(int=2))})
        facts.delete_all_artifacts()
        builder.reset()
        assert _held(tmp_path) == before
        assert not (tmp_path / "extractions" / f"{ours}.json").exists()
        assert damage != "link" or (tmp_path / "mine.txt").read_text() == "extractions/notes.json\n"
    finally:
        if damage == "locked":
            listed.chmod(0o600)


@pytest.mark.parametrize("folder", ["artifacts", "extractions", "indexes", "rag_training_logs"])
def test_in_a_linked_folder_what_is_in_no_list_stays(tmp_path, folder) -> None:
    data, elsewhere = tmp_path / "data", tmp_path / "elsewhere"
    data.mkdir()
    elsewhere.mkdir()
    _fill(elsewhere, {name.split("/")[1]: content for name, content in OLD.items()})
    _fill(elsewhere, {"default_graph.json": GRAPH, "gate_decisions_20260101_120000.jsonl": ""})
    (data / folder).symlink_to(elsewhere, target_is_directory=True)
    before = {path.name: path.read_bytes() for path in elsewhere.iterdir()}
    ArtifactBuilder(data / "artifacts").reset()
    LangExtractEnricher(data).delete_all_artifacts()
    IndexPersistence(data / "indexes").delete_index("default")
    RAGDecisionLogger(data / "rag_training_logs").clear()
    assert {path.name: path.read_bytes() for path in elsewhere.iterdir()} == before


def test_the_log_names_what_stays(tmp_path, caplog) -> None:
    _fill(tmp_path, OTHERS)
    with caplog.at_level(logging.WARNING):
        ArtifactBuilder(tmp_path / "artifacts").reset()
        IndexPersistence(tmp_path / "indexes").delete_index("default")
    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 2 and "graph_notes.json" in lines[0] and ".default_notes.tmp" in lines[1]


FOLDERS = ("artifacts", "extractions", "indexes", "rag_training_logs")


@contextmanager
def _installation(data: Path, shared: Path):
    """An installation whose folders are links to another place."""
    data.mkdir(exist_ok=True)
    for folder in FOLDERS:
        (shared / folder).mkdir(parents=True, exist_ok=True)
        if not (data / folder).is_symlink():
            (data / folder).symlink_to(shared / folder, target_is_directory=True)
    container = ServiceContainer(base_path=data)
    app.dependency_overrides[get_container] = lambda: container
    try:
        yield container, TestClient(app)
    finally:
        app.dependency_overrides.pop(get_container, None)
        container.close()


def _write_all_kinds(container: ServiceContainer, name: str) -> str:
    """A document of this name, and every file that the app makes from it."""
    container.ingest.ingest_text(name, f"{name}: the harbour crane was painted green in May.", sync=True)
    doc = container.document_store.list()[-1]
    container.ingest._persist_langextract_artifact(doc.id, name, {"status": "ok", "raw": {"text": name}}, doc)
    builder = container.orchestrator._artifact_builder
    graph = json.dumps({**GRAPH, "chunk_documents": {"a-0": doc.id}, "entities": {name: {"name": name, "type": "location"}}})
    for version in ("manual_trigger", container.retrieval_engine.get_corpus_version()):
        builder._own.note(f"graph_{version}.json", graph)
        (builder._persist_path / f"graph_{version}.json").write_text(graph)
    logs = get_decision_logger()
    logs.log_gate_decision(name, "retrieve", 1.0, name)
    logs.flush()
    index = container.retrieval_engine._get_persistence()
    saved = IndexMetadata(corpus_version=name, config_hash="c", chunk_count=1, created_at=time.time())
    index.save_dense_index("default", np.full((1, 4), ord(name[0]), dtype=np.float32), [(doc.id, Chunk(name, 0, 0, len(name)))], saved)
    index.save_graph("default", json.loads(graph), saved)
    return doc.id


def _files(shared: Path) -> dict[str, bytes]:
    return {path.relative_to(shared).as_posix(): path.read_bytes() for path in shared.rglob("*") if path.is_file()}


@pytest.mark.parametrize("what", ["one", "all"])
@pytest.mark.parametrize("earlier_version", [False, True])
def test_two_installations_in_one_place_keep_their_own_files(tmp_path, monkeypatch, what, earlier_version) -> None:
    monkeypatch.setattr(HybridRetrievalEngine, "_save_index", lambda *_: False)  # Saving puts this installation's index in place of any other.
    shared, clock = tmp_path / "shared", iter(range(100))
    monkeypatch.setattr(RAGDecisionLogger, "flush", _flush_at(clock))
    with _installation(tmp_path / "a", shared) as (container, _):
        doc_id = _write_all_kinds(container, "Alpha")
        (tmp_path / "a" / LIST).unlink() if earlier_version else None
    first = _files(shared)
    assert len(first) == 9
    with _installation(tmp_path / "b", shared) as (container, _):
        _write_all_kinds(container, "Bravo")
    others = {name: held for name, held in _files(shared).items() if first.get(name) != held}
    assert len(others) == 9
    _fill(shared, {"artifacts/graph_notes.json": GRAPH, "indexes/default_notes.json": ""})
    with _installation(tmp_path / "a", shared) as (container, client):
        reply = client.delete(f"/documents/{doc_id}" if what == "one" else "/documents")
        left = _files(shared)
        logs = len([name for name in left if name.startswith("rag_")])
        assert logs == 1 + earlier_version
        assert (reply.status_code, reply.json()) == (200, {"message": (
            f"{logs} log file{'s' if logs > 1 else ''} with questions stayed in rag_training_logs. That folder is a link, and the app can't tell "
            "whether this installation wrote them. Delete them there if they're yours.")})
        notes = {"artifacts/graph_notes.json", "indexes/default_notes.json"}
        assert {name: left[name] for name in others} == others and notes <= left.keys()
        # A log of an earlier version says nothing of whose it is.
        assert [name for name in left.keys() - others.keys() - notes if not (earlier_version and name.startswith("rag_"))] == []


@pytest.mark.parametrize("way", ["one", "all", "demo", "poison", "purge"])
def test_every_way_to_delete_says_what_stayed(tmp_path, monkeypatch, way) -> None:
    monkeypatch.setenv("AUTORAG_RAGFUZZ_ENABLED", "true")
    monkeypatch.delenv("AUTORAG_RAGFUZZ_SECRET", raising=False)
    monkeypatch.setattr(ragfuzz_audit, "_is_production_env", lambda: False)
    retention.resume()
    routes = {"demo": "/onboarding/demo", "poison": "/rag/audit/poison/a", "one": "/documents/a", "all": "/documents"}
    with _installation(tmp_path / "a", tmp_path / "shared") as (container, client):
        log = tmp_path / "shared" / "rag_training_logs" / "gate_decisions_20250101_120000.jsonl"
        log.write_text("{}")
        store = container.document_store
        store.upsert(Document("a", "A", "The crane stands on the quay.", {"demo_corpus": "true", "_ragfuzz_poison": "true"}))
        store._conn.execute("UPDATE documents SET text_stored_at = 1")
        store._conn.commit()
        if way == "purge":
            left = client.post("/retention/purge?dry_run=false").json()["result"]["not_deleted"]
        else:
            left = client.delete(routes[way]).json()["message"]
        assert store.list() == [] and log.exists()
        assert left.startswith("1 log file with questions stayed in rag_training_logs.")
        assert left in [entry.details.get("not_deleted") for entry in get_audit_log().query(action=AuditAction.DELETE)]


def _flush_at(clock):
    flush = RAGDecisionLogger.flush

    def at(self) -> None:
        class Then(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 1, 12, 0, tzinfo=tz) + timedelta(seconds=next(clock))

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("app.core.decision_logger.datetime", Then)
            flush(self)
    return at


@pytest.mark.parametrize("what", ["one", "all"])
def test_what_is_on_a_disk_that_is_away_goes_at_the_next_start_with_it(tmp_path, what) -> None:
    shared, away = tmp_path / "shared", tmp_path / "away"
    with _installation(tmp_path / "a", shared) as (container, client):
        doc_id = _write_all_kinds(container, "Alpha")
        _fill(shared, {"artifacts/graph_notes.json": GRAPH})
        assert len(_files(shared)) == 10
        shared.rename(away)
        reply = client.delete(f"/documents/{doc_id}" if what == "one" else "/documents")
        assert reply.status_code == 200 and not container.document_store.list()
        assert reply.json() == {"message": "The app's own files in artifacts and extractions and indexes and rag_training_logs couldn't be removed "
                                           "because that disk isn't connected; the app removes those in its list the next time it starts with the disk. "
                                           "Files of earlier versions are not in the list and can stay there, so look there yourself."}
        assert len(_files(away)) == 10
    away.rename(shared)
    with _installation(tmp_path / "a", shared):
        assert _files(shared).keys() == {"artifacts/graph_notes.json"}
        assert _listed(tmp_path / "a") == []


@pytest.mark.parametrize("load", [False, True])
def test_a_loaded_index_in_a_linked_folder_is_this_installations(tmp_path, load) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "indexes").symlink_to(tmp_path / "shared", target_is_directory=True)
    saved = IndexMetadata(corpus_version="v", config_hash="c", chunk_count=1, created_at=1.0)
    trees = {"a": {"doc_id": "a"}}
    IndexPersistence(tmp_path / "shared").save_dense_index("default", np.ones((1, 4), dtype=np.float32), [("a", Chunk("Alpha", 0, 0, 5))], saved)
    _fill(tmp_path, {"shared/default_trees.json": trees, "shared/default_trees_metadata.json": {**saved.to_dict(), "corpus_version": "before"}})
    index = IndexPersistence(tmp_path / "indexes")
    if load:
        index.take_over("default", "v")
    index.delete_index("default")
    kept = {"default_trees.json", "default_trees_metadata.json"}
    assert {path.name for path in (tmp_path / "shared").iterdir()} == kept | (set() if load else {
        "default_chunks.json", "default_embeddings.npy", "default_metadata.json"})


def test_a_loaded_index_goes_whole_although_the_list_has_an_earlier_one(tmp_path) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "indexes").symlink_to(tmp_path / "shared", target_is_directory=True)
    index = IndexPersistence(tmp_path / "indexes")
    for number, by in enumerate((index, IndexPersistence(tmp_path / "shared"))):
        saved = IndexMetadata(corpus_version="v", config_hash="c", chunk_count=1, created_at=float(number))
        by.save_dense_index("default", np.full((1, 4), number + 1, dtype=np.float32), [("a", Chunk(f"Alpha {number}", 0, 0, 7))], saved)
        by.save_graph("default", {**GRAPH, "number": number}, saved)
    index.take_over("default", "v")
    index.delete_index("default")
    assert not list((tmp_path / "shared").iterdir())
    assert _listed(tmp_path) == []


def test_a_half_written_file_of_another_installation_stays(tmp_path) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "extractions").symlink_to(tmp_path / "shared", target_is_directory=True)
    enricher = LangExtractEnricher(data_dir=tmp_path)
    ours, theirs = (tmp_path / "shared" / f".imported 7.json.{by}.tmp" for by in ("aaaaaaaa", "bbbbbbbb"))
    for path in (ours, theirs):
        path.write_text("{")
    enricher._own._list._add(ours.name, "0" * 64)
    enricher.delete_artifact("imported 7")
    assert list((tmp_path / "shared").iterdir()) == [theirs]
    assert _listed(tmp_path) == []


def test_a_delete_fails_when_it_cannot_note_what_is_left_on_a_disk_that_is_away(tmp_path, monkeypatch) -> None:
    shared, away = tmp_path / "shared", tmp_path / "away"
    with _installation(tmp_path / "a", shared) as (container, _):
        _write_all_kinds(container, "Alpha")
        shared.rename(away)

        def full(*_args) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        client = TestClient(app, raise_server_exceptions=False)
        with monkeypatch.context() as patch:
            patch.setattr("app.core.persistence._atomic_write_text", full)
            assert client.delete("/documents").status_code == 500
        assert client.delete("/documents").status_code == 200  # With room again, the same call writes it down.
    away.rename(shared)
    with _installation(tmp_path / "a", shared):
        assert _files(shared) == {}


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
@pytest.mark.parametrize("linked", [False, True])
def test_a_facts_file_from_another_kind_of_computer_goes(tmp_path, line_end, linked) -> None:
    folder = tmp_path / "data" / "extractions"
    folder.parent.mkdir()
    (tmp_path / "shared").mkdir()
    folder.symlink_to(tmp_path / "shared", target_is_directory=True) if linked else folder.mkdir()
    (folder / f"{GONE}.json").write_bytes(json.dumps(FACTS, indent=2, sort_keys=True).replace("\n", line_end).encode())
    facts = LangExtractEnricher(data_dir=tmp_path / "data")
    facts.take_over(lambda: {GONE})
    facts.delete_artifact(GONE)
    assert list(folder.iterdir()) == []


def test_many_logs_are_checked_against_the_list_read_once(tmp_path, monkeypatch) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "rag_training_logs").symlink_to(tmp_path / "shared", target_is_directory=True)
    logs, lines, read = RAGDecisionLogger(tmp_path / "rag_training_logs"), OwnList._lines, []
    monkeypatch.setattr(OwnList, "_lines", lambda own: read.append(own) or lines(own))

    def reads(count: int) -> int:
        for second in range(count):
            name = f"gate_decisions_20260101_1200{second:02}.jsonl"
            (tmp_path / "shared" / name).write_text("{}")
            logs._own.note(name, b"{}")
        read.clear()
        assert len(logs.files_before(datetime.now(UTC))) == count and logs.what_stays() is None and logs.clear() == count
        return len(read)

    assert reads(2) == reads(30)


def test_two_installations_that_log_in_the_same_second_take_two_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(RAGDecisionLogger, "flush", _flush_at(iter([0] * 4)))
    (tmp_path / "shared").mkdir()
    loggers = {}
    for name in ("Alpha", "Bravo"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "rag_training_logs").symlink_to(tmp_path / "shared", target_is_directory=True)
        loggers[name] = RAGDecisionLogger(tmp_path / name / "rag_training_logs")
    for name, logger in (*loggers.items(), *loggers.items()):
        logger.log_gate_decision(name, "retrieve", 1.0, name)
        logger.flush()
    held = sorted((path.read_text().count("Alpha"), path.read_text().count("Bravo")) for path in (tmp_path / "shared").iterdir())
    assert [bool(alpha) + bool(bravo) for alpha, bravo in held] == [1, 1]
    assert loggers["Alpha"].clear() == 1
    assert [("Alpha" in path.read_text(), "Bravo" in path.read_text()) for path in (tmp_path / "shared").iterdir()] == [(False, True)]
    assert loggers["Bravo"].clear() == 1


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can read everything")
def test_a_file_that_cannot_be_read_at_the_start_goes_at_a_later_one(tmp_path) -> None:
    shared, away = tmp_path / "shared", tmp_path / "away"
    with _installation(tmp_path / "a", shared) as (container, client):
        _write_all_kinds(container, "Alpha")
        shared.rename(away)
        assert client.delete("/documents").status_code == 200
    away.rename(shared)
    locked = [next((shared / "artifacts").iterdir()), next((shared / "extractions").iterdir()), shared / "indexes" / "default_metadata.json"]
    for path in locked:
        path.chmod(0)
    with _installation(tmp_path / "a", shared):
        assert set(locked) <= {path for path in shared.rglob("*") if path.is_file()}
    for path in locked:
        path.chmod(0o600)
    with _installation(tmp_path / "a", shared):
        assert _files(shared) == {} and _listed(tmp_path / "a") == []


@pytest.mark.parametrize("linked", [False, True])
def test_a_strangers_big_file_is_not_read(tmp_path, monkeypatch, linked) -> None:
    folders = {name: tmp_path / "data" / name for name in ("artifacts", "extractions")}
    for name, folder in folders.items():
        folder.parent.mkdir(exist_ok=True)
        (tmp_path / "shared" / name).mkdir(parents=True)
        folder.symlink_to(tmp_path / "shared" / name, target_is_directory=True) if linked else folder.mkdir()
        for stranger in ("backup.bin", "graph_backup.json", "backup.json"):
            (folder / stranger).write_text('{"rows": [1, 2, 3]}')
    read, read_bytes = [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: read.append(path.name) or read_bytes(path))
    builder, facts = ArtifactBuilder(str(folders["artifacts"])), LangExtractEnricher(data_dir=tmp_path / "data")
    for owner in (builder, facts):
        owner.take_over(lambda: {"a"})
    builder.reset()
    facts.delete_all_artifacts()
    assert not {"backup.bin", "graph_backup.json", "backup.json"} & set(read)
    assert all(len(list(folder.iterdir())) == 3 for folder in folders.values())


@contextmanager
def _full_disk(monkeypatch):
    """Only the list of own files, which is on another disk, can still be written."""
    class Full:
        def __init__(self, file) -> None:
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *_) -> None:
            self.file.close()

        def write(self, text) -> None:
            self.file.write(text[:20])
            raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        fdopen = os.fdopen
        patch.setattr(os, "fdopen", lambda fd, mode="r", *args, **kwargs: fdopen(fd, mode) if mode == "ab" else Full(fdopen(fd, mode)))
        yield


@pytest.mark.parametrize("linked", [False, True])
def test_a_facts_file_that_was_not_written_whole_leaves_nothing(tmp_path, monkeypatch, linked) -> None:
    folder = tmp_path / "data" / "extractions"
    folder.parent.mkdir()
    (tmp_path / "shared").mkdir()
    folder.symlink_to(tmp_path / "shared", target_is_directory=True) if linked else folder.mkdir()
    facts = LangExtractEnricher(data_dir=tmp_path / "data")

    with _full_disk(monkeypatch), pytest.raises(OSError):
        facts.persist_artifact(GONE, FACTS)
    assert list(folder.iterdir()) == []
    if linked:  # As a save does it. A name that isn't in the list can be another installation's.
        facts._own._list._add(f".{GONE}.json.abcdefgh.tmp", "0" * 64)
    (folder / f".{GONE}.json.abcdefgh.tmp").write_text("half")
    (folder / f".{GONE}.json.notes.tmp").write_text("")
    facts.delete_artifact(GONE)
    assert [path.name for path in folder.iterdir()] == [f".{GONE}.json.notes.tmp"]


def test_another_process_waits_while_the_list_changes(tmp_path, monkeypatch) -> None:
    own, other = OwnList(tmp_path / "artifacts"), FileLock(tmp_path / f"{LIST}.lock")
    waited, read = [], OwnList._lines

    def lines(self):
        try:
            other.acquire(timeout=0)
            other.release()
            waited.append(False)
        except Timeout:
            waited.append(True)
        return read(self)

    own.drop(["graph_1.json"])
    assert list(tmp_path.iterdir()) == []
    own.note("graph_2.json", b"2")
    own.note("graph_3.json", b"3")
    with monkeypatch.context() as patch:
        patch.setattr(OwnList, "_lines", lines)
        own.drop(["graph_2.json"])
    assert waited[-1] and own.names() == {"graph_3.json"}
    with other:
        noting = threading.Thread(target=own.note, args=("graph_4.json", b"4"))
        noting.start()
        noting.join(0.2)
        assert own.names() == {"graph_3.json"}
    noting.join()
    assert own.names() == {"graph_3.json", "graph_4.json"}


@pytest.mark.parametrize("linked", [False, True])
def test_a_list_that_another_process_keeps_is_not_changed(tmp_path, monkeypatch, linked) -> None:
    monkeypatch.setattr(own_files, "_WAIT", 0.05)
    (tmp_path / "shared").mkdir()
    for folder in FOLDERS:
        (tmp_path / folder).symlink_to(tmp_path / "shared", target_is_directory=True) if linked else (tmp_path / folder).mkdir()
    own, logs = OwnList(tmp_path / "artifacts"), RAGDecisionLogger(tmp_path / "rag_training_logs")
    own.note("graph_1.json", b"1")
    own.note(".graph_1.json.abcdefgh.tmp", b"half")
    before = (tmp_path / LIST).read_bytes()
    with FileLock(tmp_path / f"{LIST}.lock"):
        with pytest.raises(TimeoutError) if linked else nullcontext():  # In an ordinary folder the content tells whose it is.
            own.note("graph_2.json", b"2")
        with pytest.raises(TimeoutError):
            own.mark()
        own.drop_gone()
        own.written("graph_1.json")
        finish_deletions(tmp_path)
        logs._flush_threshold = 1
        logs.log_gate_decision("question", "retrieve", 1.0, "question")
        assert (tmp_path / LIST).read_bytes() == before and not list((tmp_path / "rag_training_logs").iterdir())
    logs.flush()  # It was kept meanwhile.
    assert len(list((tmp_path / "rag_training_logs").iterdir())) == 1


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can read everything")
@pytest.mark.parametrize("what", ["one", "all"])
def test_a_delete_fails_while_the_list_of_a_linked_folder_cannot_be_read(tmp_path, what) -> None:
    shared = tmp_path / "shared"
    with _installation(tmp_path / "a", shared) as (container, _):
        doc_id = _write_all_kinds(container, "Alpha")
        held = _files(shared)
        (tmp_path / "a" / LIST).chmod(0o000)
        client = TestClient(app, raise_server_exceptions=False)
        assert client.delete(f"/documents/{doc_id}" if what == "one" else "/documents").status_code == 500
        assert _files(shared) == held
    with _installation(tmp_path / "a", shared) as (container, _):  # The start goes on.
        assert container.retrieval_engine.wait_for_models(30)
        client = TestClient(app, raise_server_exceptions=False)
        (tmp_path / "a" / LIST).chmod(0o600)
        container.document_store.upsert(Document("b", "B", "The crane stands on the quay.", {}))
        assert client.delete("/documents").status_code == 204
        assert _files(shared) == {}


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can read everything")
@pytest.mark.parametrize("noted", [False, True])
@pytest.mark.parametrize("what", ["one", "all"])
def test_facts_of_an_imported_document_that_cannot_be_read(tmp_path, what, noted) -> None:
    facts = LangExtractEnricher(data_dir=tmp_path)
    path = facts.persist_artifact("imported 7", {**FACTS, "document_id": "imported 7"})
    if not noted:
        (tmp_path / LIST).unlink()
    path.chmod(0o000)
    delete = facts.delete_all_artifacts if what == "all" else lambda: facts.delete_artifact("imported 7")
    if what == "one" or noted:
        with pytest.raises(PermissionError):
            delete()
    else:
        delete()  # Nothing says that this file is the app's: any name with ".json" can be somebody else's. The log names it.
    path.chmod(0o600)
    delete()
    assert list((tmp_path / "extractions").iterdir()) == []


def test_a_log_in_a_linked_folder_survives_a_full_disk(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(RAGDecisionLogger, "flush", _flush_at(iter([0] * 2)))
    (tmp_path / "shared").mkdir()
    (tmp_path / "rag_training_logs").symlink_to(tmp_path / "shared", target_is_directory=True)
    logs = RAGDecisionLogger(tmp_path / "rag_training_logs")
    logs.log_gate_decision("first", "retrieve", 1.0, "first")
    logs.flush()
    logs.log_gate_decision("second", "retrieve", 1.0, "second")
    with _full_disk(monkeypatch), pytest.raises(OSError):
        logs.flush()
    assert [path.read_text().count("first") for path in (tmp_path / "shared").iterdir()] == [2]
    assert logs.clear() == 1
    assert list((tmp_path / "shared").iterdir()) == []


@pytest.mark.parametrize("away", [False, True])
@pytest.mark.parametrize("part", ["embeddings", "chunks", "graph"])
def test_an_index_whose_save_was_cut_short_goes_from_a_linked_folder(tmp_path, monkeypatch, part, away) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (tmp_path / "indexes").symlink_to(shared, target_is_directory=True)
    index = IndexPersistence(tmp_path / "indexes")
    saved = IndexMetadata(corpus_version="1", config_hash="c", chunk_count=1, created_at=1.0)
    save = IndexPersistence._save

    def until_part(self, path, content) -> None:
        save(self, path, content)
        if part in path.name:
            raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(IndexPersistence, "_save", until_part)
        if part == "graph":
            index.save_graph("default", GRAPH, saved)
        else:
            index.save_dense_index("default", np.zeros((1, 4), dtype=np.float32), [("a", Chunk("Alpha", 0, 0, 5))], saved)
    (shared / "default_trees.json").write_text(json.dumps(TREES))
    assert len(list(shared.iterdir())) == (3 if part == "chunks" else 2)
    if away:
        shared.rename(tmp_path / "away")
        index.delete_index("default")
        (tmp_path / "away").rename(shared)
        IndexPersistence(tmp_path / "indexes")
    else:
        index.delete_index("default")
    assert [path.name for path in shared.iterdir()] == ["default_trees.json"]
    assert _listed(tmp_path) == []


def test_a_part_that_another_installation_has_saved_since_stays(tmp_path) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "indexes").symlink_to(tmp_path / "shared", target_is_directory=True)
    index = IndexPersistence(tmp_path / "indexes")
    index.save_graph("default", GRAPH, IndexMetadata(corpus_version="1", config_hash="c", chunk_count=1, created_at=1.0))
    (tmp_path / "shared" / "default_graph.json").write_text("another installation's, whose metadata isn't written yet")
    index.delete_index("default")
    assert [path.name for path in (tmp_path / "shared").iterdir()] == ["default_graph.json"]


@pytest.mark.parametrize("folder", ["artifacts", "extractions", "indexes", "rag_training_logs"])
def test_without_an_entry_in_the_list_nothing_is_written_into_a_linked_folder(tmp_path, folder) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / folder).symlink_to(tmp_path / "shared", target_is_directory=True)
    (tmp_path / LIST).mkdir()
    saved = IndexMetadata(corpus_version="1", config_hash="c", chunk_count=1, created_at=1.0)

    def write() -> None:
        if folder == "extractions":
            LangExtractEnricher(data_dir=tmp_path).persist_artifact(GONE, FACTS)
        elif folder == "indexes":
            IndexPersistence(tmp_path / folder).save_graph("default", GRAPH, saved)
        elif folder == "artifacts":
            ArtifactBuilder(str(tmp_path / folder))._own.note("graph_3.json", "{}")
        else:
            logs = RAGDecisionLogger(tmp_path / folder)
            logs.log_gate_decision("question", "retrieve", 1.0, "question")
            logs.flush()

    with pytest.raises(OSError):
        write()
    assert [path.read_text() for path in (tmp_path / "shared").iterdir()] == ([""] if folder == "rag_training_logs" else [])


def test_what_a_killed_save_left_of_an_imported_document_goes_with_all(tmp_path) -> None:
    facts = LangExtractEnricher(data_dir=tmp_path)
    facts.persist_artifact("imported 7", {**FACTS, "document_id": "imported 7"})
    for name in (".imported 7.json.abcdefgh.tmp", ".imported 8.json.abcdefgh.tmp"):
        (tmp_path / "extractions" / name).write_text("half")
    facts.delete_all_artifacts()
    assert [path.name for path in (tmp_path / "extractions").iterdir()] == [".imported 8.json.abcdefgh.tmp"]


def test_an_index_save_is_not_mixed_with_that_of_another_process(tmp_path, monkeypatch) -> None:
    (tmp_path / "shared").mkdir()
    (tmp_path / "indexes").symlink_to(tmp_path / "shared", target_is_directory=True)
    index, other, held = IndexPersistence(tmp_path / "indexes"), FileLock(tmp_path / f"{LIST}.lock"), []
    replace = os.replace

    def replacing(source, target) -> None:
        with pytest.raises(Timeout):
            other.acquire(timeout=0)
        held.append(Path(target).name)
        replace(source, target)

    monkeypatch.setattr(os, "replace", replacing)
    saved = IndexMetadata(corpus_version="1", config_hash="c", chunk_count=1, created_at=1.0)
    index.save_dense_index("default", np.zeros((1, 4), dtype=np.float32), [("a", Chunk("Alpha", 0, 0, 5))], saved)
    assert {"default_embeddings.npy", "default_chunks.json", "default_metadata.json"} <= set(held)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can list everything")
def test_a_linked_folder_that_cannot_be_listed_does_not_stop_the_start(tmp_path) -> None:
    shared = tmp_path / "shared"
    with _installation(tmp_path / "a", shared):
        pass
    (shared / "extractions").chmod(0o300)
    try:
        with _installation(tmp_path / "a", shared) as (container, _):
            assert container.document_store.list() == []
    finally:
        (shared / "extractions").chmod(0o700)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can open everything")
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("folder", ["artifacts", "extractions", "indexes", "rag_training_logs"])
def test_a_delete_fails_when_a_folder_does_not_let_it_see_its_files(tmp_path, folder, linked) -> None:
    place = tmp_path / ("shared" if linked else folder)
    place.mkdir()
    if linked:
        (tmp_path / folder).symlink_to(place, target_is_directory=True)
    if folder == "artifacts":
        builder = ArtifactBuilder(str(tmp_path / folder))
        builder._own.note("graph_3.json", json.dumps(GRAPH))
        (place / "graph_3.json").write_text(json.dumps(GRAPH))
        ways = [builder.reset]
    elif folder == "extractions":
        facts = LangExtractEnricher(data_dir=tmp_path)
        facts.persist_artifact(GONE, FACTS)
        ways = [facts.delete_all_artifacts, lambda: facts.delete_artifact(GONE)]
    elif folder == "indexes":
        index = IndexPersistence(tmp_path / folder)
        index.save_graph("default", GRAPH, IndexMetadata(corpus_version="1", config_hash="c", chunk_count=1, created_at=1.0))
        ways = [lambda: index.delete_index("default")]
    else:
        logs = RAGDecisionLogger(tmp_path / folder)
        logs.log_gate_decision("question", "retrieve", 1.0, "question")
        logs.flush()
        ways = [logs.clear]
    held = {path.name: path.read_bytes() for path in place.iterdir()}
    own = OwnList(tmp_path / folder)
    noted = own.prints()
    assert held and noted.keys() == (set() if folder == "indexes" and not linked else held.keys())
    place.chmod(0o600)
    try:
        for way in ways:
            if folder == "indexes" and linked:  # A new index takes the place of these files, so this isn't stopped. The next start tries again.
                way()
                assert own.names("-") == held.keys()
                assert not_deleted(SimpleNamespace(data_dir=tmp_path)) == {
                    "not_deleted": "Some of the app's own files in indexes couldn't be removed; the app tries again the next time it starts."}
                continue
            with pytest.raises(PermissionError):
                way()
    finally:
        place.chmod(0o700)
    assert {path.name: path.read_bytes() for path in place.iterdir()} == held and own.prints() == noted
    ways[0]()
    assert list(place.iterdir()) == [] and not own.names()


@pytest.mark.parametrize("folder", ["artifacts", "extractions", "indexes", "rag_training_logs"])
def test_what_a_killed_save_left_in_a_linked_folder_goes_at_the_next_start(tmp_path, monkeypatch, folder) -> None:
    shared, power_cut = tmp_path / "shared", tmp_path / "power cut"
    shared.mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / folder).symlink_to(shared, target_is_directory=True)
    (shared / ".someone.json.abcdefgh.tmp").write_text("")
    replace = os.replace

    def replacing(source, target) -> None:
        if Path(target).parent.name == folder and not power_cut.exists():
            shutil.copytree(shared, power_cut)
            shutil.copy(tmp_path / "a" / LIST, tmp_path / "list")
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replacing)
        if folder == "extractions":
            LangExtractEnricher(data_dir=tmp_path / "a").persist_artifact(GONE, FACTS)
        elif folder == "indexes":
            saved = IndexMetadata(corpus_version="1", config_hash="c", chunk_count=1, created_at=1.0)
            IndexPersistence(tmp_path / "a" / folder).save_graph("default", GRAPH, saved)
        elif folder == "artifacts":
            builder = ArtifactBuilder(str(tmp_path / "a" / folder))
            with builder._own.saving("graph_3.json", json.dumps(GRAPH)) as begin:
                artifact_builder._atomic_write_text(builder._persist_path / "graph_3.json", json.dumps(GRAPH), begin)
        else:
            logs = RAGDecisionLogger(tmp_path / "a" / folder)
            logs.log_gate_decision("question", "retrieve", 1.0, "question")
            logs.flush()
    assert not [name for name in _listed(tmp_path / "a") if name.endswith(".tmp")]
    shutil.rmtree(shared)
    power_cut.rename(shared)
    shutil.copy(tmp_path / "list", tmp_path / "a" / LIST)
    assert len(list(shared.glob(".*.tmp"))) == 2
    finish_deletions(tmp_path / "a")
    assert [path.name for path in shared.glob(".*.tmp")] == [".someone.json.abcdefgh.tmp"]
    assert not [name for name in _listed(tmp_path / "a") if name.endswith(".tmp")]
