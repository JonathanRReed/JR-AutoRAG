"""The app deletes only files that it wrote. Everything else in its data folder stays as it is."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.artifact_builder import ArtifactBuilder
from app.core.decision_logger import RAGDecisionLogger
from app.core.gatherer import EvidenceChunk
from app.core.langextract_enricher import LangExtractEnricher
from app.core.own_files import LIST
from app.core.persistence import IndexPersistence
from app.main import app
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
        (data / name).write_text(content if isinstance(content, str) else json.dumps(content))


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
    builder._own.note("graph_1767150000.5:2.json")
    (tmp_path / "artifacts" / "graph_1767150000.5:2.json").write_text("cut off in the mid")
    assert len((tmp_path / LIST).read_text().split()) == 4
    facts.delete_artifact(str(uuid.UUID(int=0)))
    assert len((tmp_path / LIST).read_text().split()) == 3 and len(list((tmp_path / "extractions").iterdir())) == 2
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
    assert (tmp_path / LIST).read_text().split() == ["artifacts/hierarchy_1767150000.5:2.json"]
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
        listed.write_text("\n".join(["../elsewhere", "/etc/hosts", ".", "", "extractions/", *(name for name in OTHERS if "0000" not in name and name not in {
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
def test_nothing_goes_through_a_linked_folder(tmp_path, folder) -> None:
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
