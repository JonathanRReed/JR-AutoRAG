"""Behavior when optional ML packages (PyTorch, transformers, Docling, etc.) are absent."""

from __future__ import annotations

import builtins
import importlib.util
import io
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

from app import model_store
from app.core import page_search, pipeline_trials, semantic_evidence
from app.core.document_parser import DoclingDocumentParser, DocumentParserRouter, ParserResult
from app.core.documents import DocumentStore
from app.core.gatherer import EvidenceChunk
from app.core.hybrid_retrieval import HybridConfig, HybridRetrievalEngine
from app.core.ingest import IngestPipeline
from app.core.pdf_evidence import PDFEvidenceUnavailable
from app.routers import config as config_router


def _block_imports(monkeypatch, blocked: set[str]) -> None:
    real_import = builtins.__import__
    real_find_spec = importlib.util.find_spec

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked:
            raise ModuleNotFoundError(f"No module named {top!r}", name=top)
        return real_import(name, globals, locals, fromlist, level)

    def guarded_find_spec(name, package=None):
        top = name.split(".", 1)[0]
        if top in blocked:
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(importlib.util, "find_spec", guarded_find_spec)
    for mod_name in list(sys.modules):
        if mod_name.split(".", 1)[0] in blocked:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    for pkg in blocked:
        monkeypatch.setitem(sys.modules, pkg, None)


def test_doctor_sh_keeps_installed_packages_with_inexact():
    repo_root = Path(__file__).resolve().parents[3]
    doctor = repo_root / "scripts" / "doctor.sh"
    text = doctor.read_text(encoding="utf-8")
    uv_sync_lines = [line for line in text.splitlines() if "uv sync" in line]
    assert uv_sync_lines
    for line in uv_sync_lines:
        assert "--inexact" in line, f"Missing --inexact in doctor.sh: {line}"
    assert subprocess.run(["bash", "-n", str(doctor)], check=False).returncode == 0
    # Verify the ml extra hint also mentions bun run api:sync:ml.
    assert re.search(r"bun run api:sync:ml", text)


def test_models_that_cannot_run_are_not_called_installed(monkeypatch, capsys):
    # PyTorch model whose weights are cached in Hugging Face, but sentence_transformers is absent.
    _block_imports(monkeypatch, {"sentence_transformers"})
    status, message = config_router._check_model_cached("google/embeddinggemma-2")
    assert status != "installed"
    assert message and "bun run api:sync:ml" in message

    # Light model whose files are on disk, but onnxruntime is absent.
    light_id = next(iter(model_store.LIGHT_MODELS))
    monkeypatch.setattr(model_store, "_files_installed", lambda _m, _f: True)
    _block_imports(monkeypatch, {"onnxruntime"})
    light_status, light_msg = config_router._check_model_cached(light_id)
    assert light_status != "installed"
    assert light_msg
    assert model_store.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "unavailable" in out
    assert "\tinstalled" not in out and "  installed" not in out


@pytest.mark.parametrize("filename,payload", [
    ("legacy.doc", b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1raw-doc-bytes"),
    ("scan.png", b"\x89PNG\r\n\x1a\nraw-png-bytes"),
    ("photo.jpg", b"\xff\xd8\xffraw-jpg-bytes"),
    ("page.tiff", b"II*\x00raw-tiff-bytes"),
    ("no_extension", b"\x89PNG\r\n\x1a\nraw-png-bytes"),
    ("scan.bin", b"\x89PNG\r\n\x1a\nraw-png-bytes"),
    ("scan.dat", b"\xff\xd8\xffraw-jpg-bytes"),
    ("letter.bin", b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1" + "WordDocument".encode("utf-16-le")),
])
def test_docling_only_files_are_refused_with_sync_command_never_stored(tmp_path, monkeypatch, filename, payload):
    _block_imports(monkeypatch, {"docling"})
    store = DocumentStore(tmp_path / "docs.db")
    try:
        engine = HybridRetrievalEngine(
            store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None, load_models=False,
        )
        pipeline = IngestPipeline(store, engine)
        with pytest.raises(ValueError, match=r"bun run api:sync:ml"):
            pipeline.ingest_file(filename, payload, {"filename": filename}, sync=True)
        assert store.list() == []
    finally:
        store.close()


def test_doc_text_fallback_only_reads_clean_text_doc_when_docling_unavailable(tmp_path, monkeypatch):
    _block_imports(monkeypatch, {"docling"})
    store = DocumentStore(tmp_path / "docs.db")
    try:
        engine = HybridRetrievalEngine(
            store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None, load_models=False,
        )
        pipeline = IngestPipeline(store, engine)
        for filename, payload in (
            ("scan.png", b""),
            ("empty.doc", b""),
            ("nul.doc", b"hello\x00world"),
            ("ctrl.doc", b"hello\x03world"),
        ):
            with pytest.raises(ValueError, match=r"bun run api:sync:ml"):
                pipeline.ingest_file(filename, payload, {"filename": filename}, sync=True)
        assert store.list() == []

        html = b"<html><body><h1>Report</h1><p>Plain HTML body.</p></body></html>"
        pipeline.ingest_file("report.doc", html, {"filename": "report.doc"}, sync=True)
        assert len(store.list()) == 1
        assert "Plain HTML body." in store.list()[0].text

        docling_calls: list[str] = []
        monkeypatch.setattr(pipeline._parser_router._docling, "available", lambda: True)
        monkeypatch.setattr(
            pipeline._parser_router._docling,
            "parse",
            lambda content, meta=None: (
                docling_calls.append((meta or {}).get("filename", ""))
                or ParserResult(provider="docling", engine="docling.DocumentConverter", text="Parsed by Docling")
            ),
        )
        store.clear()
        pipeline.ingest_file("report.doc", html, {"filename": "report.doc"}, sync=True)
        assert docling_calls == ["report.doc"]
        assert "Parsed by Docling" in store.list()[0].text
    finally:
        store.close()


def test_a_file_that_is_not_text_is_refused_and_a_document_is_read_whatever_its_ending(tmp_path):
    import io

    from docx import Document as Docx

    letter = io.BytesIO()
    docx = Docx()
    docx.add_paragraph("The ferry leaves at nine.")
    docx.save(letter)
    store = DocumentStore(tmp_path / "docs.db")
    try:
        engine = HybridRetrievalEngine(
            store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None, load_models=False,
        )
        pipeline = IngestPipeline(store, engine)
        for name, content in (("data.bin", b"\x00\xff\xfe\x81"), ("sheet.xls", b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1Workbook")):
            with pytest.raises(ValueError, match="could not be read"):
                pipeline.ingest_file(name, content, {"filename": name}, sync=True)
        assert store.list() == []
        for name in ("page.doc", "%PDF.txt"):
            pipeline.ingest_file(name, f"%PDF is how some files start. {name}".encode(), {"filename": name}, sync=True)
        assert all(doc.text.endswith(doc.metadata["filename"]) for doc in store.list()) and len(store.list()) == 2
        store.clear()
        pipeline.ingest_file("letter.dat", letter.getvalue(), {"filename": "letter.dat"}, sync=True)
        assert len(store.list()) == 1 and store.list()[0].text.endswith("The ferry leaves at nine.")
        assert store.list()[0].metadata["filename"] == "letter.dat"
    finally:
        store.close()


def test_without_pytorch_a_download_is_refused_and_says_what_to_install(monkeypatch):
    find_spec = config_router.importlib.util.find_spec
    monkeypatch.setattr(config_router.importlib.util, "find_spec",
                        lambda name, *args: None if name == "sentence_transformers" else find_spec(name, *args))
    downloads = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: downloads.append(kwargs))
    with pytest.raises(HTTPException, match=r"bun run api:sync:ml"):
        config_router._download_model("google/embeddinggemma-2")
    assert model_store.main(["get", "google/embeddinggemma-2"]) == 1
    assert downloads == []


def test_without_onnx_runtime_nothing_is_downloaded_and_the_way_out_is_named(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("JR_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(model_store, "_runtime_available", lambda: False)
    light = next(iter(model_store.LIGHT_MODELS))
    assert model_store.main(["get", light]) == 1
    assert "bun run api:sync" in capsys.readouterr().err
    assert not (tmp_path / "models").exists()
    with pytest.raises(RuntimeError, match="ONNX Runtime"):
        model_store.load_embedder(light)


def test_get_reports_missing_onnx_runtime_even_when_model_files_exist(monkeypatch, tmp_path, capsys):
    light = next(iter(model_store.LIGHT_MODELS))
    monkeypatch.setattr(model_store, "_runtime_available", lambda: False)
    monkeypatch.setattr(model_store, "verify_installed", lambda model, *, remember=True: tmp_path / "models")
    assert model_store.main(["get", light]) == 1
    captured = capsys.readouterr()
    assert "already installed" not in captured.out
    assert "ONNX Runtime" in captured.err
    assert "bun run api:sync" in captured.err


@pytest.mark.parametrize("trouble", [ImportError("onnxruntime"), model_store.ModelIntegrityError("changed")])
def test_a_trial_leaves_out_a_light_model_that_cannot_run(monkeypatch, trouble):
    def refuse(*_args):
        raise trouble

    monkeypatch.setattr(pipeline_trials, "installed", lambda _model: True)
    monkeypatch.setattr(pipeline_trials, "load_profiled_embedder", refuse)
    assert pipeline_trials._cached_encoder(next(iter(model_store.LIGHT_MODELS))) is None


def test_docling_parser_and_router_say_api_sync_ml_when_missing(monkeypatch):
    _block_imports(monkeypatch, {"docling"})
    with pytest.raises(RuntimeError, match=r"bun run api:sync:ml"):
        DoclingDocumentParser().parse(b"hello", {"filename": "sample.pdf"})
    with pytest.raises(RuntimeError, match=r"bun run api:sync:ml"):
        DocumentParserRouter().parse(b"\x89PNG\r\n\x1a\nraw", {"filename": "scan.png"})


@pytest.mark.parametrize("missing_pkg", ["torch", "transformers"])
def test_evidence_model_says_api_sync_ml_when_ml_extra_missing(tmp_path, monkeypatch, missing_pkg):
    semantic_evidence._load.cache_clear()
    monkeypatch.setenv("AUTORAG_NLI_MODEL_PATH", str(tmp_path))
    _block_imports(monkeypatch, {missing_pkg})
    if missing_pkg == "transformers":
        # Allow `import torch` to succeed or run _load directly if torch is present/absent.
        with pytest.raises(semantic_evidence.EvidenceRuntimeUnavailable, match=r"bun run api:sync:ml"):
            semantic_evidence._load(str(tmp_path), "rev1")
    else:
        rows = [{"claim": "Sky is blue [1].", "status": "supported", "cited_source_ids": ["c1"], "term_overlap": 1.0}]
        chunks = [EvidenceChunk("c1", "Doc", "Sky is blue.", 1.0)]
        with pytest.raises(semantic_evidence.EvidenceRuntimeUnavailable, match=r"bun run api:sync:ml"):
            semantic_evidence.verify_claims(rows, chunks)
    semantic_evidence._load.cache_clear()


@pytest.mark.parametrize("missing_pkg", ["torch", "transformers"])
def test_picture_search_says_api_sync_ml_when_ml_extra_missing(tmp_path, monkeypatch, missing_pkg):
    page_search._load_clip.cache_clear()
    _block_imports(monkeypatch, {missing_pkg})
    if missing_pkg == "transformers":
        with pytest.raises(PDFEvidenceUnavailable, match=r"bun run api:sync:ml"):
            page_search._load_clip(str(tmp_path))
    else:
        with pytest.raises(PDFEvidenceUnavailable, match=r"bun run api:sync:ml"):
            page_search.visual_scores(str(tmp_path), [], "chart")
    page_search._load_clip.cache_clear()


def test_a_slide_deck_is_read_without_docling_even_under_a_wrong_name(tmp_path, monkeypatch):
    pptx = pytest.importorskip("pptx")
    _block_imports(monkeypatch, {"docling"})
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[0])
    slide.shapes.title.text = "Quarterly rivers"
    buffer = io.BytesIO()
    deck.save(buffer)
    store = DocumentStore(tmp_path / "docs.db")
    try:
        engine = HybridRetrievalEngine(
            store, HybridConfig(embedding_model="", use_reranking=False), persist_path=None, load_models=False,
        )
        pipeline = IngestPipeline(store, engine)
        for filename in ("deck.pptx", "deck.bin"):
            pipeline.ingest_file(filename, buffer.getvalue(), {"filename": filename}, sync=True, on_duplicate="allow")
        assert [("Quarterly rivers" in doc.text) for doc in store.list()] == [True, True]
    finally:
        store.close()
