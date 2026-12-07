"""Tests for BQ Retrieval Service module.

Tests cover:
- RetrievalModeV2 enum
- RetrievalTimings and RetrievalDebug dataclasses
- BQRetrievalService index_documents
"""

from unittest.mock import MagicMock

import pytest

from app.core.bq_retrieval import (
    BQRetrievalService,
    RetrievalDebug,
    RetrievalModeV2,
    RetrievalTimings,
)


class TestRetrievalModeV2:
    def test_from_string_binary(self):
        assert RetrievalModeV2.from_string("binary") == RetrievalModeV2.BINARY
        assert RetrievalModeV2.from_string("bq") == RetrievalModeV2.BINARY
        assert RetrievalModeV2.from_string("hamming") == RetrievalModeV2.BINARY
        assert RetrievalModeV2.from_string("BINARY") == RetrievalModeV2.BINARY

    def test_from_string_float32(self):
        assert RetrievalModeV2.from_string("float32") == RetrievalModeV2.FLOAT32
        assert RetrievalModeV2.from_string("dense") == RetrievalModeV2.FLOAT32
        assert RetrievalModeV2.from_string("unknown") == RetrievalModeV2.FLOAT32


class TestRetrievalDebug:
    def test_basic_debug(self):
        timings = RetrievalTimings(t_total_ms=15.0)
        debug = RetrievalDebug(
            mode="binary",
            top_k=5,
            candidates_searched=50,
            results_returned=5,
            timings=timings,
            distances=[10.0, 20.0, 30.0, 40.0, 50.0],
            chunk_ids=["c1", "c2", "c3", "c4", "c5"],
        )
        assert debug.mode == "binary"
        assert debug.top_k == 5
        assert len(debug.distances) == 5

    def test_to_dict(self):
        timings = RetrievalTimings()
        debug = RetrievalDebug(
            mode="float32",
            top_k=5,
            candidates_searched=5,
            results_returned=3,
            timings=timings,
        )
        d = debug.to_dict()
        assert d["mode"] == "float32"
        assert d["top_k"] == 5
        assert d["results_returned"] == 3
        assert "timings" in d

    def test_fallback_info(self):
        timings = RetrievalTimings()
        debug = RetrievalDebug(
            mode="binary->float32",
            top_k=5,
            candidates_searched=50,
            results_returned=5,
            timings=timings,
            fallback_triggered=True,
            fallback_reason="High distance: 600.0",
        )
        assert debug.fallback_triggered is True
        assert "High distance" in debug.fallback_reason


class TestBQRetrievalService:
    def test_index_documents_from_docs_path(self, tmp_path, monkeypatch):
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "handbook.md").write_text(
            "# Handbook\n\nInstall locally. Keep client data in the client-owned data volume.",
            encoding="utf-8",
        )
        (docs_dir / "notes.txt").write_text("Use API-key auth before client exposure.", encoding="utf-8")
        (docs_dir / "ignored.pdf").write_text("unsupported", encoding="utf-8")

        class FakeStore:
            def __init__(self):
                self.inserted = []
                self.index_built = False

            def bulk_insert(self, chunks):
                self.inserted = chunks
                return list(range(1, len(chunks) + 1))

            def build_index(self):
                self.index_built = True

        store = FakeStore()
        service = BQRetrievalService(embed_fn=lambda _text: [0.1] * 768)
        monkeypatch.setattr(service, "_ensure_milvus", lambda: store)

        result = service.index_documents(docs_path=str(docs_dir))

        assert result["mode"] == "binary"
        assert result["chunks_indexed"] == 2
        assert result["documents_scanned"] == 2
        assert result["collection"] == service._config.milvus_config.collection_name
        assert store.index_built is True
        assert {chunk.source for chunk in store.inserted} == {"handbook.md", "notes.txt"}
        assert all(chunk.embedding == [0.1] * 768 for chunk in store.inserted)
        assert all(chunk.metadata["index_source"] == "docs_path" for chunk in store.inserted)

    def test_index_documents_reports_invalid_docs_path_without_milvus(self, monkeypatch):
        service = BQRetrievalService(embed_fn=lambda _text: [0.1] * 768)
        ensure_milvus = MagicMock(side_effect=AssertionError("should not initialize Milvus"))
        monkeypatch.setattr(service, "_ensure_milvus", ensure_milvus)

        result = service.index_documents(docs_path="/does/not/exist")

        assert result["mode"] == "binary"
        assert result["chunks_indexed"] == 0
        assert "does not exist" in result["error"]
        ensure_milvus.assert_not_called()


class TestQueryRequestDocumentIds:
    def test_document_ids_have_max_length(self):
        from pydantic import ValidationError

        from app.schemas.query import MAX_DOCUMENT_IDS, QueryRequest

        with pytest.raises(ValidationError):
            QueryRequest(
                question="What changed?",
                document_ids=[str(i) for i in range(MAX_DOCUMENT_IDS + 1)],
            )
