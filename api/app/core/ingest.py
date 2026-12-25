"""Document ingestion pipeline with incremental indexing support.

Implements Workstream A1: Incremental ingestion and indexing.
- Content hashes per document for change detection
- Only re-chunk and re-embed changed documents
- Append to existing index without full rebuild when possible
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import mimetypes
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
import re
import shutil
import subprocess

from typing import Any

from ..schemas.config import AppConfig, OCRPolicy, ProviderConfig
from .archive_safety import validate_docx_archive
from .audit import AuditAction, AuditEntry, get_audit_log
from ..model_store import EXTRA_COMMAND
from .chunking import Chunk
from .contextual_enrichment import ContextualEnricher, EnrichmentConfig, locate_chunks
from .darkline import (
    darkline_keeps_enough_letters,
    lines_left_out,
    read_pdf_with_darkline,
    resolve_darkline_binary,
)
from .directive_detector import combine_scans
from .documents import DocumentStore
from .document_parser import (
    DOCLING_ONLY_SUFFIXES,
    DocumentParserRouter,
    _is_table_header_pair,
    _split_markdown_blocks,
    parser_result_from_text,
    parser_result_to_metadata,
)
from .langextract_enricher import LangExtractEnricher
from .local_first import LocalFirstRegistry
from .markdown_text import is_markdown_upload, strip_markdown, uses_hash_headings, without_markup_characters
from .ocr import OCRRouter, PAGE_TIMEOUT_SECONDS, _count_pages, active_pdf_session, pdf_read_session
from .office_text import (
    _finalize_notes,
    extract_eml_text,
    extract_html_text,
    extract_pptx_text,
    extract_xlsx_text,
)
from .page_edges import set_edges_apart
from .pdf_pages import (
    USABLE_WITHOUT_A_SCORE,
    PdfPage,
    is_garbled,
    needs_ocr,
    page_ranges,
    page_without_a_look,
    parse_page_ranges,
    read_pdf_pages,
    readable_characters,
    reading_confidence,
    reading_report,
    reading_warnings,
    text_score,
    tidy_text_layers,
)
from .prompt_guard import ThreatLevel, sanitize_at_ingest
from .retrieval import RetrievalEngine
from .source_screening import (
    LANGEXTRACT_SKIPPED_KEY,
    MODEL_DIRECTED_GUARD_CATEGORIES,
    PROMPT_INJECTION_CATEGORIES_KEY,
    REASON_ASSISTANT_DIRECTED,
    scan_document_text,
    store_directive_scan,
    strip_server_owned_metadata,
)

_UNLOADED: Any = object()
PdfReader: Any = _UNLOADED
docx: Any = _UNLOADED


def _get_pdf_reader() -> Any:
    """Lazy-load pypdf.PdfReader on first PDF extraction while honoring monkeypatches."""
    global PdfReader
    if PdfReader is _UNLOADED:
        try:  # pragma: no cover - optional dependency
            from pypdf import PdfReader as _PdfReader  # type: ignore

            PdfReader = _PdfReader
        except ImportError:  # pragma: no cover
            PdfReader = None
    return PdfReader


def _get_docx() -> Any:
    """Lazy-load python-docx on first DOCX extraction while honoring monkeypatches."""
    global docx
    if docx is _UNLOADED:
        try:  # pragma: no cover - optional dependency
            import docx as _docx  # type: ignore

            docx = _docx
        except ImportError:  # pragma: no cover
            docx = None
    return docx

_INDEX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autorag-index")
_INDEX_LOCK = Lock()
_LANGEXTRACT_SYNTHETIC_BEGIN = "[[LANGEXTRACT_SYNTHETIC_FACTS_BEGIN]]"
_LANGEXTRACT_SYNTHETIC_END = "[[LANGEXTRACT_SYNTHETIC_FACTS_END]]"
_BINARY_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_OFFICE_WEB_EXTRACTION_METHODS = frozenset({
    "xlsx_native",
    "pptx_native",
    "eml_native",
    "html_native",
})
logger = logging.getLogger(__name__)


def _split_pdftotext_pages(raw: str) -> list[str]:
    """Split pdftotext output into pages after removing at most one trailing form feed."""
    if not raw:
        return []
    if raw.endswith("\f"):
        raw = raw[:-1]
    return raw.split("\f")


def _strip_one_form_feed(raw: str) -> str:
    if raw.endswith("\f"):
        raw = raw[:-1]
    return raw.strip("\n")


def _is_markdown_table(block: str) -> bool:
    lines = block.split("\n")
    return len(lines) >= 2 and _is_table_header_pair(lines[0], lines[1])


def _split_markdown_table(table: str, target: int, *, overlap_rows: int = 0) -> list[str]:
    """Split a table between its rows, each part with the header. A row longer than a part is cut between words or cells.

    When ``overlap_rows`` is positive, the last complete row of a part is repeated at the start of the next
    part whenever it still fits with the next row, so adjacent rows stay together across chunk boundaries.
    A header stays only on the first part when the parts would hold little else.
    """
    if len(table) <= target:
        return [table]
    lines = table.split("\n")
    header, body = "\n".join(lines[:2]) + "\n", lines[2:]
    if len(header) <= target // 2:
        parts = _pack_rows(body, target - len(header), overlap_rows=overlap_rows)
        if len(parts) * len(header) <= len(table):
            return [header + part for part in parts]
    return _pack_rows(lines, target, overlap_rows=overlap_rows)


def _pack_rows(rows: list[str], room: int, *, overlap_rows: int = 0) -> list[str]:
    parts: list[str] = []
    current_rows: list[str] = []
    current_len = 0
    for row in rows:
        if len(row) > room:
            if current_rows:
                parts.append("\n".join(current_rows))
                current_rows = []
                current_len = 0
            while len(row) > room:
                ends = [match.end() for match in re.finditer(r"[^\s|](?=[\s|])\|?", row[:room + 1]) if match.end() <= room]
                cut = ends[-1] if ends else room
                parts.append(row[:cut])
                row = row[cut:].lstrip()
            if row:
                current_rows = [row]
                current_len = len(row)
            continue
        if current_rows and current_len + 1 + len(row) > room:
            parts.append("\n".join(current_rows))
            if overlap_rows > 0:
                carry = current_rows[-overlap_rows:]
                carry_len = sum(len(r) for r in carry) + len(carry) - 1
                if carry_len + 1 + len(row) <= room:
                    current_rows = list(carry)
                    current_len = carry_len
                else:
                    current_rows = []
                    current_len = 0
            else:
                current_rows = []
                current_len = 0
        current_len = current_len + 1 + len(row) if current_rows else len(row)
        current_rows.append(row)
    if current_rows:
        parts.append("\n".join(current_rows))
    return parts


@dataclass
class IngestResult:
    """Result of document ingestion."""
    document_id: str
    title: str
    chunk_count: int
    was_modified: bool = True  # False if skipped due to unchanged content
    content_hash: str = ""  # SHA-256 hash of content for change tracking


class IngestPipeline:
    """Handles text/file ingestion with incremental indexing support.

    Key features (A1 requirement):
    - Content hashing for change detection
    - Skip re-processing of unchanged documents
    - Contextualize chunks with document metadata
    """

    def __init__(
        self,
        store: DocumentStore,
        retrieval: RetrievalEngine,
        config_getter: Callable[[], AppConfig] | None = None,
        data_dir: Path | None = None,
        policy_registry: LocalFirstRegistry | None = None,
        on_index_updated: Callable[[], None] | None = None,
    ) -> None:
        self._store = store
        self._retrieval = retrieval
        self._config_getter = config_getter
        self._langextract = LangExtractEnricher(data_dir=data_dir)
        self._policy_registry = policy_registry
        self._on_index_updated = on_index_updated
        self._parser_router = DocumentParserRouter()
        self._enricher = ContextualEnricher(EnrichmentConfig(
            add_document_title=True,
            add_section_header=True,
            add_chunk_summary=True,
            add_context_window=True,
            use_llm_for_summary=False,  # Sync path uses heuristic summaries
            fallback_to_heuristic=True,
        ))

    def set_on_index_updated(self, callback: Callable[[], None] | None) -> None:
        """Register a callback invoked after newly ingested documents are indexed."""
        self._on_index_updated = callback

    def ingest_text(
        self,
        title: str,
        text: str,
        metadata: dict[str, str] | None = None,
        sync: bool = False,
        langextract_profile_override: str | None = None,
        langextract_prompt_override: str | None = None,
        on_duplicate: str = "reject",
        original_pdf: bytes | None = None,
        before_store: Callable[[str], None] | None = None,
        *,
        _server_read_notes: str | None = None,
    ) -> IngestResult:
        """Ingest text with content hash tracking for change detection."""
        meta = self._prepare_metadata(metadata)
        if _server_read_notes is not None:
            meta["read_notes"] = _server_read_notes
        meta.setdefault("processing_status", "processing")

        guard_categories: set[str] = set()
        sanitized_text, injection_attempts = sanitize_at_ingest(
            text,
            source=f"document:{title}",
            wrap_delimiters=False,
        )
        guard_runs = [injection_attempts]
        # A Markdown upload keeps any marker the extractor is not sure about,
        # and a kept marker can split a phrase the checks look for. So for a
        # Markdown upload both checks also read the text with every markup
        # character removed, which is what was stored before. The phrase guard
        # is run on it the same way it was then, and what it finds is recorded
        # with what it found in the stored text.
        markdown_upload = is_markdown_upload(meta)
        if markdown_upload:
            _, markup_free_attempts = sanitize_at_ingest(
                without_markup_characters(text),
                source=f"document:{title}",
                wrap_delimiters=False,
            )
            guard_runs.append(markup_free_attempts)
        all_attempts = [attempt for run in guard_runs for attempt in run]
        if all_attempts:
            threat_order = [ThreatLevel.NONE, ThreatLevel.LOW, ThreatLevel.MEDIUM, ThreatLevel.HIGH, ThreatLevel.CRITICAL]
            highest_threat = max(all_attempts, key=lambda attempt: threat_order.index(attempt.threat_level)).threat_level
            meta["prompt_injection_detected"] = "true"
            # The two runs mostly find the same phrases, so they are not added up.
            meta["prompt_injection_attempts"] = str(max(len(run) for run in guard_runs))
            meta["prompt_injection_threat_level"] = highest_threat.value
            guard_categories = {attempt.pattern_matched for attempt in all_attempts}
            meta[PROMPT_INJECTION_CATEGORIES_KEY] = ",".join(sorted(guard_categories))
        # Scan the text as submitted, before phrase filtering, for text
        # addressed to the assistant. The result is stored server-side and
        # bound to the stored text.
        directive_scan = scan_document_text(text, title, markdown_upload)
        # New content has no operator decision yet, so flagged text is not
        # sent to the LangExtract model.
        assistant_directed = directive_scan.detected or bool(guard_categories & MODEL_DIRECTED_GUARD_CATEGORIES)

        langextract_result = self._run_langextract(
            text=sanitized_text,
            profile_override=langextract_profile_override,
            prompt_override=langextract_prompt_override,
            skip_reason=REASON_ASSISTANT_DIRECTED if assistant_directed else None,
        )
        if langextract_result.get("status") == "skipped":
            meta[LANGEXTRACT_SKIPPED_KEY] = str(langextract_result.get("skip_reason", ""))
        augmented_text = self._append_langextract_sections(sanitized_text, langextract_result.get("synthetic_sections", []))
        self._apply_langextract_metadata(meta, langextract_result)

        content_hash = self._compute_content_hash(augmented_text)
        meta["content_hash"] = content_hash

        chunks = self._chunk(augmented_text)
        # Scan for poisoned chunks (OWASP LLM02: knowledge base poisoning)
        poison_flags = self._scan_for_poisoned_chunks(chunks)
        if poison_flags:
            meta["poison_warnings"] = str(len(poison_flags))
            meta["poison_flags"] = "; ".join(poison_flags[:5])
        # Contextual enrichment: add document title, section header, summary,
        # and context window to each chunk (Anthropic Contextual Retrieval).
        # Falls back to simple header prepend if enrichment fails.
        contextualized = self._enrich_chunks(chunks, augmented_text, title, meta)
        combined = "\n\n".join(contextualized)

        # Enrichment can add text the first scan never saw (a "Document:"
        # heading taken from the filename, LangExtract sections), so the text
        # as stored is scanned too. The stored result is the union: phrase
        # filtering can remove what the first scan found.
        directive_scan = combine_scans(directive_scan, scan_document_text(combined, title, markdown_upload))
        doc = self._store.add(
            title=title, text=combined, metadata=meta, on_duplicate=on_duplicate,
            original_pdf=original_pdf, before_store=before_store,
        )
        store_directive_scan(self._store, doc.id, directive_scan, combined)

        self._persist_langextract_artifact(doc.id, title, langextract_result, doc)
        self._log_langextract_audit(doc.id, title, langextract_result)

        # Run indexing in a shared background worker to keep API responsive
        def do_build() -> None:
            try:
                with _INDEX_LOCK:
                    # A retention purge deletes under this lock. A build queued
                    # before it must not put the deleted document back.
                    if self._store.get(doc.id) is None:
                        return
                    if hasattr(self._retrieval, "index_documents"):
                        self._retrieval.index_documents([doc])
                    else:
                        self._retrieval.build()
                        if hasattr(self._retrieval, "increment_corpus_version"):
                            self._retrieval.increment_corpus_version()
                if self._on_index_updated is not None:
                    try:
                        self._on_index_updated()
                    except Exception:
                        logger.warning("on_index_updated callback failed", exc_info=True)
                self._update_stored_metadata(doc, {
                    "processing_status": "ready",
                    "processed_at": datetime.now(UTC).isoformat(),
                })
            except Exception as exc:
                self._update_stored_metadata(doc, {
                    "processing_status": "error",
                    "processing_error": str(exc),
                })

        if sync:
            do_build()
        else:
            _INDEX_EXECUTOR.submit(do_build)

        return IngestResult(
            document_id=doc.id,
            title=doc.title,
            chunk_count=len(chunks),
            was_modified=True,
            content_hash=content_hash,
        )

    def ingest_file(
        self,
        title: str,
        content: bytes,
        metadata: dict[str, str] | None = None,
        sync: bool = False,
        langextract_profile_override: str | None = None,
        langextract_prompt_override: str | None = None,
        on_duplicate: str = "reject",
        before_store: Callable[[str], None] | None = None,
    ) -> IngestResult:
        from .pdf_evidence import MAX_PDF_BYTES

        meta = strip_server_owned_metadata(metadata)
        meta.setdefault("filename", title)
        meta.setdefault("original_filename", meta["filename"])
        meta.setdefault("content_type", mimetypes.guess_type(meta["filename"])[0] or "text/plain")
        meta["filesize"] = str(len(content))
        ext = self._file_extension(content, meta)
        # The readers go by the name, so a file with a wrong or missing ending is read under the right one.
        read_meta = meta if self._infer_extension(meta) == ext else {**meta, "filename": f"upload{ext}"}
        if ext in DOCLING_ONLY_SUFFIXES:
            plain_doc = ext == ".doc" and not self._detect_magic_extension(content) and self._is_plain_text(content)
            parser_result = None
            if self._parser_router._docling.available():
                try:
                    parser_result = self._parser_router.parse(content, read_meta)
                except Exception:
                    if not plain_doc:
                        raise
            elif not plain_doc:
                raise ValueError(
                    f"Reading {ext} files requires Docling, which is not installed. "
                    f"Install the optional ML packages with: {EXTRA_COMMAND}"
                )
            if parser_result is not None and parser_result.text.strip():
                extraction_metadata = self._build_extraction_metadata(
                    extraction_method="docling_text",
                    extraction_engine=parser_result.engine,
                    extraction_confidence=parser_result.confidence,
                    ocr_policy=self._resolve_ocr_policy(meta).value,
                    ocr_used=parser_result.used_ocr,
                )
                meta.update(extraction_metadata)
                meta.update(parser_result_to_metadata(parser_result, meta))
                return self.ingest_text(
                    title=title,
                    text=parser_result.text,
                    metadata=meta,
                    sync=sync,
                    langextract_profile_override=langextract_profile_override,
                    langextract_prompt_override=langextract_prompt_override,
                    on_duplicate=on_duplicate,
                    before_store=before_store,
                )
            if not plain_doc:
                raise ValueError(f"Docling could not extract readable text from this {ext} file.")
            read_meta = {**meta, "filename": "upload.txt"}
        pdf_pages: list[PdfPage] = []
        text, extraction_metadata = self._extract_text_with_metadata(content, read_meta, pdf_pages)
        page_texts = [(page.number, page.as_read or page.text) for page in pdf_pages if (page.as_read or page.text).strip()]
        meta.update(extraction_metadata)
        server_read_notes = extraction_metadata.get("read_notes")
        is_office_web = extraction_metadata.get("extraction_method") in _OFFICE_WEB_EXTRACTION_METHODS
        if "parser_preview_json" not in meta and is_office_web:
            extraction_confidence = self._metadata_float(extraction_metadata, "extraction_confidence")
            if extraction_confidence <= 0:
                extraction_confidence = self._metadata_float(extraction_metadata, "text_extraction_confidence")
            try:
                if text.strip():
                    # Built-in reader text wins whenever it has any text.
                    preview_result = parser_result_from_text(
                        text=text,
                        hash_headings=False,
                        provider="native",
                        engine=extraction_metadata.get("extraction_engine", "stored-text"),
                        confidence=extraction_confidence,
                        used_ocr=False,
                    )
                else:
                    parser_result = self._parser_router.parse(content, read_meta)
                    if parser_result.provider == "docling" and parser_result.text.strip():
                        text = parser_result.text
                        preview_result = parser_result
                        extraction_metadata["extraction_method"] = "docling_text"
                        extraction_metadata["extraction_engine"] = parser_result.engine
                        meta["extraction_method"] = "docling_text"
                        meta["extraction_engine"] = parser_result.engine
                        existing_notes: list[str] = []
                        if server_read_notes:
                            try:
                                parsed_notes = json.loads(server_read_notes)
                                if isinstance(parsed_notes, list):
                                    existing_notes = [str(n) for n in parsed_notes]
                            except Exception:
                                existing_notes = []
                        existing_notes.append(
                            "Text was read by Docling because the built-in reader found no text"
                        )
                        server_read_notes = json.dumps(_finalize_notes(existing_notes))
                        extraction_metadata["read_notes"] = server_read_notes
                        meta["read_notes"] = server_read_notes
                    else:
                        preview_result = parser_result_from_text(
                            text=text,
                            hash_headings=False,
                            provider="native",
                            engine=extraction_metadata.get("extraction_engine", "stored-text"),
                            confidence=extraction_confidence,
                            used_ocr=False,
                            raw_metadata={"parser_warning": ",".join(parser_result.warnings)},
                        )
                meta.update(parser_result_to_metadata(preview_result, extraction_metadata))
            except Exception as exc:
                meta["parser_provider"] = meta.get("parser_provider", "native")
                meta["parser_warning"] = str(exc)
                preview_result = parser_result_from_text(
                    text=text,
                    hash_headings=False,
                    provider="native",
                    engine=extraction_metadata.get("extraction_engine", "stored-text"),
                    confidence=max(extraction_confidence, 0.0),
                    used_ocr=False,
                    raw_metadata={"parser_warning": str(exc)},
                )
                meta.update(parser_result_to_metadata(preview_result, extraction_metadata))
        elif "parser_preview_json" not in meta:
            extraction_confidence = self._metadata_float(extraction_metadata, "extraction_confidence")
            try:
                parser_result = self._parser_router.parse(content, read_meta)
                has_unread = bool(extraction_metadata.get("pages_unread")) or (
                    extraction_metadata.get("extraction_method") == "pdf_failed"
                )
                docling_clean = re.sub(r"<!--.*?-->", "", parser_result.text, flags=re.DOTALL)
                docling_readable = 0 if is_garbled(docling_clean) else readable_characters(docling_clean)
                our_readable = (
                    0
                    if extraction_metadata.get("extraction_method") == "pdf_failed"
                    else readable_characters(text)
                )
                docling_has_more = docling_readable > our_readable
                docling_letters = {
                    page.number: readable_characters(re.sub(r"<!--.*?-->", "", page.text, flags=re.DOTALL))
                    for page in parser_result.pages
                    if parser_result.pages_known and not is_garbled(page.text)
                }

                def docling_holds(page: PdfPage, share: float) -> bool:
                    wanted = max(USABLE_WITHOUT_A_SCORE, readable_characters(page.text) * share)
                    return docling_letters.get(page.number, 0) >= wanted

                # A page we could not read counts as read by Docling if it found clearly more there.
                docling_read_pages = {
                    page.number for page in pdf_pages if docling_holds(page, 1.5 if page.state == "unread" else 0.67)
                }
                # Its text takes the place of ours, so it must hold about as much of every page, also of
                # the few typed lines on a page we could not read. Without page numbers from Docling,
                # only pages read by OCR are known to be at risk.
                keeps_our_text = all(
                    docling_holds(page, 0.67)
                    for page in pdf_pages
                    if (page.state == "ocr" or parser_result.pages_known)
                    and readable_characters(page.text) >= USABLE_WITHOUT_A_SCORE
                )
                if (
                    parser_result.provider == "docling"
                    and parser_result.text.strip()
                    and parser_result.confidence >= extraction_confidence
                    and (not has_unread or docling_has_more)
                    and keeps_our_text
                ):
                    text = parser_result.text
                    preview_result = parser_result
                    unread_numbers = parse_page_ranges(extraction_metadata.get("pages_unread", ""))
                    still_unread = sorted(unread_numbers - docling_read_pages)
                    for key in ("pages_ocr", "pages_unread", "pages_without_words", "pages_blank"):
                        meta.pop(key, None)
                    if still_unread:
                        meta["pages_unread"] = page_ranges(still_unread)
                        total_str = meta.get("pages_total", "")
                        if total_str.isdigit() and int(total_str) > 0:
                            total = int(total_str)
                            preview_result.confidence = min(
                                preview_result.confidence,
                                max(0.0, (total - len(still_unread)) / total),
                            )
                        for warning in reading_warnings(meta):
                            if warning not in preview_result.warnings:
                                preview_result.warnings.append(warning)
                    else:
                        meta.pop("cloud_reading", None)
                        if meta.get("extraction_method") == "pdf_failed":
                            meta["extraction_method"] = f"{parser_result.provider}_text"
                    if is_markdown_upload(meta):
                        # The stored text is the parser's from here on, not the
                        # Markdown extractor's, so its "#" lines are headings.
                        meta["extraction_method"] = f"{parser_result.provider}_text"
                else:
                    preview_result = parser_result_from_text(
                        text=text,
                        hash_headings=uses_hash_headings(extraction_metadata),
                        provider="native" if parser_result.provider == "docling" else parser_result.provider,
                        engine=extraction_metadata.get("extraction_engine", parser_result.engine),
                        # The fallback parser never reads the file's format, so
                        # its own confidence says nothing about this text.
                        confidence=extraction_confidence,
                        used_ocr=str(extraction_metadata.get("ocr_used", "")).lower() == "true",
                        raw_metadata={"parser_warning": ",".join(parser_result.warnings)},
                        page_texts=page_texts,
                    )
                    preview_result.warnings = reading_warnings(extraction_metadata)
                pages_total = meta.get("pages_total", "")
                if pages_total.isdigit():
                    total_int = int(pages_total)
                    if total_int > 0 or preview_result.provider != "docling" or not docling_has_more:
                        preview_result.page_count = total_int
                meta.update(parser_result_to_metadata(preview_result, meta))
            except Exception as exc:
                meta["parser_provider"] = meta.get("parser_provider", "native")
                meta["parser_warning"] = str(exc)
                preview_result = parser_result_from_text(
                    text=text,
                    hash_headings=uses_hash_headings(extraction_metadata),
                    provider="native",
                    engine=extraction_metadata.get("extraction_engine", "stored-text"),
                    confidence=max(extraction_confidence, 0.0),
                    used_ocr=str(extraction_metadata.get("ocr_used", "")).lower() == "true",
                    raw_metadata={"parser_warning": str(exc)},
                    page_texts=page_texts,
                )
                preview_result.warnings = reading_warnings(extraction_metadata)
                pages_total = meta.get("pages_total", "")
                if pages_total.isdigit():
                    preview_result.page_count = int(pages_total)
                meta.update(parser_result_to_metadata(preview_result, meta))
        return self.ingest_text(
            title=title,
            text=text,
            metadata=meta,
            sync=sync,
            langextract_profile_override=langextract_profile_override,
            langextract_prompt_override=langextract_prompt_override,
            on_duplicate=on_duplicate,
            original_pdf=content if content.startswith(b"%PDF-") and len(content) <= MAX_PDF_BYTES else None,
            before_store=before_store,
            _server_read_notes=server_read_notes,
        )

    def ingest_incremental(
        self,
        title: str,
        text: str,
        metadata: dict[str, str] | None = None,
    ) -> IngestResult:
        """Incremental ingest: skip if document content unchanged (A1).

        Args:
            title: Document title (used as identifier)
            text: Document text content
            metadata: Optional metadata dict

        Returns:
            IngestResult with was_modified=False if skipped
        """
        content_hash = self._compute_content_hash(text)

        existing = self._store.get_by_title(title)
        if existing:
            existing_hash = existing.metadata.get("content_hash", "")
            if existing_hash == content_hash:
                return IngestResult(
                    document_id=existing.id,
                    title=existing.title,
                    chunk_count=0,
                    was_modified=False,
                    content_hash=content_hash,
                )

        # Proceed with full ingest and intentionally replace the existing title when changed.
        return self.ingest_text(title=title, text=text, metadata=metadata, on_duplicate="replace")

    def remove_document_artifacts(self, doc_id: str | None = None) -> None:
        """Remove what ingest stored beside a deleted document, or beside every document."""
        if doc_id is None:
            self._langextract.delete_all_artifacts()
        else:
            self._langextract.delete_artifact(doc_id)

    def _update_stored_metadata(self, doc, fields: dict[str, str]) -> None:
        """Merge fields into the current stored row, not a stale snapshot of it."""
        doc.metadata.update(fields)
        if hasattr(self._store, "update_metadata_fields"):
            self._store.update_metadata_fields(doc.id, fields)
        else:
            self._store.upsert(doc)

    def _run_langextract(
        self,
        text: str,
        profile_override: str | None,
        prompt_override: str | None,
        skip_reason: str | None = None,
    ) -> dict[str, object]:
        cfg = self._read_config()
        if cfg is None:
            return {
                "status": "disabled",
                "profile": "",
                "model_source": "",
                "entities_count": 0,
                "relations_count": 0,
                "claims_count": 0,
                "warnings_count": 0,
                "synthetic_sections": [],
                "error": None,
                "raw": None,
            }

        override_bundle = {
            "langextract_profile_override": profile_override,
            "langextract_prompt_override": prompt_override,
        }
        if not self._langextract.is_enabled(cfg, per_doc_override=override_bundle):
            return {
                "status": "disabled",
                "profile": "",
                "model_source": getattr(cfg.retrieval, "langextract_model_source", "gatherer"),
                "entities_count": 0,
                "relations_count": 0,
                "claims_count": 0,
                "warnings_count": 0,
                "synthetic_sections": [],
                "error": None,
                "raw": None,
            }

        if skip_reason:
            return {
                "status": "skipped",
                "skip_reason": skip_reason,
                "profile": "",
                "model_source": getattr(cfg.retrieval, "langextract_model_source", "gatherer"),
                "entities_count": 0,
                "relations_count": 0,
                "claims_count": 0,
                "warnings_count": 0,
                "synthetic_sections": [],
                "error": None,
                "raw": None,
            }

        profile = (profile_override or "").strip() or getattr(
            cfg.retrieval,
            "langextract_profile_default",
            "generic_entities_v1",
        )
        model_source = getattr(cfg.retrieval, "langextract_model_source", "gatherer")
        timeout = int(getattr(cfg.retrieval, "langextract_timeout_sec", 20))
        max_chars = int(getattr(cfg.retrieval, "langextract_max_chars", 12000))
        max_facts = int(getattr(cfg.retrieval, "langextract_max_synthetic_facts", 200))

        return self._langextract.extract(
            text=text,
            provider=cfg.provider,
            profile=profile,
            prompt_override=prompt_override,
            timeout=timeout,
            model_source=model_source,
            max_chars=max_chars,
            max_synthetic_facts=max_facts,
        )

    def _append_langextract_sections(self, text: str, sections: list[str]) -> str:
        if not sections:
            return text
        body = "\n\n".join(section for section in sections if section.strip())
        if not body:
            return text
        clean_text = text.rstrip()
        return (
            f"{clean_text}\n\n{_LANGEXTRACT_SYNTHETIC_BEGIN}\n"
            f"{body}\n{_LANGEXTRACT_SYNTHETIC_END}\n"
        )

    def _apply_langextract_metadata(
        self,
        metadata: dict[str, str],
        result: dict[str, object],
    ) -> None:
        metadata["langextract_status"] = str(result.get("status", "disabled"))
        metadata["langextract_profile"] = str(result.get("profile", ""))
        metadata["langextract_model_source"] = str(result.get("model_source", ""))
        metadata["langextract_entities_count"] = str(result.get("entities_count", 0))
        metadata["langextract_relations_count"] = str(result.get("relations_count", 0))
        metadata["langextract_claims_count"] = str(result.get("claims_count", 0))
        metadata["langextract_warnings_count"] = str(result.get("warnings_count", 0))
        error = str(result.get("error", "") or "").strip()
        if error:
            metadata["langextract_error"] = error
        else:
            metadata.pop("langextract_error", None)

    def _persist_langextract_artifact(
        self,
        doc_id: str,
        title: str,
        result: dict[str, object],
        doc,
    ) -> None:
        status = str(result.get("status", "disabled"))
        if status in ("disabled", "skipped"):
            return
        payload = {
            "document_id": doc_id,
            "title": title,
            "created_at": datetime.now(UTC).isoformat(),
            "status": status,
            "profile": result.get("profile"),
            "model_source": result.get("model_source"),
            "model_id": result.get("model_id"),
            "provider": result.get("provider"),
            "entities_count": result.get("entities_count", 0),
            "relations_count": result.get("relations_count", 0),
            "claims_count": result.get("claims_count", 0),
            "warnings_count": result.get("warnings_count", 0),
            "error": result.get("error"),
            "synthetic_sections": result.get("synthetic_sections", []),
            "raw": result.get("raw"),
        }
        try:
            artifact = self._langextract.persist_artifact(doc_id, payload)
            self._update_stored_metadata(doc, {"langextract_artifact_path": str(artifact)})
        except Exception as exc:
            self._update_stored_metadata(doc, {"langextract_error": str(exc)})

    def _log_langextract_audit(self, doc_id: str, title: str, result: dict[str, object]) -> None:
        status = str(result.get("status", "disabled"))
        details = {
            "document_id": doc_id,
            "title": title,
            "langextract_status": status,
            "langextract_profile": str(result.get("profile", "")),
            "langextract_model_source": str(result.get("model_source", "")),
            "langextract_entities_count": int(result.get("entities_count", 0) or 0),
            "langextract_relations_count": int(result.get("relations_count", 0) or 0),
            "langextract_claims_count": int(result.get("claims_count", 0) or 0),
            "langextract_warnings_count": int(result.get("warnings_count", 0) or 0),
            "langextract_enabled": status != "disabled",
        }
        get_audit_log().log(
            AuditEntry(
                timestamp=datetime.now(UTC),
                action=AuditAction.INGEST,
                details=details,
                success=True,
            )
        )

    def _read_config(self) -> AppConfig | None:
        if self._config_getter is None:
            return None
        try:
            return self._config_getter()
        except Exception:
            return None

    def _compute_content_hash(self, text: str) -> str:
        """Compute SHA-256 hash of document content for change detection."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def _metadata_float(self, metadata: dict[str, str], key: str) -> float:
        try:
            return float(metadata.get(key, "0") or 0)
        except ValueError:
            return 0.0

    def _scan_for_poisoned_chunks(self, chunks: list[str]) -> list[str]:
        """Scan chunks for poisoning indicators (OWASP LLM02).

        Returns a list of warning strings for suspicious chunks.
        """
        try:
            from .prompt_guard import get_poison_scanner
            scanner = get_poison_scanner()
            chunk_tuples = [(str(i), text) for i, text in enumerate(chunks)]
            results = scanner.scan_chunks(chunk_tuples)
            warnings = []
            for r in results:
                if r.is_suspicious:
                    warnings.append(f"chunk {r.chunk_id}: {', '.join(r.flags)}")
            return warnings
        except Exception:
            return []

    def _enrich_chunks(
        self,
        chunks: list[str],
        document_text: str,
        doc_title: str,
        metadata: dict[str, str] | None,
    ) -> list[str]:
        """Enrich chunks with contextual retrieval (Anthropic approach).

        Uses ContextualEnricher to add document title, section header,
        chunk summary, and context window to each chunk. Falls back to
        the simple header prepend if enrichment fails.
        """
        try:
            texts = [stripped for text in chunks if (stripped := text.strip())]
            # A chunk that is not in the document as written has no known place, so no section is named for it.
            places = [place or (-1, -1) for place in locate_chunks(document_text, texts)]
            chunk_objs = [
                Chunk(text=text, index=index, start_char=start, end_char=end)
                for index, (text, (start, end)) in enumerate(zip(texts, places, strict=True))
            ]

            enriched = self._enricher.enrich_chunks_sync(
                chunks=chunk_objs,
                document_text=document_text,
                filename=metadata.get("filename", doc_title) if metadata else doc_title,
                # A Markdown upload has lost its heading markers, so a "# " line
                # left in it is a comment inside a code block, not a heading.
                hash_headings=uses_hash_headings(metadata),
            )
            return [e.enriched_text for e in enriched]
        except Exception:
            return self._contextualize_chunks(chunks, doc_title, metadata)

    def _contextualize_chunks(
        self,
        chunks: list[str],
        doc_title: str,
        metadata: dict[str, str] | None,
    ) -> list[str]:
        """Add header context to each chunk for better interpretability (D2).

        Fallback when ContextualEnricher is unavailable.
        """
        header_parts = [f"[Document: {doc_title}]"]
        if metadata:
            if "date" in metadata:
                header_parts.append(f"[Date: {metadata['date']}]")
            elif "uploaded_at" in metadata:
                upload_date = metadata["uploaded_at"][:10]  # YYYY-MM-DD
                header_parts.append(f"[Date: {upload_date}]")
            if "author" in metadata:
                header_parts.append(f"[Author: {metadata['author']}]")

        header = " ".join(header_parts)
        return [f"{header}\n{chunk}" for chunk in chunks]

    def _prepare_metadata(self, metadata: dict[str, str] | None) -> dict[str, str]:
        # Keys the server writes (trust, detector results, processing state)
        # cannot be set by the client.
        meta = strip_server_owned_metadata(metadata)
        meta.setdefault("uploaded_at", datetime.now(UTC).isoformat())
        return meta

    def _infer_extension(self, metadata: dict[str, str] | None) -> str:
        if metadata:
            filename = metadata.get("filename")
            if filename:
                return Path(filename).suffix.lower()
            content_type = metadata.get("content_type")
            if content_type:
                return (mimetypes.guess_extension(content_type) or "").lower()
        return ""

    @staticmethod
    def _is_plain_text(content: bytes) -> bool:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return bool(text.lstrip("\ufeff").strip()) and not _BINARY_CONTROL_RE.search(text)

    def _file_extension(self, content: bytes, metadata: dict[str, str] | None) -> str:
        """The ending that fits the first bytes, or the name's own when they tell nothing."""
        return self._detect_magic_extension(content) or self._infer_extension(metadata)

    def _detect_magic_extension(self, content: bytes) -> str:
        if content.startswith(b"%PDF-"):
            return ".pdf"
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            return ".png"
        if content.startswith(b"\xff\xd8\xff"):
            return ".jpg"
        if content.startswith((b"II*\x00", b"MM\x00*")):
            return ".tiff"
        if content[:4] == b"PK\x03\x04":
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    names = {name.replace("\\", "/") for name in archive.namelist()}
                    if "word/document.xml" in names:
                        return ".docx"
                    if "xl/workbook.xml" in names:
                        return ".xlsx"
                    if "ppt/presentation.xml" in names:
                        return ".pptx"
            except Exception:
                return ""
        # Old Excel and Outlook files start with the same bytes, so look for the Word part too.
        if content[:8] == b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1" and "WordDocument".encode("utf-16-le") in content:
            return ".doc"
        return ""

    def _extract_text(self, content: bytes, metadata: dict[str, str] | None = None) -> str:
        text, _ = self._extract_text_with_metadata(content, metadata)
        return text

    def _extract_text_with_metadata(
        self,
        content: bytes,
        metadata: dict[str, str] | None = None,
        pdf_pages: list[PdfPage] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """The text and how it was read. For a PDF, its pages are added to `pdf_pages`."""
        if self._policy_registry is not None:
            self._policy_registry.ensure_runtime_allowed("document_parser")
        ext = self._file_extension(content, metadata)
        if ext in {".md", ".markdown"}:
            text = self._extract_markdown(content)
            return text, self._build_extraction_metadata(
                extraction_method="markdown_decode",
                extraction_engine="markdown",
                extraction_confidence=1.0 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
            )
        if ext == ".pdf":
            return self._extract_pdf_with_routing(content, metadata, pdf_pages)
        if ext == ".docx":
            validate_docx_archive(content)
            text = self._extract_docx_text(content)
            if text.strip():
                return text, self._build_extraction_metadata(
                    extraction_method="docx_native",
                    extraction_engine="python_docx",
                    extraction_confidence=0.95,
                    ocr_policy=self._resolve_ocr_policy(metadata).value,
                )
        if ext == ".xlsx":
            text, notes = extract_xlsx_text(content)
            return text, self._build_extraction_metadata(
                extraction_method="xlsx_native",
                extraction_engine="openpyxl",
                extraction_confidence=0.95 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
                read_notes=notes,
            )
        if ext == ".pptx":
            text, notes = extract_pptx_text(content)
            return text, self._build_extraction_metadata(
                extraction_method="pptx_native",
                extraction_engine="python_pptx",
                extraction_confidence=0.95 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
                read_notes=notes,
            )
        if ext == ".eml":
            text, notes = extract_eml_text(content)
            return text, self._build_extraction_metadata(
                extraction_method="eml_native",
                extraction_engine="email_stdlib",
                extraction_confidence=0.95 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
                read_notes=notes,
            )
        if ext in {".html", ".htm"}:
            text, notes = extract_html_text(content)
            return text, self._build_extraction_metadata(
                extraction_method="html_native",
                extraction_engine="html_parser",
                extraction_confidence=0.95 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
                read_notes=notes,
            )

        try:
            text = content.decode("utf-8")
            return text, self._build_extraction_metadata(
                extraction_method="plain_text_decode",
                extraction_engine="utf8",
                extraction_confidence=1.0 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
            )
        except UnicodeDecodeError as error:
            raise ValueError("This file could not be read. It is not a supported document, "
                             "and not plain text in UTF-8.") from error

    def _extract_pdf_with_routing(
        self,
        content: bytes,
        metadata: dict[str, str] | None = None,
        pdf_pages: list[PdfPage] | None = None,
    ) -> tuple[str, dict[str, str]]:
        ocr_policy = self._resolve_ocr_policy(metadata)
        if ocr_policy != OCRPolicy.OFF and self._policy_registry is not None:
            self._policy_registry.ensure_runtime_allowed("ocr")
        ocr_settings = self._read_ocr_settings(metadata)
        router = OCRRouter(
            ocr_settings,
            provider_config=self._read_provider_config(),
            vision_model=self._read_vision_model(),
            vision_max_pages=self._read_vision_max_pages(),
        )
        with pdf_read_session(content):
            mixed_darkline: dict[int, tuple[str, str]] = {}
            pages = self._extract_pdf_pages(content, ocr_settings=ocr_settings, mixed_darkline=mixed_darkline)
            pages = router.read(content, pages)
            if mixed_darkline:
                self._apply_mixed_darkline_pages(pages, mixed_darkline)
        tidy_text_layers(pages)
        edge_list = set_edges_apart(pages)
        if pdf_pages is not None:
            pdf_pages.extend(pages)

        if any("darkline" in page.engine.split(",") for page in pages):
            text = "\n\n".join(page.text for page in pages if page.text)
        else:
            text = "\n".join(page.text for page in pages)
        text = "\n\n".join(part for part in (text, edge_list) if part)
        engines = list(
            dict.fromkeys(
                eng
                for page in pages
                if page.text.strip()
                for eng in page.engine.split(",")
            )
        )
        used_ocr = any(page.state == "ocr" for page in pages)
        if not text.strip():
            text = (
                "(PDF extraction failed: no text found. "
                "If this is a scanned PDF, install poppler + tesseract for OCR. "
                "If it is text-based, try re-exporting the PDF.)"
            )
            method = "pdf_failed"
        elif not used_ocr:
            method = "native_text"
        elif ocr_policy == OCRPolicy.HYBRID:
            method = "hybrid_ocr"
        else:
            method = "dedicated_ocr" if "tesseract" in engines else "vision_model"

        details = self._build_extraction_metadata(
            extraction_method=method,
            extraction_engine=",".join(engines) or "none",
            extraction_confidence=reading_confidence(pages),
            ocr_policy=ocr_policy.value,
            ocr_used=used_ocr,
            ocr_attempted=",".join(router.attempted),
        )
        return text, details | reading_report(pages)

    def _extract_pdf_pages(
        self,
        content: bytes,
        ocr_settings: Any | None = None,
        mixed_darkline: dict[int, tuple[str, str]] | None = None,
    ) -> list[PdfPage]:
        """Each page's text layer, from whichever reader gets more of it."""
        with pdf_read_session(content) as session:
            pages = read_pdf_pages(_get_pdf_reader(), content)
            if not pages:
                # pypdf could not open the file: still try pdftotext before OCR.
                others = _split_pdftotext_pages(self._extract_pdf_text_pdftotext(content))
                count = _count_pages(session.temp_pdf.path, timeout=session.page_timeout_remaining())
                if others and (count == 0 or len(others) == count):
                    return [
                        page_without_a_look(number, raw_page.strip("\n"), "pdftotext")
                        for number, raw_page in enumerate(others, 1)
                    ]
                if count > 0:
                    pages = [page_without_a_look(number) for number in range(1, count + 1)]
                    self._fill_weak_pages_with_pdftotext_single(content, pages, session)
                    return pages
                return []

            weak = [page for page in pages if page.failed or text_score(page.text) < 0.5]
            if weak:
                others = _split_pdftotext_pages(self._extract_pdf_text_pdftotext(content))
                if len(others) == len(pages):
                    for page in weak:
                        other = others[page.number - 1]
                        if text_score(other) > text_score(page.text):
                            page.text, page.engine, page.failed = other.strip("\n"), "pdftotext", False
                elif others:
                    # Page counts disagreed (for example, an embedded form feed): ask per weak page.
                    self._fill_weak_pages_with_pdftotext_single(content, weak, session)

            settings = ocr_settings if ocr_settings is not None else self._read_ocr_settings()
            typed_pages: list[PdfPage] = []
            mixed_pages: list[PdfPage] = []
            for page in pages:
                if page.failed or not page.text.strip() or is_garbled(page.text):
                    continue
                if not needs_ocr(
                    page,
                    threshold=settings.extractable_text_threshold,
                    min_characters=settings.min_characters,
                ):
                    typed_pages.append(page)
                elif (
                    mixed_darkline is not None
                    and readable_characters(page.text) >= settings.min_characters
                ):
                    mixed_pages.append(page)
            if (typed_pages or mixed_pages) and resolve_darkline_binary() is not None:
                unmapped_pages: set[int] = set()
                darkline_pages = read_pdf_with_darkline(
                    session.temp_pdf.path,
                    expected_page_count=len(pages),
                    unmapped_out=unmapped_pages,
                )
                ours: dict[int, str] = {}
                for page in typed_pages:
                    candidate = darkline_pages.get(page.number)
                    if (
                        candidate
                        and not is_garbled(candidate)
                        and darkline_keeps_enough_letters(
                            candidate,
                            page.text,
                            our_engine=page.engine,
                            unmapped=page.number in unmapped_pages,
                        )
                    ):
                        ours[page.number] = page.text
                        page.text = candidate
                        page.engine = "darkline"
                for page in mixed_pages:
                    candidate = darkline_pages.get(page.number)
                    if (
                        candidate
                        and not is_garbled(candidate)
                        and darkline_keeps_enough_letters(
                            candidate,
                            page.text,
                            our_engine=page.engine,
                            unmapped=page.number in unmapped_pages,
                        )
                    ):
                        assert mixed_darkline is not None
                        mixed_darkline[page.number] = (candidate, page.text)
                # Darkline leaves out running heads and puts a paragraph that crosses pages on the first one.
                left_out = lines_left_out(ours, {page.number: page.text for page in pages})
                for page in pages:
                    if page.number in left_out:
                        page.text += "\n\n" + "\n".join(left_out[page.number])
            return pages

    def _apply_mixed_darkline_pages(
        self,
        pages: list[PdfPage],
        mixed_darkline: dict[int, tuple[str, str]],
    ) -> None:
        """Keep darkline's typed tables on mixed typed+image pages without losing OCR text from images."""
        ours: dict[int, str] = {}
        ocr_sources: dict[int, str] = {}
        for page in pages:
            entry = mixed_darkline.get(page.number)
            if entry is None:
                continue
            candidate, original_typed = entry
            if page.state == "text":
                ours[page.number] = original_typed
                page.text = candidate
                page.engine = "darkline"
            elif page.state == "ocr" and any(
                _is_markdown_table(block) for block in _split_markdown_blocks(candidate)
            ):
                ours[page.number] = original_typed
                ocr_sources[page.number] = page.text
                page.text = candidate
                page.engine = f"darkline,{page.engine}" if page.engine else "darkline"
        if not ours:
            return
        given = {page.number: page.text for page in pages}
        extra_typed = lines_left_out(ours, given)
        for page in pages:
            if page.number in extra_typed:
                page.text += "\n\n" + "\n".join(extra_typed[page.number])
        if ocr_sources:
            given = {page.number: page.text for page in pages}
            extra_ocr = lines_left_out(ocr_sources, given)
            for page in pages:
                if page.number in extra_ocr:
                    page.text += "\n\n" + "\n".join(extra_ocr[page.number])

    def _fill_weak_pages_with_pdftotext_single(
        self,
        content: bytes,
        weak_pages: list[PdfPage],
        session: Any,
    ) -> None:
        for page in weak_pages:
            remaining = session.page_timeout_remaining()
            if remaining <= 0:
                break
            other = _strip_one_form_feed(
                self._extract_pdf_page_pdftotext(content, page.number, timeout=remaining)
            )
            if text_score(other) > text_score(page.text):
                page.text, page.engine, page.failed = other, "pdftotext", False

    def _extract_markdown(self, content: bytes) -> str:
        return strip_markdown(content.decode("utf-8", errors="ignore"))

    def _extract_pdf_text_pdftotext(self, content: bytes) -> str:
        """Fallback PDF extraction using pdftotext if installed."""
        return self._run_pdftotext(content)

    def _extract_pdf_page_pdftotext(
        self,
        content: bytes,
        page_number: int,
        *,
        timeout: float | None = None,
    ) -> str:
        """Extract one page with pdftotext -f N -l N."""
        return self._run_pdftotext(content, page_number=page_number, timeout=timeout)

    def _run_pdftotext(
        self,
        content: bytes,
        *,
        page_number: int | None = None,
        timeout: float | None = None,
    ) -> str:
        try:
            pdftotext_bin = shutil.which("pdftotext")
            if not pdftotext_bin:
                return ""
            session = active_pdf_session()
            effective_timeout = (
                timeout
                if timeout is not None
                else (session.page_timeout_remaining() if session is not None else PAGE_TIMEOUT_SECONDS)
            )
            if effective_timeout <= 0:
                return ""
            with pdf_read_session(content) as active:
                pdf_path = active.temp_pdf.path
                with tempfile.TemporaryDirectory(prefix="jr-pdftotext-") as tmpdir:
                    txt_path = Path(tmpdir) / "output.txt"
                    cmd = [pdftotext_bin, "-enc", "UTF-8"]
                    if page_number is not None:
                        cmd.extend(["-f", str(page_number), "-l", str(page_number)])
                    cmd.extend([str(pdf_path), str(txt_path)])
                    result = subprocess.run(
                        cmd,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=effective_timeout,
                    )
                    if result.returncode != 0 or not txt_path.exists():
                        return ""
                    return txt_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return ""

    def _extract_docx_text(self, content: bytes) -> str:
        """Extract text from a .docx using python-docx or a zip/XML fallback."""
        docx_mod = _get_docx()
        if docx_mod:
            try:
                doc = docx_mod.Document(io.BytesIO(content))
                parts = [para.text for para in doc.paragraphs if para.text and para.text.strip()]
                for table in doc.tables:
                    for row in table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells)
                        if row_text.strip(" |"):
                            parts.append(row_text)
                combined = "\n".join(parts)
                if combined.strip():
                    return combined
            except Exception as exc:
                print(f"Error extracting Word text: {exc}")

        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                xml_data = archive.read("word/document.xml")
            root = ET.fromstring(xml_data)
            namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            lines: list[str] = []
            buffer: list[str] = []
            for elem in root.iter():
                if elem.tag == f"{namespace}t" and elem.text:
                    buffer.append(elem.text)
                elif elem.tag == f"{namespace}p" and buffer:
                    lines.append("".join(buffer).strip())
                    buffer = []
            if buffer:
                lines.append("".join(buffer).strip())
            return "\n".join([line for line in lines if line])
        except Exception as exc:
            print(f"Error parsing DOCX fallback: {exc}")
            return ""

    def _chunk(self, text: str, target: int = 800) -> list[str]:
        cfg = self._read_config()
        strategy = "fixed"
        overlap = 50
        if cfg is not None:
            target = max(200, int(getattr(cfg.retrieval, "chunk_size", target)))
            strategy = str(getattr(cfg.retrieval, "chunking_strategy", "fixed")).lower()
            overlap = max(0, int(getattr(cfg.retrieval, "chunk_overlap", overlap)))

        table_target = max(target, 800)
        table_overlap_rows = 1 if overlap > 0 else 0

        # Route to the shared chunking module for non-fixed strategies so the
        # configured chunking_strategy actually takes effect. The inline
        # header-aware splitter below remains the "fixed" default for backward
        # compatibility.
        if strategy in {"semantic", "recursive", "late"}:
            try:
                from .chunking import ChunkingStrategy, get_chunker

                chunker = get_chunker(
                    strategy=ChunkingStrategy(strategy),
                    target_size=target,
                    overlap=overlap,
                )
                blocks = _split_markdown_blocks(text)
                if any(_is_markdown_table(block) for block in blocks):
                    texts: list[str] = []
                    prose_buf: list[str] = []

                    def flush_prose() -> None:
                        if not prose_buf:
                            return
                        joined = "\n\n".join(prose_buf)
                        prose_buf.clear()
                        for c in chunker.chunk(joined):
                            if c.text and c.text.strip():
                                texts.append(c.text)

                    for block in blocks:
                        if _is_markdown_table(block):
                            flush_prose()
                            texts.extend(
                                _split_markdown_table(
                                    block,
                                    table_target,
                                    overlap_rows=table_overlap_rows,
                                )
                            )
                        else:
                            prose_buf.append(block)
                    flush_prose()
                    return texts or [text.strip()]
                chunk_objs = chunker.chunk(text)
                texts = [c.text for c in chunk_objs if c.text and c.text.strip()]
                return texts or [text.strip()]
            except Exception:
                # Fall back to the inline splitter if the chunking module or an
                # optional dependency (e.g. sentence-transformers for semantic)
                # is unavailable.
                pass

        clean = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n[PAGE_BREAK]\n\n")
        raw_blocks = _split_markdown_blocks(clean)

        sections: list[list[str]] = []
        pending: list[str] = []
        for block in raw_blocks:
            is_header = bool(re.match(r"^(#{1,6}\s+.+|[A-Z][A-Z0-9\s:/-]{4,}|Section\s+\d+[:.]?.*)$", block))
            if is_header and pending:
                sections.append(pending)
                pending = [block]
                continue
            pending.append(block)
        if pending:
            sections.append(pending)

        chunks: list[str] = []
        current = ""
        overlap = max(0, min(overlap or target // 8, target // 2))
        for section_blocks in sections:
            section = "\n\n".join(section_blocks)
            has_table = any(_is_markdown_table(b) for b in section_blocks)
            candidate = f"{current}\n\n{section}".strip() if current else section
            if current and len(candidate) > target:
                chunks.append(current.strip())
                current = self._overlap_tail(current, overlap) if not has_table else ""
                candidate = f"{current}\n\n{section}".strip() if current else section
            if len(section) > (target if has_table else target * 1.25):
                for para in section_blocks:
                    if _is_markdown_table(para):
                        if len(para) <= table_target:
                            if current and len(current) + 2 + len(para) > table_target:
                                chunks.append(current.strip())
                                current = ""
                            current = f"{current}\n\n{para}".strip() if current else para
                        else:
                            if current:
                                chunks.append(current.strip())
                                current = ""
                            chunks.extend(
                                _split_markdown_table(
                                    para,
                                    table_target,
                                    overlap_rows=table_overlap_rows,
                                )
                            )
                        continue
                    candidate = f"{current}\n\n{para}".strip() if current else para
                    if current and len(candidate) > target:
                        chunks.append(current.strip())
                        current = self._overlap_tail(current, overlap)
                    current = f"{current}\n\n{para}".strip() if current else para
            else:
                current = candidate
        if current.strip():
            chunks.append(current.strip())
        return chunks or [text.strip()]

    @staticmethod
    def _overlap_tail(text: str, overlap: int) -> str:
        """Take trailing overlap characters without cutting a [PAGE_BREAK] marker in half."""
        if overlap <= 0:
            return ""
        start = max(0, len(text) - overlap)
        marker = "[PAGE_BREAK]"
        hit = text.find(marker, max(0, start - len(marker) + 1), start + len(marker) - 1)
        if hit != -1 and hit < start < hit + len(marker):
            start = hit + len(marker)
        return text[start:].strip()

    def _resolve_ocr_policy(self, metadata: dict[str, str] | None = None) -> OCRPolicy:
        override = (metadata or {}).get("ocr_policy", "").strip().lower()
        if override:
            try:
                return OCRPolicy(override)
            except ValueError:
                pass
        cfg = self._read_config()
        if cfg is None:
            return OCRPolicy.AUTO
        return getattr(cfg.ingest.ocr, "policy", OCRPolicy.AUTO)

    def _read_ocr_settings(self, metadata: dict[str, str] | None = None):
        cfg = self._read_config()
        if cfg is None:
            return type("FallbackOCRSettings", (), {
                "policy": self._resolve_ocr_policy(metadata),
                "extractable_text_threshold": 0.65,
                "min_characters": 80,
                "allow_cloud_fallback": False,
                "preferred_backends": ["ocr.local.tesseract", "ocr.local.vision"],
                "dual_merge_strategy": "highest_confidence",
            })()
        settings = cfg.ingest.ocr.model_copy()
        policy = self._resolve_ocr_policy(metadata)
        if policy != settings.policy:
            settings.policy = policy
        return settings

    def _read_provider_config(self) -> ProviderConfig | None:
        cfg = self._read_config()
        if cfg is None:
            return None
        return cfg.provider

    def _read_vision_model(self) -> str | None:
        cfg = self._read_config()
        if cfg is None:
            return None
        ocr_backend = cfg.backends.get("ocr")
        if ocr_backend is not None:
            explicit_model = ocr_backend.settings.get("vision_model")
            if isinstance(explicit_model, str) and explicit_model.strip():
                return explicit_model.strip()
        provider = cfg.provider
        if provider is None:
            return None
        return provider.generator_model or provider.gatherer_model or provider.planner_model

    def _read_vision_max_pages(self) -> int:
        cfg = self._read_config()
        if cfg is None:
            return 8
        ocr_backend = cfg.backends.get("ocr")
        if ocr_backend is None:
            return 8
        raw = ocr_backend.settings.get("max_pages")
        if isinstance(raw, int) and raw > 0:
            return raw
        if isinstance(raw, str) and raw.isdigit():
            return max(1, int(raw))
        return 8

    def _build_extraction_metadata(
        self,
        *,
        extraction_method: str,
        extraction_engine: str,
        extraction_confidence: float,
        ocr_policy: str,
        ocr_used: bool = False,
        ocr_attempted: str = "",
        read_notes: list[str] | None = None,
    ) -> dict[str, str]:
        details = {
            "extraction_method": extraction_method,
            "extraction_engine": extraction_engine,
            "extraction_confidence": f"{extraction_confidence:.3f}",
            "ocr_policy": ocr_policy,
            "ocr_used": "true" if ocr_used else "false",
            "last_indexed_at": datetime.now(UTC).isoformat(),
        }
        if ocr_attempted:
            details["ocr_attempted"] = ocr_attempted
        if read_notes is not None:
            details["read_notes"] = json.dumps(read_notes)
        return details
