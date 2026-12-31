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
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock, Timer
import re
import shutil
import subprocess

from typing import Any

from ..schemas.config import AppConfig, OCRPolicy, ProviderConfig, RetrievalDefaults
from .added_lines import STORED_AS_READ
from .audit import AuditAction, AuditEntry, get_audit_log
from ..model_store import EXTRA_COMMAND
from .chunking import get_chunker
from .darkline import (
    darkline_keeps_enough_letters,
    lines_left_out,
    read_pdf_with_darkline,
    resolve_darkline_binary,
)
from .directive_detector import combine_scans
from .documents import Document, DocumentStore
from .document_parser import (
    DOCLING_ONLY_SUFFIXES,
    DocumentParserRouter,
    parser_result_from_text,
    parser_result_to_metadata,
)
from .document_view import FACTS_BEGIN as _LANGEXTRACT_SYNTHETIC_BEGIN
from .document_view import FACTS_END as _LANGEXTRACT_SYNTHETIC_END
from .document_view import FACTS_RULES, FACTS_START, masked_fields, search_masking, shown
from .langextract_enricher import LangExtractEnricher
from .local_first import LocalFirstRegistry
from .model_inputs import using_view
from .markdown_text import is_markdown_upload, strip_markdown, uses_hash_headings
from .ocr import OCRRouter, PAGE_TIMEOUT_SECONDS, _count_pages, active_pdf_session, pdf_read_session
from .places import Places, moved_spans, spans_in_order, spans_of_items, to_metadata
from .office_text import (
    _finalize_notes,
    extract_docx_text,
    extract_eml_text,
    extract_html_text,
    extract_pptx_text,
    extract_xlsx_text,
)
from .passages import cut_passages, repeat_table_heads, table_length, table_spans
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
from .pii_detector import mask_texts, masking_rules
from .prompt_guard import ThreatLevel
from .retrieval import RetrievalEngine
from .source_screening import (
    LANGEXTRACT_SKIPPED_KEY,
    PROMPT_INJECTION_CATEGORIES_KEY,
    REASON_ASSISTANT_DIRECTED,
    scan_document_text,
    screen_submitted_text,
    store_directive_scan,
    strip_server_owned_metadata,
    text_to_store,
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
NOT_SPLIT = "Couldn't be split into passages: "
SEARCHABLE = "searchable"  # The processing status between "processing" and "ready": keywords find the document already.
# The search model reads new documents here, after they went into the index. Meanwhile others can go in.
_READING_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autorag-reading")
_BINARY_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_OFFICE_WEB_EXTRACTION_METHODS = frozenset({
    "docx_native",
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
        on_index_updated: Callable[[], bool | None] | None = None,
    ) -> None:
        self._store = store
        self._retrieval = retrieval
        self._config_getter = config_getter
        self._langextract = LangExtractEnricher(data_dir=data_dir)
        self._policy_registry = policy_registry
        self._on_index_updated = on_index_updated
        self._published_revision: int | None = None
        self._parser_router = DocumentParserRouter()
        self._reading_lock = Lock()
        self._reading: dict[str, Document] = {}  # Searchable by keywords. The search model has yet to read them.

    def read_soon(self, tries: int = 0) -> None:
        """Have the search model read, in the background, what it has not read yet."""
        _READING_EXECUTOR.submit(self._read, tries)

    def unread(self) -> list[str]:
        """The documents that can be searched by keywords only, until the search model has read them."""
        for doc in self._reading.copy().values():
            if not self._current(doc):
                self._forget(doc)
        return list(self._reading)

    def _current(self, doc: Document) -> bool:
        stored = self._store.get(doc.id)
        return stored is not None and stored.text == doc.text

    def _forget(self, doc: Document) -> bool:
        with self._reading_lock:
            if self._reading.get(doc.id) is not doc:
                return False
            del self._reading[doc.id]
            return True

    def resume(self) -> None:
        """Finish the documents that an earlier run of the app left halfway. The start has put them into the index."""
        halfway = {doc.id: doc for doc in self._store.list()
                   if doc.metadata.get("processing_status") in {"processing", SEARCHABLE}}
        if halfway:
            with self._reading_lock:
                for key, doc in halfway.items():
                    self._reading.setdefault(key, doc)
            _READING_EXECUTOR.submit(lambda: (self._retrieval.wait_for_models(), self._read()))

    def _read(self, tries: int = 0) -> None:
        waiting = self._reading.copy()
        try:
            if self._retrieval.finish_vectors(self._settle):
                self._publish_passages()
        except Exception:
            logger.warning("The search model could not read every document", exc_info=True)
            keywords_only = True
        else:
            keywords_only = not self._retrieval.has_embedder
        if self._retrieval.closed:
            return  # The next start reads the rest.
        self._settle(waiting if keywords_only else None)
        # A document deleted during the reading ends it, and until the index is built again the others are not read.
        if tries < 60 and any(self._reading.get(key) is doc for key, doc in waiting.items()):
            again = Timer(0.5, self.read_soon, (tries + 1,))
            again.daemon = True
            again.start()

    def _settle(self, waiting: dict[str, Document] | None = None) -> None:
        """With no model, the waiting documents still need a complete keyword index."""
        ready = self._retrieval.has_vectors if waiting is None else self._retrieval.has_document
        for doc in (self._reading.copy() if waiting is None else waiting).values():
            if ready(doc.id):
                self._mark_ready(doc)
            elif not self._current(doc):
                self._forget(doc)

    def name_unsplit(self) -> None:
        """Mark each document that the index could not cut into passages, and take the mark off once its passages are in the index."""
        unsplit = self._retrieval.unsplit
        for doc in self._store.list():
            error = doc.metadata.get("processing_error", "")
            if doc.id in unsplit:
                if unsplit[doc.id] and (error != (now := NOT_SPLIT + unsplit[doc.id]) or doc.metadata.get("processing_status") != "error"):
                    self._update_stored_metadata(doc, {"processing_status": "error", "processing_error": now})
            elif error.startswith(NOT_SPLIT) and self._retrieval.has_document(doc.id) and self._retrieval.has_passages(doc.id):
                self._update_stored_metadata(doc, {"processing_status": "ready", "processing_error": ""})

    def _mark_ready(self, doc: Document) -> None:
        if self._forget(doc) and doc.id not in getattr(self._retrieval, "unsplit", ()):
            self._update_stored_metadata(doc, {
                "processing_status": "ready", "processed_at": datetime.now(UTC).isoformat()})

    def set_on_index_updated(self, callback: Callable[[], bool | None] | None) -> None:
        """Register a callback invoked after newly ingested documents are indexed."""
        self._on_index_updated = callback
        self._published_revision = None

    def _publish_passages(self) -> None:
        """Refresh derived data once, and again if the model had to recut the passages."""
        revision = getattr(self._retrieval, "passage_revision", None)
        if self._on_index_updated is not None and (revision is None or revision != self._published_revision):
            if self._on_index_updated() is not False:
                self._published_revision = revision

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
        with_model: bool = True,
        _server_read_notes: str | None = None,
        _file_sha256: str = "",
        _places: Places | None = None,
        _page_labels: dict[int, str] | None = None,
        _also_screen: list[str] | None = None,
    ) -> IngestResult:
        """Ingest text with content hash tracking for change detection.

        Without ``with_model`` no language model adds facts to the text, whatever the settings say.
        """
        meta = self._prepare_metadata(metadata)
        if _file_sha256:
            meta["file_bytes_sha256"] = _file_sha256
        if _server_read_notes is not None:
            meta["read_notes"] = _server_read_notes
        meta.setdefault("processing_status", "processing")

        markdown_upload = is_markdown_upload(meta)
        screening = screen_submitted_text(text, title, markdown_upload)
        for order in _also_screen or ():
            other = screen_submitted_text(order, title, False)
            screening = screening._replace(guard_runs=screening.guard_runs + other.guard_runs,
                                           scan=combine_scans(screening.scan, other.scan))
        sanitized_text, guard_runs = text_to_store(text, screening.text), screening.guard_runs
        all_attempts = [attempt for run in guard_runs for attempt in run]
        if all_attempts:
            threat_order = [ThreatLevel.NONE, ThreatLevel.LOW, ThreatLevel.MEDIUM, ThreatLevel.HIGH, ThreatLevel.CRITICAL]
            highest_threat = max(all_attempts, key=lambda attempt: threat_order.index(attempt.threat_level)).threat_level
            meta["prompt_injection_detected"] = "true"
            # The two runs mostly find the same phrases, so they are not added up.
            meta["prompt_injection_attempts"] = str(max(len(run) for run in guard_runs))
            meta["prompt_injection_threat_level"] = highest_threat.value
            meta[PROMPT_INJECTION_CATEGORIES_KEY] = ",".join(sorted(screening.categories))
        # The result of the scan is stored server-side and bound to the stored
        # text. New content has no operator decision yet, so flagged text is
        # not sent to the LangExtract model.
        directive_scan, assistant_directed = screening.scan, screening.held

        with using_view(self._retrieval, needed=False):
            langextract_result = self._run_langextract(
                enabled=with_model,
                document=Document("", title, sanitized_text, meta),
                places=to_metadata(_places, _page_labels) if _places is not None and sanitized_text == text else {},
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

        target, chunker = self._chunker()
        continuations: list[int] = []
        cut_tables: list[tuple[int, int, int]] = []
        stored_text = repeat_table_heads(
            augmented_text, table_length(target), continuations=continuations, cut_tables=cut_tables)
        if augmented_text != sanitized_text:
            start = len(sanitized_text.rstrip()) + 2
            shift = max((added for _, end, added in cut_tables if end <= start), default=0)
            meta[FACTS_START] = str(start + shift)
        elif langextract_result.get("status") == "ok":
            meta[FACTS_START] = str(len(stored_text))  # Extraction ran, but added no text.
        if _places is not None and sanitized_text == text:  # A filtered phrase moves everything after it.
            meta.update(to_metadata(_places._replace(spans=moved_spans(_places.spans, cut_tables)), _page_labels))
        meta.pop("table_continuations", None)
        if continuations:
            meta["table_continuations"] = ",".join(map(str, continuations))
        meta[STORED_AS_READ] = "true"
        # As the index will cut it, unless the search model also has a say in where passages end.
        chunks = cut_passages(Document("", title, stored_text, meta), chunker, target)
        # Scan for poisoned chunks (OWASP LLM02: knowledge base poisoning)
        poison_flags = self._scan_for_poisoned_chunks([chunk.text for chunk in chunks])
        if poison_flags:
            meta["poison_warnings"] = str(len(poison_flags))
            meta["poison_flags"] = "; ".join(poison_flags[:5])

        # Phrase filtering, LangExtract sections and repeated table heads can change what the first scan saw,
        # so the text as stored is scanned too. The stored result is the union.
        directive_scan = combine_scans(directive_scan, scan_document_text(stored_text, title, markdown_upload))

        def do_build(*, inline: bool = False) -> bool:
            """Return False if the index worker needs to take over."""
            try:
                # Only one replacement waits for a running build. The rest join new files in the worker.
                if not _INDEX_LOCK.acquire(blocking=not inline):
                    return False
                try:
                    # A retention purge deletes under this lock. A build queued
                    # before it must not put the deleted document back.
                    if (replacing and self._retrieval.closed) or not self._current(doc):
                        return True
                    if replacing and not sync:
                        if not self._retrieval.publish_replacement(doc, inline=inline):
                            return False
                    else:
                        self._retrieval.index_documents([doc], vectors=False)
                finally:
                    _INDEX_LOCK.release()
                if replacing and self._retrieval.closed:
                    return True
                try:
                    self._publish_passages()
                except Exception:
                    logger.warning("on_index_updated callback failed", exc_info=True)
                if not self._retrieval.has_vectors(doc.id) and self._retrieval.has_document(doc.id):
                    self._update_stored_metadata(doc, {"processing_status": SEARCHABLE})
                with self._reading_lock:
                    if not self._current(doc):
                        return True
                    self._reading[doc.id] = doc
                if self._retrieval.has_vectors(doc.id):  # The reader may have finished during the status write.
                    self._mark_ready(doc)
                elif not sync:
                    self.read_soon()
            except Exception as exc:
                self._update_stored_metadata(doc, {
                    "processing_status": "error",
                    "processing_error": str(exc),
                })
            return True

        replacing = on_duplicate == "replace" and hasattr(self._retrieval, "replacing")
        with ExitStack() as pending:
            if replacing:
                stored = pending.enter_context(self._retrieval.replacing())
            doc = self._store.add(
                title=title, text=stored_text, metadata=meta, on_duplicate=on_duplicate,
                original_pdf=original_pdf, before_store=before_store,
            )
            if replacing:
                stored(doc)
            store_directive_scan(self._store, doc.id, directive_scan, stored_text)

            self._persist_langextract_artifact(doc.id, title, langextract_result, doc)
            self._log_langextract_audit(doc.id, title, langextract_result)

            if sync:
                do_build()
            elif not replacing or not self._retrieval.can_publish_words or not do_build(inline=True):
                job = _INDEX_EXECUTOR.submit(do_build)
                if replacing:
                    # Transfer only after submit succeeds. A cancelled or failed job releases it too.
                    release = pending.pop_all()
                    job.add_done_callback(lambda _: release.close())
        if sync and self._reading.get(doc.id) is doc:
            self._read()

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
        with_model: bool = True,
    ) -> IngestResult:
        from .pdf_evidence import MAX_PDF_BYTES

        meta = strip_server_owned_metadata(metadata)
        meta.setdefault("filename", title)
        meta.setdefault("original_filename", meta["filename"])
        meta.setdefault("content_type", mimetypes.guess_type(meta["filename"])[0] or "text/plain")
        meta["filesize"] = str(len(content))
        file_sha256 = hashlib.sha256(content).hexdigest()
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
                    with_model=with_model,
                    _file_sha256=file_sha256,
                )
            if not plain_doc:
                raise ValueError(f"Docling could not extract readable text from this {ext} file.")
            read_meta = {**meta, "filename": "upload.txt"}
        pdf_pages: list[PdfPage] = []
        parts: list[tuple[int | str, str]] = []  # The text of each slide or sheet.
        also_screen: list[str] = []
        text, extraction_metadata = self._extract_text_with_metadata(content, read_meta, pdf_pages, parts, also_screen)
        places = (Places("page", spans_in_order(text, [(page.number, page.text) for page in pdf_pages])) if pdf_pages
                  else Places("sheet" if ext == ".xlsx" else "slide", spans_in_order(text, parts)) if parts else None)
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
                        places = None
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
                    places = Places("page", spans_of_items(text, [(page.number, page.text) for page in parser_result.pages])
                                    if parser_result.pages_known else [])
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
            with_model=with_model,
            _server_read_notes=server_read_notes,
            _file_sha256=file_sha256,
            _places=places,
            _also_screen=also_screen,
            _page_labels={page.number: page.label for page in pdf_pages if page.label},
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
            self.unread()  # Drop deleted IDs, keeping uploads that arrived after the delete.
            self._langextract.delete_all_artifacts()
        else:
            with self._reading_lock:
                self._reading.pop(doc_id, None)
            self._langextract.delete_artifact(doc_id)

    def _update_stored_metadata(self, doc, fields: dict[str, str]) -> None:
        """Merge fields into the current stored row, not a stale snapshot of it."""
        if hasattr(self._store, "update_metadata_fields"):
            if self._store.update_metadata_fields(doc.id, fields, expected_text=doc.text):
                doc.metadata.update(fields)
        elif self._current(doc):
            doc.metadata.update(fields)
            self._store.upsert(doc)

    def _run_langextract(
        self,
        document: Document,
        places: dict[str, str],
        profile_override: str | None,
        prompt_override: str | None,
        skip_reason: str | None = None,
        enabled: bool = True,
    ) -> dict[str, object]:
        cfg = self._read_config() if enabled else None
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

        text = document.text
        masked = bool(search_masking(cfg))
        if masked:
            source = Document("", document.title, text, {**document.metadata, **places})
            text = shown(self, source, True).text
            if prompt_override:
                prompt_override, = masked_fields(source, prompt_override)
        result = self._langextract.extract(
            text=text,
            provider=cfg.provider,
            profile=profile,
            prompt_override=prompt_override,
            timeout=timeout,
            model_source=model_source,
            max_chars=max_chars,
            max_synthetic_facts=max_facts,
        )
        if masked and result.get("synthetic_sections"):
            document.metadata[FACTS_RULES] = masking_rules()
        return result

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

    def _prepare_metadata(self, metadata: dict[str, str] | None) -> dict[str, str]:
        # Keys the server writes (trust, detector results, processing state)
        # cannot be set by the client.
        meta = strip_server_owned_metadata(metadata)
        meta.pop(FACTS_RULES, None)
        meta.pop(FACTS_START, None)
        meta.pop("langextract_status", None)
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
                    if "word/document.xml" in names or ("_rels/.rels" in names and any(re.fullmatch(r"word/document[0-9]+\.xml", name) for name in names)):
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
        parts: list[tuple[int | str, str]] | None = None,
        also_screen: list[str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """The text and how it was read. The pages of a PDF are added to `pdf_pages`, slides and sheets to `parts`."""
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
            return self._extract_pdf_with_routing(content, metadata, pdf_pages, also_screen)
        if ext == ".docx":
            text = self._extract_docx_text(content, also_screen)
            if text.strip():
                return text, self._build_extraction_metadata(
                    extraction_method="docx_native",
                    extraction_engine="python_docx",
                    extraction_confidence=0.95,
                    ocr_policy=self._resolve_ocr_policy(metadata).value,
                )
        if ext == ".xlsx":
            text, notes = extract_xlsx_text(content, parts)
            return text, self._build_extraction_metadata(
                extraction_method="xlsx_native",
                extraction_engine="openpyxl",
                extraction_confidence=0.95 if text.strip() else 0.0,
                ocr_policy=self._resolve_ocr_policy(metadata).value,
                read_notes=notes,
            )
        if ext == ".pptx":
            text, notes = extract_pptx_text(content, parts, also_screen)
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
        also_screen: list[str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        ocr_policy = self._resolve_ocr_policy(metadata)
        if ocr_policy != OCRPolicy.OFF and self._policy_registry is not None:
            self._policy_registry.ensure_runtime_allowed("ocr")
        with using_view(self._retrieval, needed=False):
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

        darkline = any({"darkline", "darkline-scan"}.intersection(page.engine.split(",")) for page in pages)

        def joined() -> str:
            body = ("\n\n" if darkline else "\n").join(p.text for p in pages if p.text or not darkline)
            return "\n\n".join(part for part in (body, edge_list) if part)

        text = joined()
        if any(p.engine == "pypdf" and p.state == "text" and p.tables for p in pages):
            # A value can be recognised by its context elsewhere in the document.
            masked, = mask_texts(text, stored=True)
            at = 0
            for page in pages:
                if not page.text:
                    continue
                start = text.index(page.text, at)
                at = start + len(page.text)
                if page.engine != "pypdf" or page.state != "text" or masked[start:at] != page.text:
                    continue
                for original, table in page.tables:
                    if page.text.count(original) == 1:
                        page.text = page.text.replace(original, table, 1)
            updated = joined()
            if updated != text and also_screen is not None:
                also_screen.append(text)
            text = updated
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
            method = "dedicated_ocr" if {"tesseract", "darkline-scan"} & set(engines) else "vision_model"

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
                        and page.keeps_answers(candidate)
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
                        and page.keeps_answers(candidate)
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
            elif page.state == "ocr" and table_spans(candidate, 0, len(candidate)):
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

    def _extract_docx_text(self, content: bytes, also_screen: list[str] | None = None) -> str:
        return extract_docx_text(content, _get_docx(), also_screen)

    def _chunker(self) -> tuple[int, Any]:
        """The passage length, and what cuts prose into passages, as set in Settings."""
        cfg = self._read_config()
        retrieval = cfg.retrieval if cfg is not None else RetrievalDefaults()
        return retrieval.chunk_size, get_chunker(
            strategy=retrieval.chunking_strategy, target_size=retrieval.chunk_size, overlap=retrieval.chunk_overlap)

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
                "scan_reader": "tesseract",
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
        # A whole page cannot be masked before it has been read.
        if cfg is None or search_masking(cfg):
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
