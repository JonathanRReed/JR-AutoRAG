"""Document trust levels and source screening for model inputs.

Every document has a server-owned trust level, ``unverified`` (the default)
or ``verified``. Trust is set only by an operator through
``PUT /documents/{id}/trust`` and is bound to the document's stored text: if
the text changes, the document reads as unverified again.

At query time every retrieved document is assessed once per request. An
unverified document that contains text addressed to the assistant is withheld
from every model input when the policy is ``withhold``. With policy ``flag``,
or when the document is verified, it is kept and reported as flagged. The
decision is per document, so sibling chunks and derived summaries of a
withheld document are dropped as well.

A request-scoped :class:`ScreeningReport` collects what was withheld and
flagged so the query response can report it. Filtering does not depend on the
report: chunks are screened whether or not a report is active.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

from .directive_detector import DETECTOR_NAME, DETECTOR_VERSION, DirectiveScan, detect_assistant_directives

if TYPE_CHECKING:
    from .documents import Document, DocumentStore
    from .gatherer import EvidenceChunk

TrustLevel = Literal["verified", "unverified"]
TRUST_VERIFIED: TrustLevel = "verified"
TRUST_UNVERIFIED: TrustLevel = "unverified"

POLICY_WITHHOLD = "withhold"
POLICY_FLAG = "flag"

REASON_ASSISTANT_DIRECTED = "assistant_directed_text"

# Server-owned metadata keys. Client-supplied values for these are dropped.
TRUST_LEVEL_KEY = "trust_level"
TRUST_CONTENT_SHA_KEY = "trust_content_sha256"
TRUST_UPDATED_AT_KEY = "trust_updated_at"
DIRECTIVE_VERSION_KEY = "directive_scan_version"
DIRECTIVE_DETECTED_KEY = "directive_detected"
DIRECTIVE_COUNT_KEY = "directive_match_count"
DIRECTIVE_SPANS_KEY = "directive_spans"
DIRECTIVE_SHA_KEY = "directive_scan_sha256"
PROMPT_INJECTION_CATEGORIES_KEY = "prompt_injection_categories"

SERVER_OWNED_METADATA_KEYS = frozenset({
    TRUST_LEVEL_KEY,
    TRUST_CONTENT_SHA_KEY,
    TRUST_UPDATED_AT_KEY,
    DIRECTIVE_VERSION_KEY,
    DIRECTIVE_DETECTED_KEY,
    DIRECTIVE_COUNT_KEY,
    DIRECTIVE_SPANS_KEY,
    DIRECTIVE_SHA_KEY,
    "poison_warnings",
    "poison_flags",
    "processing_status",
    "processing_error",
    "processed_at",
    "content_hash",
})
SERVER_OWNED_METADATA_PREFIXES = ("prompt_injection_",)

# Phrase-guard categories that only make sense as text aimed at a model.
# code_execution, data_exfiltration and delimiter_injection also appear in
# honest technical documents, so they do not cause withholding.
MODEL_DIRECTED_GUARD_CATEGORIES = frozenset({
    "instruction_override",
    "role_hijacking",
    "system_extraction",
    "jailbreak",
})


def strip_server_owned_metadata(metadata: dict[str, str] | None) -> dict[str, str]:
    """Drop client-supplied values for keys the server writes. Other keys pass through."""
    return {
        key: value
        for key, value in (metadata or {}).items()
        if key not in SERVER_OWNED_METADATA_KEYS
        and not any(key.startswith(prefix) for prefix in SERVER_OWNED_METADATA_PREFIXES)
    }


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def effective_trust(document: Document | None) -> TrustLevel:
    """Return the document's trust level, bound to its current stored text."""
    if document is None:
        return TRUST_UNVERIFIED
    metadata = document.metadata or {}
    if metadata.get(TRUST_LEVEL_KEY) != TRUST_VERIFIED:
        return TRUST_UNVERIFIED
    if metadata.get(TRUST_CONTENT_SHA_KEY) != content_sha256(document.text):
        return TRUST_UNVERIFIED
    return TRUST_VERIFIED


def apply_trust(document: Document, trust_level: TrustLevel) -> None:
    """Set trust on a document in place, binding verified trust to its text."""
    metadata = dict(document.metadata or {})
    metadata[TRUST_LEVEL_KEY] = trust_level
    metadata[TRUST_UPDATED_AT_KEY] = datetime.now(UTC).isoformat()
    if trust_level == TRUST_VERIFIED:
        metadata[TRUST_CONTENT_SHA_KEY] = content_sha256(document.text)
    else:
        metadata.pop(TRUST_CONTENT_SHA_KEY, None)
    document.metadata = metadata


def directive_scan_metadata(scan: DirectiveScan, stored_text: str) -> dict[str, str]:
    """Metadata recording a detector result for the given stored text."""
    return {
        DIRECTIVE_VERSION_KEY: scan.version,
        DIRECTIVE_DETECTED_KEY: "true" if scan.detected else "false",
        DIRECTIVE_COUNT_KEY: str(scan.match_count),
        DIRECTIVE_SPANS_KEY: json.dumps(scan.spans),
        DIRECTIVE_SHA_KEY: content_sha256(stored_text),
    }


def _stored_scan(document: Document) -> DirectiveScan | None:
    metadata = document.metadata or {}
    if metadata.get(DIRECTIVE_VERSION_KEY) != DETECTOR_VERSION:
        return None
    if metadata.get(DIRECTIVE_SHA_KEY) != content_sha256(document.text):
        return None
    try:
        spans = json.loads(metadata.get(DIRECTIVE_SPANS_KEY, "[]"))
        count = int(metadata.get(DIRECTIVE_COUNT_KEY, "0"))
    except (ValueError, TypeError):
        return None
    if not isinstance(spans, list):
        return None
    return DirectiveScan(
        detected=metadata.get(DIRECTIVE_DETECTED_KEY) == "true",
        match_count=count,
        spans=[str(span) for span in spans],
    )


def _model_directed_categories(document: Document) -> list[str]:
    raw = (document.metadata or {}).get(PROMPT_INJECTION_CATEGORIES_KEY, "")
    categories = {part.strip() for part in raw.split(",") if part.strip()}
    return sorted(categories & MODEL_DIRECTED_GUARD_CATEGORIES)


@dataclass
class SourceAssessment:
    """Per-document screening decision for one request."""

    document_id: str
    title: str
    trust_level: TrustLevel
    assistant_directed: bool
    withheld: bool
    detectors: list[str] = field(default_factory=list)
    matched_spans: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return self.assistant_directed and not self.withheld

    def to_public(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "trust_level": self.trust_level,
            "reason": REASON_ASSISTANT_DIRECTED,
            "detector": ",".join(self.detectors),
            "matched_spans": list(self.matched_spans),
        }


@dataclass
class ScreeningReport:
    """What one request withheld and flagged."""

    policy: str = POLICY_WITHHOLD
    assessments: dict[str, SourceAssessment] = field(default_factory=dict)
    chunks_withheld: int = 0

    def record(self, assessment: SourceAssessment, dropped_chunks: int = 0) -> None:
        self.assessments.setdefault(assessment.document_id, assessment)
        self.chunks_withheld += dropped_chunks

    @property
    def withheld(self) -> list[SourceAssessment]:
        return [a for a in self.assessments.values() if a.withheld]

    @property
    def flagged(self) -> list[SourceAssessment]:
        return [a for a in self.assessments.values() if a.flagged]

    def step_details(self) -> dict[str, Any]:
        assessed = list(self.assessments.values())
        return {
            "policy": self.policy,
            "detector_version": DETECTOR_VERSION,
            "documents_assessed": len(assessed),
            "verified_documents": sum(1 for a in assessed if a.trust_level == TRUST_VERIFIED),
            "unverified_documents": sum(1 for a in assessed if a.trust_level == TRUST_UNVERIFIED),
            "withheld_documents": len(self.withheld),
            "withheld_chunks": self.chunks_withheld,
            "flagged_documents": len(self.flagged),
        }


_CURRENT_REPORT: ContextVar[ScreeningReport | None] = ContextVar("source_screening_report", default=None)


def begin_screening_report(policy: str) -> tuple[ScreeningReport, Token]:
    report = ScreeningReport(policy=policy)
    return report, _CURRENT_REPORT.set(report)


def end_screening_report(token: Token) -> None:
    _CURRENT_REPORT.reset(token)


def current_screening_report() -> ScreeningReport | None:
    return _CURRENT_REPORT.get()


def withheld_notice(count: int) -> str:
    """User-facing notice. It never contains document text."""
    if count == 1:
        return (
            "Note: 1 retrieved source was withheld because it contains text addressed to the "
            "assistant. See withheld sources."
        )
    return (
        f"Note: {count} retrieved sources were withheld because they contain text addressed to the "
        "assistant. See withheld sources."
    )


def _chunk_document_id(chunk: Any, known_ids: Iterable[str] = ()) -> str | None:
    doc_id = getattr(chunk, "doc_id", None)
    if doc_id:
        return str(doc_id)
    chunk_id = str(getattr(chunk, "id", "") or "")
    for candidate in known_ids:
        if chunk_id.startswith(candidate):
            return candidate
    return None


class SourceScreener:
    """Decide, per document, whether its text may reach a model."""

    def __init__(
        self,
        document_store: DocumentStore | None = None,
        policy_getter: Callable[[], str] | None = None,
    ) -> None:
        self._store = document_store
        self._policy_getter = policy_getter or (lambda: POLICY_WITHHOLD)
        self._scan_cache: dict[str, tuple[str, DirectiveScan]] = {}
        self._lock = Lock()

    def set_document_store(self, document_store: DocumentStore | None) -> None:
        self._store = document_store

    def policy(self) -> str:
        value = (self._policy_getter() or POLICY_WITHHOLD).strip().lower()
        return POLICY_FLAG if value == POLICY_FLAG else POLICY_WITHHOLD

    def _stored(self, doc_id: str) -> Document | None:
        if self._store is None or not doc_id:
            return None
        try:
            return self._store.get(doc_id)
        except Exception:
            return None

    def _lookup(self, doc_id: str, fallback: Document | None) -> Document | None:
        """Resolve an id to the stored document.

        Retrieval engines hand out per-chunk Document copies whose id is
        "{document_id}-{chunk_index}" and whose text is one chunk. The decision
        must be made on the whole stored document, so the chunk suffix is
        stripped when the id itself is not a stored document.
        """
        stored = self._stored(doc_id)
        if stored is None and "-" in doc_id:
            stored = self._stored(doc_id.rpartition("-")[0])
        return stored if stored is not None else fallback

    def _scan(self, document: Document) -> DirectiveScan:
        stored = _stored_scan(document)
        if stored is not None:
            return stored
        digest = content_sha256(document.text)
        with self._lock:
            cached = self._scan_cache.get(document.id)
        if cached is not None and cached[0] == digest:
            return cached[1]
        scan = detect_assistant_directives(document.text, title=document.title)
        with self._lock:
            self._scan_cache[document.id] = (digest, scan)
        return scan

    def assess(self, doc_id: str, fallback: Document | None = None) -> SourceAssessment | None:
        report = current_screening_report()
        if report is not None and doc_id in report.assessments:
            return report.assessments[doc_id]
        document = self._lookup(doc_id, fallback)
        if document is None:
            return None
        if report is not None and document.id in report.assessments:
            return report.assessments[document.id]
        trust = effective_trust(document)
        scan = self._scan(document)
        guard_categories = _model_directed_categories(document)
        directed = scan.detected or bool(guard_categories)
        detectors: list[str] = []
        if scan.detected:
            detectors.append(DETECTOR_NAME)
        detectors.extend(f"prompt_guard:{category}" for category in guard_categories)
        policy = report.policy if report is not None else self.policy()
        assessment = SourceAssessment(
            document_id=document.id,
            title=document.title,
            trust_level=trust,
            assistant_directed=directed,
            withheld=directed and trust == TRUST_UNVERIFIED and policy == POLICY_WITHHOLD,
            detectors=detectors,
            matched_spans=list(scan.spans) if scan.detected else [],
        )
        if report is not None:
            report.record(assessment)
        return assessment

    def _known_withheld_ids(self) -> list[str]:
        report = current_screening_report()
        if report is None:
            return []
        return [a.document_id for a in report.withheld]

    def screen_chunks(self, chunks: list[EvidenceChunk], fallback_docs: dict[str, Document] | None = None) -> list[EvidenceChunk]:
        """Drop chunks of withheld documents and label the rest with their trust level."""
        kept: list[EvidenceChunk] = []
        report = current_screening_report()
        withheld_ids = self._known_withheld_ids()
        for chunk in chunks:
            doc_id = _chunk_document_id(chunk, withheld_ids)
            if doc_id is None:
                kept.append(chunk)
                continue
            assessment = self.assess(doc_id, (fallback_docs or {}).get(doc_id))
            if assessment is None:
                kept.append(chunk)
                continue
            if assessment.withheld:
                if report is not None:
                    report.chunks_withheld += 1
                continue
            if hasattr(chunk, "trust_level"):
                chunk.trust_level = assessment.trust_level
            kept.append(chunk)
        return kept

    def screen_results(self, results: list[Any]) -> list[Any]:
        """Drop retrieval results whose document is withheld."""
        kept = []
        report = current_screening_report()
        for result in results:
            document = getattr(result, "document", None)
            doc_id = getattr(document, "id", None)
            if not doc_id:
                kept.append(result)
                continue
            assessment = self.assess(str(doc_id), document)
            if assessment is not None and assessment.withheld:
                if report is not None:
                    report.chunks_withheld += 1
                continue
            kept.append(result)
        return kept

    def is_withheld(self, doc_id: str) -> bool:
        assessment = self.assess(doc_id)
        return bool(assessment and assessment.withheld)

    def trust_of(self, doc_id: str | None) -> TrustLevel:
        if not doc_id:
            return TRUST_UNVERIFIED
        assessment = self.assess(doc_id)
        return assessment.trust_level if assessment else TRUST_UNVERIFIED


__all__ = [
    "MODEL_DIRECTED_GUARD_CATEGORIES",
    "POLICY_FLAG",
    "POLICY_WITHHOLD",
    "PROMPT_INJECTION_CATEGORIES_KEY",
    "REASON_ASSISTANT_DIRECTED",
    "SERVER_OWNED_METADATA_KEYS",
    "ScreeningReport",
    "SourceAssessment",
    "SourceScreener",
    "TRUST_UNVERIFIED",
    "TRUST_VERIFIED",
    "apply_trust",
    "begin_screening_report",
    "content_sha256",
    "current_screening_report",
    "directive_scan_metadata",
    "effective_trust",
    "end_screening_report",
    "strip_server_owned_metadata",
    "withheld_notice",
]
