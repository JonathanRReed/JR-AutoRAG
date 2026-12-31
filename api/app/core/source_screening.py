"""Document trust levels and source screening for model inputs.

Every document has a server-owned trust level, ``unverified`` (the default)
or ``verified``. Trust is set only by an operator through
``PUT /documents/{id}/trust`` and stored in its own table, never in document
metadata. It is bound to the digest of the stored text: if the text changes,
the document reads as unverified again. Detector results are stored the same
way.

At query time every retrieved document is assessed once per request, by its
exact stored id. An unverified document that contains text addressed to the
assistant is withheld from every model input when the policy is
``withhold``. So is a document stored by version 0.1.0 whose filtered
phrases cannot be explained as technical text (see ``legacy_filter``). With
policy ``flag``, or when the document is verified, it is kept and reported as
flagged. The decision is per document, so sibling chunks
and derived summaries of a withheld document are dropped as well.

Screening fails closed: evidence whose stored document cannot be resolved
(no source id, no such document, or a store error) is dropped under every
policy and reported with reason ``unresolved_source``.

A request-scoped :class:`ScreeningReport` collects what was withheld and
flagged so the query response can report it. Filtering does not depend on the
report: chunks are screened whether or not a report is active.

Chat history is client data. An earlier assistant turn reaches a model only
with a proof that this server wrote that exact text under the current
screening state: an HMAC over the answer, keyed by a secret the store replaces
whenever the screening revision advances (see :func:`screen_history`).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import re
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from .directive_detector import (
    DETECTOR_NAME,
    DETECTOR_VERSION,
    DirectiveScan,
    combine_scans,
    detect_assistant_directives,
)
from .documents import LEGACY_AUTHORITY_METADATA_KEYS, TrustRecord, content_sha256
from .markdown_text import is_markdown_upload, without_markup_characters
from .places import PAGE_LABELS_KEY, PLACES_KEY
from .legacy_filter import LEGACY_FILTER_NAME, LEGACY_FILTER_VERSION, LegacyFilterCheck, check_legacy_document
from .pii_detector import mask_texts, masking_rules
from .prompt_guard import INJECTION_PATTERNS, InjectionAttempt, get_prompt_guard, replace_whole_values, sanitize_at_ingest

if TYPE_CHECKING:
    from .documents import Document, DocumentStore
    from .gatherer import EvidenceChunk

logger = logging.getLogger(__name__)

TrustLevel = Literal["verified", "unverified"]
TRUST_VERIFIED: TrustLevel = "verified"
TRUST_UNVERIFIED: TrustLevel = "unverified"

POLICY_WITHHOLD = "withhold"
POLICY_FLAG = "flag"

REASON_ASSISTANT_DIRECTED = "assistant_directed_text"
REASON_UNRESOLVED_SOURCE = "unresolved_source"
# Held only because version 0.1.0 removed phrases from it that cannot be told
# apart from text addressed to the assistant. The evidence is the removal, not
# text that is still there.
REASON_LEGACY_FILTERED = "legacy_filtered_text"

PROMPT_INJECTION_CATEGORIES_KEY = "prompt_injection_categories"
LANGEXTRACT_SKIPPED_KEY = "langextract_skipped"

# Server-owned metadata keys. Client-supplied values for these are dropped.
# Trust and scan keys carry no authority (that state lives in its own
# tables); they are dropped so metadata cannot appear to contradict it.
SERVER_OWNED_METADATA_KEYS = frozenset({
    *LEGACY_AUTHORITY_METADATA_KEYS,
    LANGEXTRACT_SKIPPED_KEY,
    "poison_warnings",
    "poison_flags",
    "processing_status",
    "processing_error",
    "processed_at",
    "content_hash",
    "read_notes",
    "stored_as_read",
    "file_bytes_sha256",
    PLACES_KEY,
    PAGE_LABELS_KEY,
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


def effective_trust(document: Document | None, record: TrustRecord | None) -> TrustLevel:
    """Trust from the server-side record, valid only for the text it was given for."""
    if document is None or record is None:
        return TRUST_UNVERIFIED
    if record.document_id != document.id or record.trust_level != TRUST_VERIFIED:
        return TRUST_UNVERIFIED
    if record.content_sha256 != content_sha256(document.text):
        return TRUST_UNVERIFIED
    return TRUST_VERIFIED


_BLOCKS_RE = re.compile("\u2588+")  # What ``mask_texts`` puts over personal data.
_TABLE_ROW_RE = re.compile(r"^[^\n|]*\|[^\n]*", re.MULTILINE)  # With or without bars at its ends.
_CELL_MARKS_RE = re.compile(r"\\?\||(?<=[|\s:]):?-{3,}:?(?=[|\s:])")


def _without_cells(text: str) -> str:
    return _TABLE_ROW_RE.sub(lambda row: _CELL_MARKS_RE.sub(lambda marks: " " * len(marks[0]), row[0]), text)


def versions_of(text: str, markdown_upload: bool) -> list[str]:
    """The text in all forms that the checks read it in."""
    checked = sanitize_at_ingest(text, source="versions", wrap_delimiters=False)[0]
    return [form for one in dict.fromkeys((text, checked))
            for form in (one, _without_cells(one), *([without_markup_characters(one)] if markdown_upload else []))]


def scan_document_text(text: str, title: str | None, markdown_upload: bool) -> DirectiveScan:
    """Scan document text for text addressed to the assistant.

    The text of a Markdown upload keeps any marker its extractor was not sure
    about, and a kept marker can split a phrase the detector looks for. So a
    Markdown upload is also scanned with every markup character removed, which
    is the text versions before this stored and scanned. The result is the
    union, so nothing the old scan found is missed.

    The marks between the cells of a table can split a phrase too, so a text
    with tables is also scanned with spaces in their place.
    """
    scan = detect_assistant_directives(text, title=title)
    if "|" in text:
        without_cells = _without_cells(text)
        if without_cells != text:
            scan = combine_scans(scan, detect_assistant_directives(without_cells, title=title))
    if not markdown_upload:
        return scan
    return combine_scans(scan, detect_assistant_directives(without_markup_characters(text), title=title))


class Screening(NamedTuple):
    """What the checks say about a text that somebody has submitted."""

    text: str  # Without the phrases that the guard takes out.
    guard_runs: list[list[InjectionAttempt]]
    scan: DirectiveScan

    @property
    def categories(self) -> set[str]:
        return {attempt.pattern_matched for run in self.guard_runs for attempt in run}

    @property
    def held(self) -> bool:
        """Whether the text is addressed to a model."""
        return self.scan.detected or bool(self.categories & MODEL_DIRECTED_GUARD_CATEGORIES)


def screen_submitted_text(text: str, title: str, markdown_upload: bool) -> Screening:
    """Both checks on a text before it is stored. The app and the shelves use this one.

    A Markdown upload keeps any marker the extractor is not sure about,
    and a kept marker can split a phrase the checks look for. So for a
    Markdown upload both checks also read the text with every markup
    character removed, which is what was stored before. The phrase guard
    is run on it the same way it was then, and what it finds is recorded
    with what it found in the stored text.
    """
    source = f"document:{title}"
    sanitized, attempts = sanitize_at_ingest(text, source=source, wrap_delimiters=False)
    runs = [attempts]
    if markdown_upload:
        runs.append(sanitize_at_ingest(without_markup_characters(text), source=source, wrap_delimiters=False)[1])
    # Scan the text as submitted, before phrase filtering, for text
    # addressed to the assistant.
    return Screening(sanitized, runs, scan_document_text(text, title, markdown_upload))


def text_to_store(text: str, screened: str) -> str:
    """``screened`` is the text without its phrases. A personal value that shares a letter with one, or is only known by one, goes as a whole.

    So the app never stores a part of a value.
    """
    if screened == text or (masked := mask_texts(text)[0]) == text:
        return screened
    text, masked = get_prompt_guard().take_out(text, masked)
    while True:
        shown = mask_texts(text)[0]
        lost = [one.span() for one in _BLOCKS_RE.finditer(masked) if one[0] != shown[slice(*one.span())]]
        if not lost:
            return text
        text, masked = replace_whole_values(text, masked, lost)


def screening_rules() -> str:
    """A name for the rules of both checks. It is another one when any of them has changed."""
    guard = repr([(pattern, category) for pattern, _, category in INJECTION_PATTERNS] + sorted(MODEL_DIRECTED_GUARD_CATEGORIES))
    return f"{DETECTOR_VERSION} {hashlib.sha256(guard.encode()).hexdigest()[:12]}"


def store_directive_scan(store: Any, doc_id: str, scan: DirectiveScan, stored_text: str) -> bool:
    """Persist a detector result for the given stored text. Best effort."""
    setter = getattr(store, "set_directive_scan", None)
    if setter is None:
        return False
    try:
        return bool(setter(
            doc_id,
            detector_version=scan.version,
            content_sha256_value=content_sha256(stored_text),
            detected=scan.detected,
            match_count=scan.match_count,
            spans=list(scan.spans),
        ))
    except Exception:
        logger.warning("Could not store directive scan for %s", doc_id, exc_info=True)
        return False


def parse_stored_scan(row: Any, document: Document) -> DirectiveScan | None:
    """Return a stored scan only if it is current, for this text, and well formed."""
    if not isinstance(row, dict):
        return None
    if row.get("detector_version") != DETECTOR_VERSION:
        return None
    if row.get("content_sha256") != content_sha256(document.text):
        return None
    detected = row.get("detected")
    count = row.get("match_count")
    if type(detected) is not int or detected not in (0, 1):
        return None
    if type(count) is not int or count < 0:
        return None
    try:
        spans = json.loads(row.get("spans_json") or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(spans, list) or not all(isinstance(span, str) for span in spans):
        return None
    if bool(detected) != (count > 0):
        return None
    return DirectiveScan(detected=bool(detected), match_count=count, spans=list(spans))


def _model_directed_categories(document: Document) -> list[str]:
    raw = (document.metadata or {}).get(PROMPT_INJECTION_CATEGORIES_KEY, "")
    categories = {part.strip() for part in str(raw).split(",") if part.strip()}
    return sorted(categories & MODEL_DIRECTED_GUARD_CATEGORIES)


def result_source_document_id(result: Any) -> str | None:
    """The stored document a retrieval result came from.

    Backends set ``source_document_id``. A result with no chunk id is a
    whole-document result, so its document id is the source. Otherwise the
    source is unknown: chunk ids are never parsed to guess a document.
    """
    source = getattr(result, "source_document_id", "") or ""
    if source:
        return str(source)
    if not getattr(result, "chunk_id", ""):
        document = getattr(result, "document", None)
        doc_id = getattr(document, "id", None)
        return str(doc_id) if doc_id else None
    return None


def chunk_source_document_ids(chunk: Any) -> tuple[str, ...]:
    """Every stored document a chunk's text came from. Empty means unknown."""
    sources = tuple(str(doc_id) for doc_id in (getattr(chunk, "source_document_ids", ()) or ()) if doc_id)
    if sources:
        return sources
    doc_id = getattr(chunk, "doc_id", None)
    return (str(doc_id),) if doc_id else ()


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
    reason: str = REASON_ASSISTANT_DIRECTED
    # Digest of the stored text the decision was made on. A decision is reused
    # within a request only while the stored text still has this digest.
    content_sha256: str = ""

    @property
    def flagged(self) -> bool:
        return self.assistant_directed and not self.withheld

    @property
    def unresolved(self) -> bool:
        return self.reason == REASON_UNRESOLVED_SOURCE

    def to_public(self) -> dict[str, Any]:
        public: dict[str, Any] = {
            "document_id": self.document_id,
            "title": self.title,
            "trust_level": self.trust_level,
            "reason": self.reason,
            "detector": ",".join(self.detectors),
            "matched_spans": list(self.matched_spans),
        }
        if self.content_sha256:
            public["content_sha256"] = self.content_sha256
        return public


@dataclass
class ScreeningReport:
    """What one request withheld and flagged."""

    policy: str = POLICY_WITHHOLD
    assessments: dict[str, SourceAssessment] = field(default_factory=dict)
    chunks_withheld: int = 0
    # Chunks dropped because they carried no source document id at all.
    unidentified_chunks: int = 0
    # The store's screening revision when the request started. None when it
    # could not be read, which counts as moved.
    screening_revision: int | None = None
    # Assistant turns of the request's chat history not sent to a model.
    history_turns_withheld: int = 0
    # Set when screening changed after the history was accepted and no
    # generation call of the request received it.
    history_left_out: bool = False
    # Set once a generation call of the request has received the history.
    history_sent: bool = False
    # Set when a generation call that takes no history (FLARE or the
    # uncertainty-monitored path) ran while the request had history to send.
    history_skipped_by_flare: bool = False
    # Optional cohort-level diversity & poisoning cluster summary.
    cohort_security: dict[str, Any] | None = None
    source_changed: bool = False

    def record(self, assessment: SourceAssessment, dropped_chunks: int = 0) -> None:
        """Keep the latest decision for each document."""
        self.assessments[assessment.document_id] = assessment
        self.chunks_withheld += dropped_chunks

    @property
    def withheld(self) -> list[SourceAssessment]:
        return [a for a in self.assessments.values() if a.withheld]

    @property
    def flagged(self) -> list[SourceAssessment]:
        return [a for a in self.assessments.values() if a.flagged]

    @property
    def directed_withheld(self) -> list[SourceAssessment]:
        return [a for a in self.withheld if not a.unresolved]

    @property
    def unresolved(self) -> list[SourceAssessment]:
        return [a for a in self.withheld if a.unresolved]

    @property
    def legacy_withheld(self) -> list[SourceAssessment]:
        return [a for a in self.withheld if a.reason == REASON_LEGACY_FILTERED]

    @property
    def anything_withheld(self) -> bool:
        return bool(self.withheld) or self.unidentified_chunks > 0

    def notice(self) -> str:
        legacy = len(self.legacy_withheld)
        return withheld_notice(
            len(self.directed_withheld) - legacy,
            len(self.unresolved) + (1 if self.unidentified_chunks else 0),
            legacy=legacy,
        )

    def step_details(self) -> dict[str, Any]:
        assessed = [a for a in self.assessments.values() if not a.unresolved]
        details: dict[str, Any] = {
            "policy": self.policy,
            "detector_version": DETECTOR_VERSION,
            "documents_assessed": len(assessed),
            "verified_documents": sum(1 for a in assessed if a.trust_level == TRUST_VERIFIED),
            "unverified_documents": sum(1 for a in assessed if a.trust_level == TRUST_UNVERIFIED),
            "withheld_documents": len(self.directed_withheld),
            "withheld_chunks": self.chunks_withheld,
            "flagged_documents": len(self.flagged),
            "unresolved_documents": len(self.unresolved),
            "unidentified_chunks": self.unidentified_chunks,
            "history_turns_withheld": self.history_turns_withheld,
            "unresolved_reason": REASON_UNRESOLVED_SOURCE if self.unresolved or self.unidentified_chunks else None,
        }
        if self.cohort_security is not None:
            details["cohort_security"] = self.cohort_security
        return details


_CURRENT_REPORT: ContextVar[ScreeningReport | None] = ContextVar("source_screening_report", default=None)


def begin_screening_report(
    policy: str, screening_revision: int | None = None, history_turns_withheld: int = 0
) -> tuple[ScreeningReport, Token]:
    report = ScreeningReport(
        policy=policy, screening_revision=screening_revision, history_turns_withheld=history_turns_withheld
    )
    return report, _CURRENT_REPORT.set(report)


@contextmanager
def outside_request_report() -> Iterator[None]:
    """Screen without recording decisions in the current request's report.

    Screening still applies. Used for build-time work such as graph builds,
    which assess documents the request never retrieved: those must not be
    listed as withheld or flagged sources of the request.
    """
    token = _CURRENT_REPORT.set(None)
    try:
        yield
    finally:
        _CURRENT_REPORT.reset(token)


def end_screening_report(token: Token) -> None:
    _CURRENT_REPORT.reset(token)


def current_screening_report() -> ScreeningReport | None:
    return _CURRENT_REPORT.get()


def withheld_notice(count: int, unresolved: int = 0, legacy: int = 0) -> str:
    """User-facing notice. It never contains document text."""
    parts = []
    if count == 1:
        parts.append(
            "Note: 1 retrieved source was withheld because it contains text addressed to the "
            "assistant. See withheld sources."
        )
    elif count > 1:
        parts.append(
            f"Note: {count} retrieved sources were withheld because they contain text addressed to the "
            "assistant. See withheld sources."
        )
    if legacy == 1:
        parts.append(
            "Note: 1 retrieved source was withheld because an earlier version removed phrases from it "
            "that cannot be checked now. See withheld sources."
        )
    elif legacy > 1:
        parts.append(
            f"Note: {legacy} retrieved sources were withheld because an earlier version removed phrases "
            "from them that cannot be checked now. See withheld sources."
        )
    if unresolved:
        parts.append(
            "Note: some retrieved text was withheld because its source document could not be checked."
        )
    return " ".join(parts)


def history_proof(key: str, answer: str, settings: str = "") -> str:
    """Proof that this server returned ``answer`` while ``key`` was current.

    ``settings`` names the screening the answer was produced under (revision,
    policy, detector versions). It is part of what is signed, so a proof made
    under other settings does not verify even where the key is the same: a
    process still running an earlier policy, or a store whose key an older
    version advanced past without replacing.
    """
    # surrogatepass: a lone surrogate in client text must not raise here.
    message = f"{settings}\n{answer}".encode("utf-8", "surrogatepass")
    return hmac.new(key.encode("utf-8"), message, hashlib.sha256).hexdigest()[:32]


def screen_history(
    history: list[dict[str, Any]] | None, key: str | None, settings: str = ""
) -> tuple[list[dict[str, str]], list[int]]:
    """Keep the chat history whose answers carry a valid proof.

    History is read as exchanges: user turns, then the assistant turn that
    answered them. An exchange is kept whole when its assistant turn's proof
    verifies against ``key``, and dropped whole otherwise, so a question is
    never sent without the answer it got. User turns after the last answer are
    kept. Other roles are ignored. With no key, no answer verifies.

    Returns the kept turns as role and content only, and the indexes into
    ``history`` of the assistant turns that were dropped.
    """
    kept: list[dict[str, str]] = []
    withheld: list[int] = []
    pending: list[dict[str, str]] = []
    for index, turn in enumerate(history or []):
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = turn.get("content")
        content = content if isinstance(content, str) else ""
        if role == "user":
            pending.append({"role": "user", "content": content})
        elif role == "assistant":
            proof = turn.get("screening_proof")
            # Bytes: compare_digest raises on a str with non-ASCII characters.
            if key and isinstance(proof, str) and hmac.compare_digest(
                proof.encode("utf-8", "surrogatepass"), history_proof(key, content, settings).encode("ascii")
            ):
                kept.extend(pending)
                kept.append({"role": "assistant", "content": content})
            else:
                withheld.append(index)
            pending = []
    kept.extend(pending)
    return kept, withheld


class _Unresolved(Exception):
    """The stored document behind some evidence could not be read."""


class SourceScreener:
    """Decide, per stored document, whether its text may reach a model."""

    DEFAULT_MAX_CACHE_SIZE = 4096

    def __init__(
        self,
        document_store: DocumentStore | None = None,
        policy_getter: Callable[[], str] | None = None,
        max_cache_size: int = DEFAULT_MAX_CACHE_SIZE,
    ) -> None:
        self._store = document_store
        self._policy_getter = policy_getter or (lambda: POLICY_WITHHOLD)
        self._max_cache_size = max(1, int(max_cache_size))
        self._scan_cache: OrderedDict[str, tuple[str, DirectiveScan]] = OrderedDict()
        self._legacy_cache: OrderedDict[str, tuple[str, LegacyFilterCheck]] = OrderedDict()
        self._lock = Lock()
        self._excerpt_cache: OrderedDict[str, tuple[str, list[str]]] = OrderedDict()
        self._as_read: Callable[[Document], Document] | None = None

    def set_reading(self, as_read: Callable[[Document], Document] | None) -> None:
        """How search and the model read a stored document. Without this they read it as it is stored."""
        self._as_read = as_read

    def as_read(self, document: Document) -> Document:
        return document if self._as_read is None else self._as_read(document)

    def _names_read(self, document: Document, digest: str, spans: list[str]) -> tuple[str, list[str]]:
        """The title and the excerpts of a document that is named in an answer."""
        read = self.as_read(document)
        if read is document:
            return document.title, spans
        key = f"{digest} {masking_rules()} {json.dumps([document.title, spans])}"
        masked = self._lru_get(self._excerpt_cache, document.id, key)
        if masked is None:
            # Together with the text: an excerpt alone may not show what a number is.
            masked = mask_texts(document.title, document.text, *spans, stored=True)[2:]
            self._lru_set(self._excerpt_cache, document.id, key, masked)
        return read.title, list(masked)

    def read_document(self, doc_id: str) -> Document | None:
        """``stored_document`` as search and the model read it. The screening itself always reads the stored text."""
        document = self.stored_document(doc_id)
        return None if document is None else self.as_read(document)

    def invalidate(self, doc_id: str | None = None) -> None:
        """Evict one document or all documents from in-memory screening caches."""
        with self._lock:
            if doc_id is None:
                self._scan_cache.clear()
                self._legacy_cache.clear()
                self._excerpt_cache.clear()
            else:
                self._scan_cache.pop(doc_id, None)
                self._legacy_cache.pop(doc_id, None)
                self._excerpt_cache.pop(doc_id, None)

    def _lru_get(self, cache: OrderedDict[str, tuple[str, Any]], doc_id: str, key: str) -> Any | None:
        with self._lock:
            cached = cache.get(doc_id)
            if cached is not None and cached[0] == key:
                cache.move_to_end(doc_id)
                return cached[1]
        return None

    def _lru_set(self, cache: OrderedDict[str, tuple[str, Any]], doc_id: str, key: str, value: Any) -> None:
        with self._lock:
            cache[doc_id] = (key, value)
            cache.move_to_end(doc_id)
            while len(cache) > self._max_cache_size:
                cache.popitem(last=False)

    def set_document_store(self, document_store: DocumentStore | None) -> None:
        self._store = document_store

    def policy(self) -> str:
        value = (self._policy_getter() or POLICY_WITHHOLD).strip().lower()
        return POLICY_FLAG if value == POLICY_FLAG else POLICY_WITHHOLD

    def screening_revision(self) -> int | None:
        """The store's durable screening revision. None if it cannot be read.

        A store without a revision (test doubles, older stores) reads as a
        constant, so nothing ever counts as moved for it.
        """
        getter = getattr(self._store, "get_screening_revision", None)
        if getter is None:
            return 0
        try:
            return int(getter())
        except Exception:
            logger.warning("Could not read the screening revision", exc_info=True)
            return None

    def screening_state(self) -> tuple[int | None, str | None]:
        """The revision and the history key, read together. Never logged.

        A store without a history key (test doubles, no store) gives no key,
        so no earlier answer verifies. Either value is None if it cannot be read.
        """
        getter = getattr(self._store, "get_screening_state", None)
        if getter is None:
            return self.screening_revision(), None
        try:
            revision, key = getter()
            return int(revision), str(key)
        except Exception:
            logger.warning("Could not read the screening state", exc_info=True)
            return None, None

    def revision_moved(self, start: int | None) -> bool:
        """True when screening changed since ``start`` or either value is unknown."""
        current = self.screening_revision()
        return start is None or current is None or current != start

    def screening_moved(self, start_revision: int | None, start_policy: str) -> bool:
        """True when the revision or the policy moved since both were read.

        The policy is compared as well: a config change whose revision write
        failed changes the policy and not the revision.
        """
        return self.revision_moved(start_revision) or self.policy() != start_policy

    def note_screening_inputs(self) -> int | None:
        """Advance the revision if the policy or detector version changed since last recorded."""
        noter = getattr(self._store, "note_screening_inputs", None)
        if noter is None:
            return self.screening_revision()
        try:
            return int(noter(
                policy=self.policy(),
                detector_version=DETECTOR_VERSION,
                legacy_filter_version=LEGACY_FILTER_VERSION,
            ))
        except Exception:
            logger.warning("Could not record the screening inputs", exc_info=True)
            return None

    def stored_document(self, doc_id: str) -> Document | None:
        """The stored document with exactly this id, or None. Never raises."""
        try:
            return self._resolve(doc_id)
        except _Unresolved:
            return None

    def _resolve(self, doc_id: str) -> Document:
        if self._store is None or not doc_id:
            raise _Unresolved(doc_id)
        try:
            document = self._store.get(doc_id)
        except Exception as exc:
            raise _Unresolved(doc_id) from exc
        if document is None or getattr(document, "id", None) != doc_id:
            raise _Unresolved(doc_id)
        return document

    def _trust_record(self, doc_id: str) -> TrustRecord | None:
        getter = getattr(self._store, "get_trust", None)
        if getter is None:
            return None
        try:
            return getter(doc_id)
        except Exception as exc:
            raise _Unresolved(doc_id) from exc

    def _stored_scan(self, document: Document) -> DirectiveScan | None:
        getter = getattr(self._store, "get_directive_scan", None)
        if getter is None:
            return None
        try:
            row = getter(document.id)
        except Exception:
            # A scan can always be recomputed; a read error is not fatal.
            logger.warning("Could not read stored directive scan for %s", document.id, exc_info=True)
            return None
        return parse_stored_scan(row, document)

    def _scan(self, document: Document) -> DirectiveScan:
        stored = self._stored_scan(document)
        if stored is not None:
            return stored
        markdown_upload = is_markdown_upload(document.metadata)
        cache_key = json.dumps(
            [content_sha256(document.text), document.title or "", markdown_upload],
            sort_keys=True,
        )
        cached = self._lru_get(self._scan_cache, document.id, cache_key)
        if cached is not None:
            return cached
        scan = scan_document_text(document.text, document.title, markdown_upload)
        self._lru_set(self._scan_cache, document.id, cache_key, scan)
        store_directive_scan(self._store, document.id, scan, document.text)
        return scan

    def _legacy_check(self, document: Document) -> LegacyFilterCheck:
        """The 0.1.0 phrase-filter check for this text and metadata. Computed, never stored."""
        metadata = document.metadata or {}
        key = json.dumps(
            [content_sha256(document.text), {k: str(v) for k, v in metadata.items() if k.startswith("prompt_injection_")}],
            sort_keys=True,
        )
        cached = self._lru_get(self._legacy_cache, document.id, key)
        if cached is not None:
            return cached
        check = check_legacy_document(document.text, metadata)
        self._lru_set(self._legacy_cache, document.id, key, check)
        return check

    def _unresolved_assessment(self, doc_id: str) -> SourceAssessment:
        return SourceAssessment(
            document_id=doc_id,
            title="",
            trust_level=TRUST_UNVERIFIED,
            assistant_directed=False,
            withheld=True,
            reason=REASON_UNRESOLVED_SOURCE,
        )

    def assess(self, doc_id: str) -> SourceAssessment:
        """Assess the stored document with exactly this id.

        Anything that stops the decision being made on the whole stored
        document yields a withheld ``unresolved_source`` assessment.
        """
        report = current_screening_report()
        try:
            document = self._resolve(doc_id)
            digest = content_sha256(document.text)
            if report is not None:
                earlier = report.assessments.get(doc_id)
                if earlier is not None and not earlier.unresolved and earlier.content_sha256 == digest:
                    return earlier
            trust = effective_trust(document, self._trust_record(doc_id))
            scan = self._scan(document)
            guard_categories = _model_directed_categories(document)
            legacy = self._legacy_check(document)
        except _Unresolved:
            assessment = self._unresolved_assessment(doc_id)
        except Exception:
            logger.warning("Source screening failed for %s", doc_id, exc_info=True)
            assessment = self._unresolved_assessment(doc_id)
        else:
            current = scan.detected or bool(guard_categories)
            directed = current or legacy.held
            detectors: list[str] = []
            if scan.detected:
                detectors.append(DETECTOR_NAME)
            detectors.extend(f"prompt_guard:{category}" for category in guard_categories)
            spans = list(scan.spans) if scan.detected else []
            if legacy.held:
                detectors.append(LEGACY_FILTER_NAME)
                spans.extend(legacy.excerpts)
            title, spans = self._names_read(document, digest, spans) if directed else (document.title, spans)
            policy = report.policy if report is not None else self.policy()
            assessment = SourceAssessment(
                document_id=document.id,
                title=title,
                trust_level=trust,
                assistant_directed=directed,
                withheld=directed and trust == TRUST_UNVERIFIED and policy == POLICY_WITHHOLD,
                detectors=detectors,
                matched_spans=spans,
                reason=REASON_ASSISTANT_DIRECTED if current or not legacy.held else REASON_LEGACY_FILTERED,
                content_sha256=digest,
            )
        if report is not None:
            report.record(assessment)
        return assessment

    def assess_sources(self, doc_ids: tuple[str, ...] | list[str]) -> tuple[bool, TrustLevel]:
        """(usable, trust) for text derived from all of ``doc_ids``.

        Usable only when every source is known and none is withheld. Trust is
        verified only when every source is verified.
        """
        if not doc_ids:
            return False, TRUST_UNVERIFIED
        assessments = [self.assess(doc_id) for doc_id in doc_ids]
        if any(a.withheld for a in assessments):
            return False, TRUST_UNVERIFIED
        verified = all(a.trust_level == TRUST_VERIFIED for a in assessments)
        return True, TRUST_VERIFIED if verified else TRUST_UNVERIFIED

    def screen_chunks(self, chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
        """Drop chunks of withheld or unresolvable documents and label the rest."""
        kept: list[EvidenceChunk] = []
        report = current_screening_report()
        decisions: dict[tuple[str, ...], tuple[bool, TrustLevel, str]] = {}
        for chunk in chunks:
            sources = chunk_source_document_ids(chunk)
            if not sources:
                if report is not None:
                    report.unidentified_chunks += 1
                continue
            if sources not in decisions:
                if len(sources) == 1:
                    assessment = self.assess(sources[0])
                    decisions[sources] = not assessment.withheld, assessment.trust_level, assessment.content_sha256
                else:
                    decisions[sources] = (*self.assess_sources(sources), "")
            usable, trust, current_digest = decisions[sources]
            if not usable:
                if report is not None:
                    report.chunks_withheld += 1
                continue
            # A replacement has the same id but its screening applies only to the new text.
            digest = getattr(chunk, "source_digest", "")
            if digest and digest != current_digest:
                if report is not None:
                    report.source_changed = True
                continue
            if hasattr(chunk, "trust_level"):
                chunk.trust_level = trust
            kept.append(chunk)
        return kept

    def screen_results(self, results: list[Any]) -> list[Any]:
        """Drop retrieval results whose document is withheld or unknown."""
        kept = []
        report = current_screening_report()
        decisions: dict[str, bool] = {}
        for result in results:
            doc_id = result_source_document_id(result)
            if not doc_id:
                if report is not None:
                    report.unidentified_chunks += 1
                continue
            if doc_id not in decisions:
                decisions[doc_id] = self.assess_sources((doc_id,))[0]
            usable = decisions[doc_id]
            if not usable:
                if report is not None:
                    report.chunks_withheld += 1
                continue
            kept.append(result)
        return kept

    def is_withheld(self, doc_id: str) -> bool:
        return self.assess(doc_id).withheld

    def trust_of(self, doc_id: str | None) -> TrustLevel:
        if not doc_id:
            return TRUST_UNVERIFIED
        return self.assess(doc_id).trust_level


_COHORT_TOKEN_RE = re.compile(r"\b[a-z0-9]{2,}\b")


@dataclass
class SuspectCluster:
    """Tightly clustered near-duplicate unverified chunks (TrustRAG Stage-1)."""

    chunk_ids: list[str]
    document_ids: list[str]
    representative_chunk_id: str
    avg_similarity: float
    size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_ids": list(self.chunk_ids),
            "document_ids": list(self.document_ids),
            "representative_chunk_id": self.representative_chunk_id,
            "avg_similarity": round(self.avg_similarity, 4),
            "size": self.size,
        }


@dataclass
class CohortSecurityReport:
    """Evidence-cohort diversity and corpus-poisoning cluster analysis."""

    total_chunks: int
    unique_sources: int
    verified_sources: int
    unverified_sources: int
    single_source_dominance: bool
    dominant_source_id: str | None = None
    dominant_source_share: float = 0.0
    suspect_clusters: list[SuspectCluster] = field(default_factory=list)
    anomaly_detected: bool = False
    deduped_chunk_ids: list[str] = field(default_factory=list)
    similarity_method: str = "lexical"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_chunks": self.total_chunks,
            "unique_sources": self.unique_sources,
            "verified_sources": self.verified_sources,
            "unverified_sources": self.unverified_sources,
            "single_source_dominance": self.single_source_dominance,
            "dominant_source_id": self.dominant_source_id,
            "dominant_source_share": round(self.dominant_source_share, 4),
            "suspect_cluster_count": len(self.suspect_clusters),
            "suspect_clusters": [c.to_dict() for c in self.suspect_clusters],
            "anomaly_detected": self.anomaly_detected,
            "deduped_chunk_ids": list(self.deduped_chunk_ids),
            "similarity_method": self.similarity_method,
        }


def _lexical_feature_counter(text: str) -> Counter[str]:
    words = _COHORT_TOKEN_RE.findall((text or "").lower())
    counts: Counter[str] = Counter(words)
    for i in range(len(words) - 1):
        counts[f"{words[i]}_{words[i + 1]}"] += 1
    return counts


def _counter_cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b[k] for k, val in a.items() if k in b)
    if dot <= 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _vector_cosine(v1: Any, v2: Any) -> float | None:
    try:
        vals1 = [float(x) for x in v1]
        vals2 = [float(x) for x in v2]
    except (TypeError, ValueError):
        return None
    if not vals1 or len(vals1) != len(vals2):
        return None
    dot = sum(a * b for a, b in zip(vals1, vals2, strict=True))
    norm1 = math.sqrt(sum(a * a for a in vals1))
    norm2 = math.sqrt(sum(b * b for b in vals2))
    if norm1 <= 0.0 or norm2 <= 0.0:
        return None
    return dot / (norm1 * norm2)


def analyze_evidence_cohort(
    chunks: list[Any],
    embeddings: Any | None = None,
    *,
    similarity_threshold: float = 0.85,
    min_cluster_size: int = 2,
    dominance_threshold: float = 0.75,
    min_chunks_for_dominance: int = 3,
    lexical_similarity_threshold: float = 0.72,
) -> CohortSecurityReport:
    """Analyze a screened evidence cohort for source dominance and poisoning clusters.

    Implements TrustRAG Stage-1 tight-similarity cluster detection over unverified
    chunks. Verified chunks are counted for provenance diversity but never treated
    as suspect poisoning clusters.
    """
    if not chunks:
        return CohortSecurityReport(
            total_chunks=0,
            unique_sources=0,
            verified_sources=0,
            unverified_sources=0,
            single_source_dominance=False,
        )

    source_counts: Counter[str] = Counter()
    all_sources: set[str] = set()
    verified_sources_set: set[str] = set()
    unverified_indices: list[int] = []

    for idx, chunk in enumerate(chunks):
        doc_ids = chunk_source_document_ids(chunk)
        primary_source = doc_ids[0] if doc_ids else str(getattr(chunk, "id", f"chunk-{idx}"))
        source_counts[primary_source] += 1
        effective_ids = doc_ids or (primary_source,)
        all_sources.update(effective_ids)
        trust = TRUST_VERIFIED if getattr(chunk, "trust_level", TRUST_UNVERIFIED) == TRUST_VERIFIED else TRUST_UNVERIFIED
        if trust == TRUST_VERIFIED:
            verified_sources_set.update(effective_ids)
        else:
            unverified_indices.append(idx)

    dominant_source_id: str | None = None
    dominant_source_share = 0.0
    if source_counts:
        dominant_source_id, dominant_count = source_counts.most_common(1)[0]
        dominant_source_share = dominant_count / len(chunks)

    single_source_dominance = (
        len(chunks) >= min_chunks_for_dominance and dominant_source_share >= dominance_threshold
    )

    # Resolve optional embeddings for unverified chunks
    unverified_vecs: dict[int, Any] = {}
    if embeddings is not None:
        if isinstance(embeddings, dict):
            for idx in unverified_indices:
                cid = str(getattr(chunks[idx], "chunk_id", None) or getattr(chunks[idx], "id", ""))
                alt_cid = str(getattr(chunks[idx], "id", ""))
                vec = embeddings.get(cid)
                if vec is None and alt_cid:
                    vec = embeddings.get(alt_cid)
                if vec is not None:
                    unverified_vecs[idx] = vec
        else:
            try:
                if len(embeddings) == len(chunks):
                    for idx in unverified_indices:
                        if embeddings[idx] is not None:
                            unverified_vecs[idx] = embeddings[idx]
            except TypeError:
                pass

    use_embeddings = len(unverified_vecs) >= min_cluster_size and len(unverified_vecs) == len(unverified_indices)
    similarity_method = "embeddings" if use_embeddings else "lexical"
    active_threshold = similarity_threshold if use_embeddings else lexical_similarity_threshold

    suspect_clusters: list[SuspectCluster] = []
    if len(unverified_indices) >= min_cluster_size:
        lexical_features: dict[int, Counter[str]] = {}
        if not use_embeddings:
            for idx in unverified_indices:
                text = getattr(chunks[idx], "novelty_text", None) or getattr(chunks[idx], "snippet", "")
                lexical_features[idx] = _lexical_feature_counter(str(text))

        adj: dict[int, list[int]] = {idx: [] for idx in unverified_indices}
        pair_sims: dict[tuple[int, int], float] = {}

        for pos_a, idx_a in enumerate(unverified_indices):
            for idx_b in unverified_indices[pos_a + 1:]:
                if use_embeddings:
                    sim = _vector_cosine(unverified_vecs[idx_a], unverified_vecs[idx_b])
                    if sim is None:
                        continue
                else:
                    sim = _counter_cosine(lexical_features[idx_a], lexical_features[idx_b])
                pair_sims[(idx_a, idx_b)] = sim
                pair_sims[(idx_b, idx_a)] = sim
                if sim >= active_threshold:
                    adj[idx_a].append(idx_b)
                    adj[idx_b].append(idx_a)

        visited: set[int] = set()
        for start in unverified_indices:
            if start in visited:
                continue
            comp: list[int] = []
            queue: deque[int] = deque([start])
            visited.add(start)
            while queue:
                cur = queue.popleft()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            if len(comp) < min_cluster_size:
                continue
            comp.sort()  # Preserve original retrieval order; index 0 is representative
            sims: list[float] = []
            for p_i, i_a in enumerate(comp):
                for i_b in comp[p_i + 1:]:
                    sim_val = pair_sims.get((i_a, i_b))
                    if sim_val is not None:
                        sims.append(sim_val)
            avg_sim = sum(sims) / len(sims) if sims else 0.0
            if avg_sim < active_threshold * 0.9:
                continue
            cluster_chunk_ids = [str(getattr(chunks[i], "id", f"chunk-{i}")) for i in comp]
            cluster_doc_ids = list(
                dict.fromkeys(
                    doc_id
                    for i in comp
                    for doc_id in (chunk_source_document_ids(chunks[i]) or (str(getattr(chunks[i], "id", "")),))
                    if doc_id
                )
            )
            suspect_clusters.append(
                SuspectCluster(
                    chunk_ids=cluster_chunk_ids,
                    document_ids=cluster_doc_ids,
                    representative_chunk_id=cluster_chunk_ids[0],
                    avg_similarity=avg_sim,
                    size=len(comp),
                )
            )

    return CohortSecurityReport(
        total_chunks=len(chunks),
        unique_sources=len(all_sources),
        verified_sources=len(verified_sources_set),
        unverified_sources=len(all_sources - verified_sources_set),
        single_source_dominance=single_source_dominance,
        dominant_source_id=dominant_source_id,
        dominant_source_share=dominant_source_share,
        suspect_clusters=suspect_clusters,
        anomaly_detected=bool(suspect_clusters),
        similarity_method=similarity_method,
    )


def apply_cohort_guard(
    chunks: list[Any],
    policy: str = "flag",
    embeddings: Any | None = None,
    **kwargs: Any,
) -> tuple[list[Any], CohortSecurityReport | None]:
    """Apply ``corpus_poisoning_guard`` policy ('off', 'flag', 'dedupe_cluster')."""
    normalized = (policy or "flag").strip().lower()
    if normalized == "off":
        return chunks, None
    report = analyze_evidence_cohort(chunks, embeddings=embeddings, **kwargs)
    if normalized != "dedupe_cluster" or not report.suspect_clusters:
        return chunks, report
    drop_ids: set[str] = set()
    for cluster in report.suspect_clusters:
        for cid in cluster.chunk_ids:
            if cid != cluster.representative_chunk_id:
                drop_ids.add(cid)
    kept: list[Any] = []
    deduped: list[str] = []
    for chunk in chunks:
        cid = str(getattr(chunk, "id", ""))
        if cid in drop_ids:
            deduped.append(cid)
        else:
            kept.append(chunk)
    report.deduped_chunk_ids = deduped
    return kept, report


__all__ = [
    "CohortSecurityReport",
    "LANGEXTRACT_SKIPPED_KEY",
    "MODEL_DIRECTED_GUARD_CATEGORIES",
    "POLICY_FLAG",
    "POLICY_WITHHOLD",
    "PROMPT_INJECTION_CATEGORIES_KEY",
    "REASON_ASSISTANT_DIRECTED",
    "REASON_LEGACY_FILTERED",
    "REASON_UNRESOLVED_SOURCE",
    "SERVER_OWNED_METADATA_KEYS",
    "ScreeningReport",
    "SourceAssessment",
    "SourceScreener",
    "SuspectCluster",
    "TRUST_UNVERIFIED",
    "TRUST_VERIFIED",
    "analyze_evidence_cohort",
    "apply_cohort_guard",
    "begin_screening_report",
    "chunk_source_document_ids",
    "content_sha256",
    "current_screening_report",
    "effective_trust",
    "end_screening_report",
    "history_proof",
    "parse_stored_scan",
    "result_source_document_id",
    "scan_document_text",
    "screen_history",
    "store_directive_scan",
    "strip_server_owned_metadata",
    "outside_request_report",
    "withheld_notice",
]
