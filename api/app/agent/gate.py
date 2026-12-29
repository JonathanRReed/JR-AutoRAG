"""The one place that decides what a caller may see. Every command gets its documents here, for a saved citation id too.

Rules for single files or people belong into ``Gate._refuses``.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import PurePath
from typing import TYPE_CHECKING, Any

from ..core.added_lines import added_lines
from ..core.contextual_enrichment import ContextualEnricher
from ..core.document_acl import get_acl_enforcer, resolve_acl_defaults
from ..core.auth import get_auth
from ..core.documents import Document, content_sha256, normalize_title
from ..core.ingest import _LANGEXTRACT_SYNTHETIC_BEGIN, _LANGEXTRACT_SYNTHETIC_END
from ..core.markdown_text import uses_hash_headings
from ..core.masked import MaskedDocument
from ..core.pdf_pages import parse_page_ranges
from ..core.pii_detector import mask_texts
from ..core.places import Places, from_metadata, place_of
from ..core.source_screening import REASON_UNRESOLVED_SOURCE
from .contract import without_controls
from .fold import Folded

if TYPE_CHECKING:
    from ..services import ServiceContainer

MISSING, WITHHELD = "missing", "withheld"
# Stands for each letter that is not from the document itself. No quote and no search can match it.
_NOT_ORIGINAL = "\0"
_MOST_VIEWS = 512
_CUT_WORDS = re.compile("[\u00ad\u200b\u2060\ufeff]|[^\\W_][-\u2010\u2011,.]\\s*\n")
_NUMBERED = re.compile(r"(?P<name>.+) \((?P<number>\d+)\)", re.DOTALL)
_SAVED = re.compile(r"(?P<path>.*), saved (?P<day>\d{4}-\d{2}-\d{2}) [\d:]+", re.DOTALL)


class Closed(Exception):
    """This caller doesn't get the document. ``reason`` is all that may be said about it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class View:
    """A document as a caller may see it. Every place in ``text`` is the same as in the stored text."""

    id: str
    title: str
    path: str
    text: str
    version: str  # SHA-256 of the stored text
    file_sha256: str
    type: str
    date: str
    trust: str
    places: Places | None
    labels: dict[int, str]
    scanned: frozenset[int]
    redacted: bool
    filtered: bool
    hash_headings: bool = field(repr=False, default=True)

    @cached_property
    def folded(self) -> Folded:
        return Folded(self.text)

    @cached_property
    def headings(self) -> tuple[list[int], list[str]]:
        return ContextualEnricher()._index_headings(self.text, hash_headings=self.hash_headings)

    def section(self, start: int, end: int) -> str:
        return " ".join(ContextualEnricher.extract_section_header(start, end, self.headings).split())

    def place(self, start: int, end: int) -> dict[str, Any]:
        """The first and last page with the numbers printed on them, the slides or the sheets, as far as they are known."""
        first, last = place_of(self.places, start), place_of(self.places, end - 1)
        if self.type != "pdf":
            return {self.places.kind: first, f"{self.places.kind}_end": last} if self.places else {}
        found: dict[str, Any] = {"page": first, "page_end": last, "page_label": self.labels.get(first),  # type: ignore[arg-type]
                                 "page_label_end": self.labels.get(last)}  # type: ignore[arg-type]
        if any(name in self.scanned for name, a, b in (self.places.spans if self.places else ()) if a < end and b > start):
            found["scanned"] = True
        return found

    def clip(self, start: int, end: int) -> tuple[int, int]:
        """The first run of the document's own text in this range, without blanks at its ends. Empty when there is none."""
        text = self.text
        while start < end and (text[start].isspace() or text[start] == _NOT_ORIGINAL):
            start += 1
        stop = text.find(_NOT_ORIGINAL, start, end)
        end = stop if stop >= 0 else end
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end


def path_of(document: Document) -> str:
    """Where the file was read from, or its name when it was uploaded."""
    metadata = document.metadata
    if path := metadata.get("source_path"):
        return path
    if saved := _SAVED.fullmatch(metadata.get("watch_file") or ""):
        return saved["path"]
    return metadata.get("original_filename") or metadata.get("filename") or ""


def number_of(document: Document) -> tuple[str, int]:
    """The title without the number that was put behind it because another document had the same, and that number."""
    found = _NUMBERED.fullmatch(document.title)
    if found and unicodedata.normalize("NFC", path_of(document)).endswith(unicodedata.normalize("NFC", found["name"])):
        return found["name"], int(found["number"])
    return document.title, 1


def day_of(document: Document) -> str:
    """The day the file was saved, or added when that is not known."""
    metadata = document.metadata
    saved = _SAVED.fullmatch(metadata.get("watch_file") or "")
    return metadata.get("source_modified") or (saved["day"] if saved else "") or str(metadata.get("uploaded_at") or "")[:10]


def type_of(document: Document) -> str:
    name = document.metadata.get("original_filename") or document.metadata.get("filename") or path_of(document)
    return PurePath(name).suffix.lower().lstrip(".") or "txt"


def _made_by_the_app(document: Document) -> Iterator[tuple[int, int]]:
    text = document.text
    start = text.find(_LANGEXTRACT_SYNTHETIC_BEGIN)
    if start >= 0:  # A language model wrote these.
        end = text.rfind(_LANGEXTRACT_SYNTHETIC_END)
        yield start, end + len(_LANGEXTRACT_SYNTHETIC_END) if end > start else len(text)
    for line in added_lines(document):
        yield line.start, line.end


@dataclass(frozen=True)
class _Known:
    """What was worked out for a document, with personal data masked in every name when redaction is on."""

    document: Document
    title: str  # Without the number behind it. ``Gate.title`` gives the one to show.
    path: str
    type: str
    places: Places | None
    labels: dict[int, str]
    masked: MaskedDocument | None  # Only when some letter is masked, in the text or in the title.
    cuts_words: bool  # The keyword index holds only the halves of some word or number in it.


def _known(document: Document, redact: bool) -> _Known:
    places, labels = from_metadata(document.metadata)
    names = [number_of(document)[0], path_of(document), type_of(document)]
    stored_title = names[0]
    masked = None
    if redact:
        spans = places.spans if places else []
        inside = [name for name, *_ in spans if isinstance(name, str)]
        text, *seen = mask_texts(document.text, *names, *inside, *labels.values())
        names, seen = seen[:3], seen[3:]
        if places and inside:
            shown = iter(seen[:len(inside)])
            places = places._replace(spans=[(next(shown) if isinstance(name, str) else name, a, b) for name, a, b in spans])
        labels = dict(zip(labels, seen[len(inside):], strict=True))
        # A file called "anna@firma.example" has no type, and its ending is part of the address.
        names[2] = "txt" if "\u2588" in names[1][-len(names[2]):] else names[2]
        if text != document.text or names[0] != stored_title:
            masked = MaskedDocument(content_sha256(document.text), names[0], text)
    title, path, kind = (without_controls(name) for name in names)
    return _Known(document, title, path, kind, places, labels, masked, _CUT_WORDS.search(document.text) is not None)


def _view(known: _Known, title: str, trust: str, redact: bool) -> View:
    document = known.document
    text = without_controls(known.masked.text if known.masked else document.text)
    for start, end in _made_by_the_app(document):
        text = text[:start] + _NOT_ORIGINAL * (end - start) + text[end:]
    metadata = document.metadata
    return View(
        id=document.id, title=title, path=known.path, text=text, version=content_sha256(document.text),
        file_sha256=metadata.get("file_bytes_sha256", ""), type=known.type,
        date=day_of(document), trust=trust, places=known.places, labels=known.labels,
        scanned=frozenset(parse_page_ranges(metadata.get("pages_ocr", ""))), redacted=redact,
        filtered="[FILTERED]" in document.text and "prompt_injection_attempts" in metadata,
        hash_headings=uses_hash_headings(metadata),
    )


class Views:
    """What was worked out for each document. It outlives a request; whether a caller may see it is asked every time."""

    def __init__(self) -> None:
        self._views: OrderedDict[str, tuple[_Known, tuple[str, str], View]] = OrderedDict()
        self._screened: dict[str, tuple[str, tuple[Any, ...], Any]] = {}
        self._known: dict[str, tuple[bool, _Known]] = {}
        self._lock = threading.Lock()

    def screened(self, container: ServiceContainer, document: Document, state: tuple[Any, ...]) -> Any:
        seen = self._screened.get(document.id)
        if seen is None or seen[0] is not document.text or seen[1] != state:
            assessment = container.orchestrator.assess_source(document.id)
            if assessment.content_sha256 != content_sha256(document.text):
                # Replaced this very moment. The decision is about another text, so this one stays closed.
                return replace(assessment, withheld=True, reason=REASON_UNRESOLVED_SOURCE)
            seen = self._screened[document.id] = (document.text, state, assessment)
        return seen[2]

    def known(self, document: Document, redact: bool) -> _Known:
        seen = self._known.get(document.id)
        if seen is None or seen[0] != redact or seen[1].document is not document:
            seen = self._known[document.id] = (redact, _known(document, redact))
        return seen[1]

    def new_letters(self, documents: list[Document]) -> int:
        """How long the texts are in which nobody has looked for personal data yet."""
        return sum(len(document.text) for document in documents
                   if (seen := self._known.get(document.id)) is None or seen[1].document is not document)

    def view(self, document: Document, title: str, trust: str, redact: bool) -> View:
        known = self.known(document, redact)
        with self._lock:
            seen = self._views.get(document.id)
            if seen is not None and seen[0] is known and seen[1] == (title, trust):
                self._views.move_to_end(document.id)
                return seen[2]
        view = _view(known, title, trust, redact)
        with self._lock:
            self._views[document.id] = (known, (title, trust), view)
            self._views.move_to_end(document.id)
            while len(self._views) > _MOST_VIEWS:
                self._views.popitem(last=False)
        return view


class Gate:
    """One caller's way to the documents, for one request."""

    def __init__(self, container: ServiceContainer, views: Views, user_id: str | None, admin: bool = False) -> None:
        self._container, self._views, self.user, self._admin = container, views, user_id, admin
        default_public, _ = resolve_acl_defaults(get_auth().require_auth())
        self._rules = get_acl_enforcer(default_public=default_public)
        orchestrator = container.orchestrator
        self.redacts = orchestrator.pii_redaction_state().active
        self.screening = (container.document_store.get_screening_revision(), orchestrator.screening_policy())

    def _refuses(self, document: Document) -> str:
        """Why the caller doesn't get this document, or nothing."""
        if not self._rules.check_access(document.id, self.user, "read")[0]:
            return MISSING  # That it exists is not said either.
        assessment = self._views.screened(self._container, document, self.screening)
        return WITHHELD if assessment.withheld else ""

    def open(self, document_id: str) -> View:
        document = self._container.document_store.get(document_id)
        reason = MISSING if document is None else self._refuses(document)
        if document is None or reason:
            raise Closed(reason)
        trust = self._views.screened(self._container, document, self.screening).trust_level
        return self._views.view(document, self.title(document), trust, self.redacts)

    @cached_property
    def _same_names(self) -> dict[str, list[tuple[int, str]]]:
        """The stored numbers and ids of this caller's documents, for each name that some document shares."""
        found: dict[str, list[tuple[int, str]]] = {}
        numbered = {normalize_title(name) for d in self._container.document_store.list() if (name := number_of(d)[0]) != d.title}
        for document in self._container.document_store.list():
            name, number = number_of(document)
            if normalize_title(name) in numbered and not self._refuses(document):
                found.setdefault(normalize_title(name), []).append((number, document.id))
        return found

    def title(self, document: Document) -> str:
        """The title, with a number when this caller has several documents of that name."""
        name, number = number_of(document)
        title = self.known(document).title
        if name == document.title:
            return title
        before = sum(other < (number, document.id) for other in self._same_names.get(normalize_title(name), ()))
        return f"{title} ({before + 1})" if before else title

    def masked(self, document: Document) -> MaskedDocument | None:
        """What search has to use in place of the stored text and title, or None when both may be used as they are."""
        known, title = self.known(document), self.title(document)
        if number_of(document)[0] == document.title or title == document.title and not known.masked:
            return known.masked
        return MaskedDocument(content_sha256(document.text), title, known.masked.text if known.masked else document.text)

    def known(self, document: Document) -> _Known:
        return self._views.known(document, self.redacts)

    def names(self, *names: str) -> list[str]:
        """Names of files that need not be in the index, masked in the same way."""
        return mask_texts(*names) if self.redacts else list(names)

    def may_replace(self, document: Document) -> bool:
        """As for an upload in the app: without keys everyone may, and a key needs the right to this very document."""
        return self._admin or not get_auth().require_auth() or self._rules.check_access(document.id, self.user, "write")[0]

    def documents(self) -> tuple[list[Document], list[tuple[str, str]]]:
        """The documents that this caller may see, and the id and reason of those that screening holds back."""
        seen, held = [], []
        for document in self._container.document_store.list():
            reason = self._refuses(document)
            if not reason:
                seen.append(document)
            elif reason == WITHHELD:
                held.append((document.id, self._views.screened(self._container, document, self.screening).reason))
        return seen, held
