"""Documents as the document view shows them: their titles, texts, file names and previews.

Where original pages are refused and redaction is on, personal data in them is masked. Each mask is as long as what it hides, so places in the
text stay right. Everybody else sees their documents as they are.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .auth import get_auth
from .document_parser import build_preview_from_document_metadata
from .documents import Document, content_sha256
from .local_first import current_original_pages_state, original_pages_state
from .persistence import _atomic_write_text
from .pii_detector import FILTERED, mask_texts, masking_rules, pii_redaction_state
from .places import PAGE_LABELS_KEY, PLACES_KEY

logger = logging.getLogger(__name__)

FACTS_BEGIN = "[[LANGEXTRACT_SYNTHETIC_FACTS_BEGIN]]"
FACTS_END = "[[LANGEXTRACT_SYNTHETIC_FACTS_END]]"
FACTS_RULES = "langextract_masking"
FACTS_START = "langextract_start"

_PREVIEW_KEY = "parser_preview_json"
_HEADINGS_KEY = "parser_headings_json"
_JSON_KEYS = (PLACES_KEY, PAGE_LABELS_KEY, _HEADINGS_KEY)
# Another number when ``_masked`` picks other texts of a document, or in another order.
_LAYOUT = 1
_HASH = re.compile(r"[0-9a-fA-F]{64}")


def is_masked(container: Any) -> bool:
    """Whether the document view hides personal data: redaction is on, and original pages are refused."""
    orchestrator = getattr(container, "orchestrator", None)
    if hasattr(orchestrator, "pii_redaction_state"):
        redaction = orchestrator.pii_redaction_state()
    else:
        redaction = pii_redaction_state(bool(container.config_store.read().data_policy.pii_redaction_required))
    return redaction.active and not current_original_pages_state(container).allowed


def search_masking(config: Any) -> str:
    """The rules that search has to mask by under these settings, or nothing where the document view masks nothing."""
    redaction = pii_redaction_state(bool(config.data_policy.pii_redaction_required))
    pages = original_pages_state(config.data_policy.show_original_pages, pii_env_enabled=redaction.env_enabled)
    return f"{masking_rules()} facts-2" if redaction.active and not pages.allowed else ""


def may_verify(request: Any) -> bool:
    """Whether this caller may mark documents verified, which takes the hash of the stored text."""
    return not get_auth().require_auth() or "admin" in getattr(request.state, "scopes", [])


def gives_hash(container: Any, request: Any) -> bool:
    """Whether this caller gets the hash of a text that is masked for them. Only marking a document verified takes it."""
    return may_verify(request) or not is_masked(container)


def _strings(value: Any, change: Callable[[str], str]) -> Any:
    """A copy of a JSON value with every string in it changed."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {key: _strings(item, change) for key, item in value.items()}
    return [_strings(item, change) for item in value] if isinstance(value, list) else value


def mask_strings(value: Any) -> Any:
    """A copy of a JSON value with personal data masked in every string. What is found in one is masked in all.

    A string that is a hash stays, because its digits can look like a number of somebody's.
    """
    found = _to_mask(value)
    return _with_masks(value, mask_texts(*found, stored=True))


def _to_mask(value: Any) -> list[str]:
    found: list[str] = []
    _strings(value, lambda text: text if _HASH.fullmatch(text) else found.append(text) or text)
    return found


def _with_masks(value: Any, masked: list[str]) -> Any:
    rest = iter(masked)
    return _strings(value, lambda text: text if _HASH.fullmatch(text) else next(rest))


def names_shown(container: Any, value: Any) -> Any:
    """File names and titles in another answer of the app, masked where the document view is."""
    return mask_strings(value) if is_masked(container) else value


def _left_out(document: Document) -> tuple[str, ...]:
    """The preview has its own route. The headings are the file's, so they can hold phrases that aren't in the text."""
    return (_PREVIEW_KEY, _HEADINGS_KEY) if FILTERED in document.text else (_PREVIEW_KEY,)


# The texts that have masks, by their number in ``_to_mask``, with where each mask begins and ends.
Masks = dict[str, list[list[int]]]


def _places_of(texts: list[str], masked: list[str]) -> Masks:
    return {str(at): [[run.start(), run.end()] for run in re.finditer("█+", new)] for at, (old, new) in enumerate(zip(texts, masked, strict=True)) if old != new}


def _masked_at(texts: list[str], places: Masks) -> list[str]:
    masked = list(texts)
    for number, runs in places.items():
        parts, at = [], 0
        for start, end in runs:
            parts += [masked[int(number)][at:start], "█" * (end - start)]
            at = end
        masked[int(number)] = "".join([*parts, masked[int(number)][at:]])
    return masked


def _whole(document: Document) -> list[Any]:
    """Everything the document view shows of a document: title, text, and the names and values of its metadata."""
    # The hashes of the text and of the file are left out, see ``gives_hash``.
    metadata: dict[str, Any] = {}
    left_out = _left_out(document)
    for key, value in document.metadata.items():
        if key in left_out or isinstance(value, str) and _HASH.fullmatch(value):
            continue
        if key in _JSON_KEYS:
            try:
                value = json.loads(value)
            except (TypeError, ValueError):
                pass
        metadata[key] = value
    return [document.title, document.text, list(metadata), list(metadata.values())]


def texts_of(document: Document) -> list[str]:
    """The texts the document view searches together. A value found in one of them is masked in all."""
    return _to_mask(_whole(document))


def masked_fields(document: Document | None, *fields: str) -> list[str]:
    """Mask a question or instructions with the same context as the document."""
    context = texts_of(document) if document else []
    return mask_texts(*context, *fields, stored=True)[len(context):]


def _masked(document: Document, places: Masks | None = None) -> tuple[Document, Masks]:
    """The masked document, and where its masks are. With ``places`` from an earlier time nothing is searched."""
    whole = _whole(document)
    texts = _to_mask(whole)
    masked = mask_texts(*texts, stored=True) if places is None else _masked_at(texts, places)
    title, text, names, values = _with_masks(whole, masked)
    metadata = {name: value if isinstance(value, str) else json.dumps(value, separators=(",", ":")) for name, value in zip(names, values, strict=True)}
    # Keep positions, but leave out added facts unless they came from this view.
    if document.metadata.get("langextract_status") == "ok" and document.metadata.get(FACTS_RULES) != masking_rules():
        # Older extractions have counts but no offset. The app appended its block after all the original text.
        offset = document.metadata.get(FACTS_START, "")
        if offset.isdecimal() and len(offset) <= 12:
            start = int(offset)
        elif any(document.metadata.get(f"langextract_{kind}_count", "0") != "0" for kind in ("entities", "relations", "claims", "warnings")):
            start = text.rfind(FACTS_BEGIN)
        else:
            start = -1
        if start >= 0 and text.startswith(FACTS_BEGIN, start) and text.rstrip().endswith(FACTS_END):
            text = text[:start] + " " * (len(text) - start)
    return Document(id=document.id, title=title, text=text, metadata=metadata), _places_of(texts, masked) if places is None else places


class DocumentView:
    """What was masked, kept for as long as the document is the same.

    To search a text takes a few milliseconds. So that a start doesn't have to do it again for all of them, the file at ``path`` keeps where the masks
    are, and no text. Each entry only fits the same document under the same rules, and a file that was damaged or changed isn't used.
    """

    def __init__(self, path: Path | None = None, secret: Callable[[], bytes] | None = None) -> None:
        self._kept: dict[str, tuple[str, str, dict[str, str], str, Document]] = {}
        self._places: dict[str, tuple[str, Masks]] = {}
        self._digests: dict[str, tuple[str, str]] = {}
        self._path, self._secret = path, secret
        self._key: bytes | None = None
        self._read = path is None or secret is None
        self._changed = False
        self._lock = threading.Lock()
        self._ended = threading.Event()

    def prepare(self, store: Any) -> None:
        """Mask all documents now, so that nobody waits for it."""
        documents = store.list()
        for document in documents:
            if self._ended.is_set():
                return
            self.masked(document)
        self.forget_others(document.id for document in store.list())
        self._save()

    def close(self) -> None:
        self._ended.set()

    def masked(self, document: Document) -> Document:
        return self.all_masked([document])[0]

    def all_masked(self, documents: Iterable[Document]) -> list[Document]:
        rules = masking_rules()
        return [self._one_masked(document, rules) for document in documents]

    def _one_masked(self, document: Document, rules: str) -> Document:
        with self._lock:
            seen = self._kept.get(document.id)
            if seen is None or seen[:4] != (document.title, document.text, document.metadata, rules):
                shown = self._masked(document, rules)
                if shown.text == document.text:
                    shown.text = document.text  # One copy of it is enough.
                seen = self._kept[document.id] = (document.title, document.text, dict(document.metadata), rules, shown)
            return seen[4]

    def digest(self, document: Document) -> str:
        """The hash of the stored text. A text that was hashed before is not read again."""
        with self._lock:
            seen = self._digests.get(document.id)
            if seen is None or seen[0] is not document.text:
                seen = self._digests[document.id] = (document.text, content_sha256(document.text))
            return seen[1]

    def forget_others(self, ids: Iterable[str]) -> None:
        """Keep only these documents."""
        ids = set(ids)
        with self._lock:
            for kept in (self._kept, self._digests):
                for gone in kept.keys() - ids:
                    del kept[gone]
            for gone in self._places.keys() - ids:
                del self._places[gone]
                self._changed = True

    def forget_deleted(self, ids: Iterable[str]) -> None:
        """Keep only these documents, in the file too."""
        with self._lock:
            self._read_file()
        self.forget_others(ids)
        self._save()

    def _read_file(self) -> None:
        if not self._read and self._path is not None:
            self._places, self._read = self._load(self._path), True

    def _masked(self, document: Document, rules: str) -> Document:
        if self._path is None or self._secret is None:
            return _masked(document)[0]
        self._read_file()
        # Not sorted: the masks are counted in the order of the metadata.
        key = self._sign(json.dumps([document.title, document.text, document.metadata, rules, _LAYOUT]))
        known = self._places.get(document.id)
        shown, places = _masked(document, known[1] if known and known[0] == key else None)
        if not known or known[0] != key:
            self._places[document.id], self._changed = (key, places), True
        return shown

    def _sign(self, text: str) -> str:
        if self._key is None:
            assert self._secret is not None
            self._key = self._secret()
        return hmac.new(self._key, b"document view\0" + text.encode(), hashlib.sha256).hexdigest()

    def _load(self, path: Path) -> dict[str, tuple[str, Masks]]:
        try:
            seal, _, text = path.read_text().partition("\n")
            if hmac.compare_digest(seal, self._sign(text)):
                return {ident: (key, places) for ident, (key, places) in json.loads(text).items()}
            logger.warning("%s was changed or belongs to other documents, so it is made again", path)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            logger.warning("%s could not be read, so it is made again", path)
        return {}

    def _save(self) -> None:
        with self._lock:
            if not self._changed or self._path is None:
                return
            text = json.dumps(self._places, separators=(",", ":"))
            try:
                _atomic_write_text(self._path, f"{self._sign(text)}\n{text}")
                self._changed = False
            except OSError:
                logger.warning("%s could not be written, so the next start searches the documents again", self._path)


class MaskedStore:
    """The store for a search over masked texts: every document in it is the one that the document view shows."""

    def __init__(self, stored: Any, view: DocumentView) -> None:
        self.stored, self.view = stored, view
        self._revision: str | None = None
        self._texts: dict[str, str] = {}
        self._change: tuple[int, str | None] = (0, None)
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        if name == "stored":  # While it is copied.
            raise AttributeError(name)
        return getattr(self.stored, name)

    def get(self, doc_id: str) -> Document | None:
        document = self.stored.get(doc_id)
        return None if document is None else self.view.masked(document)

    def list(self) -> list[Document]:
        return self.view.all_masked(self.stored.list())

    def last_text_change(self) -> tuple[int, str | None]:
        """As in the store, for the masked texts. Another title or file name can change them too."""
        with self._lock:
            revision = self.stored.get_revision()
            if revision != self._revision:
                texts = {document.id: document.text for document in self.list()}
                changed = [doc_id for doc_id in self._texts.keys() | texts.keys() if self._texts.get(doc_id) != texts.get(doc_id)]
                if changed:
                    self._change = self._change[0] + min(len(changed), 2), changed[0] if len(changed) == 1 else None
                    self.view.forget_others(texts)
                self._texts, self._revision = texts, revision
            return self._change


def shown(container: Any, document: Document, masked: bool) -> Document:
    """The document as the document view gives it out, with ``masked`` from ``is_masked``. The stored one doesn't change."""
    if masked:
        view = getattr(container, "document_view", None)
        return view.masked(document) if view is not None else _masked(document)[0]
    left_out = _left_out(document)
    return Document(document.id, document.title, document.text, {key: value for key, value in document.metadata.items() if key not in left_out})


def preview_of(document: Document, view: Document, masked: bool) -> dict[str, object]:
    """The first blocks and pages. ``view`` is what ``shown`` gave for this document, and they never hold more than its text does."""
    metadata = view.metadata
    stored = document.metadata.get(_PREVIEW_KEY)
    if stored and view.text == document.text and FILTERED not in document.text:
        if masked:
            try:
                stored = json.dumps(mask_strings(json.loads(stored)))
            except (TypeError, ValueError):
                stored = ""
        metadata = {**metadata, _PREVIEW_KEY: stored}
    return build_preview_from_document_metadata(metadata, view.text)
