"""Documents as the document view shows them: their titles, texts, file names and previews.

Where original pages are refused and redaction is on, personal data in them is masked. Each mask is as long as what it hides, so places in the
text stay right. Everybody else sees their documents as they are.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterable
from typing import Any

from .auth import get_auth
from .document_parser import build_preview_from_document_metadata
from .documents import Document
from .local_first import current_original_pages_state
from .pii_detector import FILTERED, mask_texts, masking_rules, pii_redaction_state
from .places import PAGE_LABELS_KEY, PLACES_KEY

_PREVIEW_KEY = "parser_preview_json"
_HEADINGS_KEY = "parser_headings_json"
_JSON_KEYS = (PLACES_KEY, PAGE_LABELS_KEY, _HEADINGS_KEY)
_HASH = re.compile(r"[0-9a-fA-F]{64}")


def is_masked(container: Any) -> bool:
    """Whether the document view hides personal data: redaction is on, and original pages are refused."""
    orchestrator = getattr(container, "orchestrator", None)
    if hasattr(orchestrator, "pii_redaction_state"):
        redaction = orchestrator.pii_redaction_state()
    else:
        redaction = pii_redaction_state(bool(container.config_store.read().data_policy.pii_redaction_required))
    return redaction.active and not current_original_pages_state(container).allowed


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
    found: list[str] = []
    _strings(value, lambda text: text if _HASH.fullmatch(text) else found.append(text) or text)
    masked = iter(mask_texts(*found, stored=True))
    return _strings(value, lambda text: text if _HASH.fullmatch(text) else next(masked))


def names_shown(container: Any, value: Any) -> Any:
    """File names and titles in another answer of the app, masked where the document view is."""
    return mask_strings(value) if is_masked(container) else value


def _left_out(document: Document) -> tuple[str, ...]:
    """The preview has its own route. The headings are the file's, so they can hold phrases that aren't in the text."""
    return (_PREVIEW_KEY, _HEADINGS_KEY) if FILTERED in document.text else (_PREVIEW_KEY,)


def _masked(document: Document) -> Document:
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
    title, text, names, values = mask_strings([document.title, document.text, list(metadata), list(metadata.values())])
    metadata = {name: value if isinstance(value, str) else json.dumps(value, separators=(",", ":")) for name, value in zip(names, values, strict=True)}
    return Document(id=document.id, title=title, text=text, metadata=metadata)


class DocumentView:
    """What was masked, kept for as long as the document is the same. It's worked out once for each document, which can take a few milliseconds."""

    def __init__(self) -> None:
        self._kept: dict[str, tuple[str, str, dict[str, str], str, Document]] = {}
        self._lock = threading.Lock()
        self._ended = threading.Event()

    def prepare(self, store: Any) -> None:
        """Mask all documents now, so that nobody waits for it."""
        for document in store.list():
            if self._ended.is_set():
                return
            self.masked(document)

    def close(self) -> None:
        self._ended.set()

    def masked(self, document: Document) -> Document:
        with self._lock:
            rules, seen = masking_rules(), self._kept.get(document.id)
            if seen is None or seen[:4] != (document.title, document.text, document.metadata, rules):
                shown = _masked(document)
                if shown.text == document.text:
                    shown.text = document.text  # One copy of it is enough.
                seen = self._kept[document.id] = (document.title, document.text, dict(document.metadata), rules, shown)
            return seen[4]

    def forget_others(self, ids: Iterable[str]) -> None:
        """Keep only these documents."""
        with self._lock:
            for gone in self._kept.keys() - set(ids):
                del self._kept[gone]


def shown(container: Any, document: Document, masked: bool) -> Document:
    """The document as the document view gives it out, with ``masked`` from ``is_masked``. The stored one doesn't change."""
    if masked:
        view = getattr(container, "document_view", None)
        return view.masked(document) if view is not None else _masked(document)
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
