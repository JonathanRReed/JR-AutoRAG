"""Bounded, collection-local follow-up and cross-reference retrieval."""

from __future__ import annotations

import asyncio
import re

from .gatherer import EvidenceChunk
from .span_bridge import open_span

_FOLLOW_UP = re.compile(
    r"^(?:and |what about |how about |does that |did that |what changed |when did it |is that )"
    r"|\b(?:it|its|they|their|those|that policy|the latter|the former)\b", re.I
)
_REFERENCE = re.compile(
    r"\b(?:see|under|per|pursuant to|governed by|refer to|subject to|defined in)\s+"
    r"((?:policy|section|clause|article|schedule|appendix|annex|addendum|agreement)\s+"
    r"(?:[a-z]{1,8}[-.]?)?\d[\w.-]{0,25}|(?:schedule|appendix|annex)\s+[a-z]\b|"
    r"[a-z]{2,8}-\d[\w.-]{0,20})", re.I
)
_RESEARCH = re.compile(r"\b(?:research|compare|investigate|trace|governs?|governed|exceptions?|amendments?|cross-reference|under which|according to)\b", re.I)


def follow_up_query(query: str, history: list[dict] | None) -> str:
    """Only use user questions retained by the existing history proof checks."""
    if not history or not _FOLLOW_UP.search(query.strip()) or len(query.split()) > 32:
        return query
    for turn in reversed(history[-8:]):
        if turn.get("role") != "user":
            continue
        prior = " ".join(str(turn.get("content", "")).split())
        if prior and prior.casefold() != query.strip().casefold() and not _FOLLOW_UP.match(prior):
            return f"{prior[:320]} {query}"
    return query


def follow_references(query, chunks, store, scope, screener, cancelled, *, limit=2):
    """Read at most two unique, explicitly named references. No network or tools."""
    if store is None or not chunks or not _RESEARCH.search(query):
        return []
    allowed = set(scope) if scope else None
    frontier = list(chunks[:8])
    seen = set()
    result = []
    docs = []
    scanned = 0
    ranks = {doc_id: i for i, doc_id in enumerate(dict.fromkeys(c.doc_id for c in chunks))}
    for doc in sorted(store.list(), key=lambda d: (ranks.get(d.id, len(ranks)), d.title)):
        if cancelled():
            raise asyncio.CancelledError
        if allowed is not None and doc.id not in allowed:
            continue
        if len(docs) >= 64 or scanned >= 1_000_000:
            break
        if doc.metadata.get("processing_status", "ready") != "ready":
            continue
        text = doc.text[:min(100_000, 1_000_000 - scanned)]
        docs.append((doc.id, doc.title, text))
        scanned += len(text)
    while frontier and len(result) < limit and len(seen) < 12:
        source = frontier.pop(0)
        if not source.doc_id or (allowed is not None and source.doc_id not in allowed):
            continue
        if screener.is_withheld(source.doc_id):
            continue
        for match in _REFERENCE.finditer(source.snippet[:4000]):
            if cancelled():
                raise asyncio.CancelledError
            reference = match.group(1).rstrip(".").casefold()
            if reference in seen:
                continue
            if len(seen) >= 12 or len(result) >= limit:
                break
            seen.add(reference)
            heading = re.compile(r"(?im)^[ \t#*]*" + re.escape(reference) + r"(?=\s|:|$|[.)](?:\s|$))")
            hits = []
            for doc_id, title, text in docs:
                for hit in heading.finditer(text):
                    if screener.is_withheld(doc_id):
                        break
                    hits.append((doc_id, title, text, hit.start(), hit.end()))
                    if len(hits) > 1:
                        break
                if len(hits) > 1:
                    break
            if len(hits) != 1:
                continue
            doc_id, title, text, begin, end = hits[0]
            if any(c.doc_id == doc_id and c.start_char is not None and c.end_char is not None
                   and c.start_char <= begin and end <= c.end_char for c in [*chunks, *result]):
                continue
            start, stop = open_span(text, begin, end, window_chars=400, max_span_chars=1000)
            span = EvidenceChunk(id=f"{doc_id}-reference-{start}-{stop}", doc_id=doc_id,
                                 snippet=text[start:stop], start_char=start, end_char=stop, title=title, score=0.0)
            if screener.screen_chunks([span]):
                result.append(span)
                frontier.append(span)
    return result
