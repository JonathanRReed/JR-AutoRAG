"""Bounded local find-in-doc / open-span bridge pass (zero LLM calls).

When primary dense/sparse retrieval returns relevant documents but misses an exact
phrase, identifier, version, number, proper entity, or missing query aspect located
elsewhere in an allowed document, this module performs a fast (<5ms), strictly
bounded local scan and opens clean sentence/paragraph spans around the hit.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from .documents import content_sha256
from .gatherer import EvidenceChunk

_MAX_DOC_SCAN_CHARS = 200_000
_MAX_PROBES = 16
_MAX_MATCHES_PER_PROBE_PER_DOC = 4

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "compare",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "doing",
        "during",
        "each",
        "explain",
        "find",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "list",
        "me",
        "more",
        "most",
        "my",
        "no",
        "not",
        "of",
        "off",
        "on",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "please",
        "same",
        "she",
        "should",
        "show",
        "so",
        "some",
        "such",
        "summarize",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "up",
        "us",
        "use",
        "using",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_QUOTED_RE = re.compile(r'"([^"]{2,120})"|\'([^\']{2,120})\'')
_COMPOUND_ID_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9]*(?:[-_./:][A-Za-z0-9]+)+\b"
)
_ALNUM_DIGIT_RE = re.compile(
    r"\b(?:[A-Za-z]+\d+[A-Za-z0-9._-]*|\d+[A-Za-z][A-Za-z0-9._-]*)\b"
)
_NUMERIC_CODE_RE = re.compile(
    r"(?<!\w)(?:\$?\d+(?:[.,:/-]\d+)+%?|\$\d+(?:\.\d+)?|\d+(?:\.\d+)?%|\b\d{3,}\b)(?!\w)"
)
_CAMEL_OR_ACRONYM_RE = re.compile(
    r"\b(?:[A-Z]{2,}[A-Z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*)\b"
)
_PROPER_PHRASE_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9']*(?:\s+[A-Z][a-zA-Z0-9']*)*\b"
)
_CONTENT_WORD_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]{3,}\b")


def _compile_probe_pattern(probe: str) -> re.Pattern[str]:
    prefix = r"\b" if probe[0].isalnum() else r"(?<!\w)"
    suffix = r"\b" if probe[-1].isalnum() else r"(?!\w)"
    return re.compile(prefix + re.escape(probe) + suffix, re.IGNORECASE)


def _probe_present(probe: str, text_lower: str) -> bool:
    needle = probe.lower()
    if needle not in text_lower:
        return False
    return _compile_probe_pattern(probe).search(text_lower) is not None


def _clean_probe(raw: str) -> str:
    return " ".join(raw.strip().strip(".,;:!?()[]{}").split())


def extract_missing_probes(
    query: str,
    chunks: list[EvidenceChunk],
    missing_aspects: list[str] | None = None,
) -> list[str]:
    """Extract high-signal lexical probes from query/missing_aspects absent from chunks."""
    existing_text = "\n".join(
        (chunk.novelty_text or chunk.snippet or "") for chunk in chunks
    ).lower()

    probes: list[str] = []
    seen_lower: set[str] = set()

    def _add(raw: str) -> None:
        if len(probes) >= _MAX_PROBES:
            return
        cleaned = _clean_probe(raw)
        if len(cleaned) < 2:
            return
        lower = cleaned.lower()
        if lower in seen_lower or lower in _STOPWORDS:
            return
        if _probe_present(cleaned, existing_text):
            return
        seen_lower.add(lower)
        probes.append(cleaned)

    q = (query or "").strip()

    # 1. Quoted phrases (highest precision)
    for match in _QUOTED_RE.finditer(q):
        phrase = match.group(1) or match.group(2) or ""
        _add(phrase)

    # 2. Explicit missing_aspects
    if missing_aspects:
        for aspect in missing_aspects:
            cleaned = _clean_probe(str(aspect))
            if not cleaned:
                continue
            if len(cleaned) <= 80:
                _add(cleaned)
            for pattern in (_COMPOUND_ID_RE, _ALNUM_DIGIT_RE, _NUMERIC_CODE_RE):
                for m in pattern.finditer(cleaned):
                    _add(m.group(0))
            for m in _CONTENT_WORD_RE.finditer(cleaned):
                _add(m.group(0))

    # 3. Exact identifiers, codes, versions, numbers, acronyms, camelCase
    for pattern in (
        _COMPOUND_ID_RE,
        _ALNUM_DIGIT_RE,
        _NUMERIC_CODE_RE,
        _CAMEL_OR_ACRONYM_RE,
    ):
        for match in pattern.finditer(q):
            _add(match.group(0))

    # 4. Proper entities (strip leading question/stop words)
    for match in _PROPER_PHRASE_RE.finditer(q):
        words = match.group(0).split()
        while words and words[0].lower() in _STOPWORDS:
            words.pop(0)
        if not words:
            continue
        candidate = " ".join(words)
        if len(words) >= 2 or len(candidate) >= 3:
            _add(candidate)

    # 5. Distinctive content words (lower priority fallback)
    for match in _CONTENT_WORD_RE.finditer(q):
        _add(match.group(0))

    return probes


def open_span(
    text: str,
    match_start: int,
    match_end: int,
    *,
    window_chars: int = 350,
    max_span_chars: int = 900,
) -> tuple[int, int]:
    """Expand a match offset to clean sentence/paragraph boundaries within max_span_chars."""
    text_len = len(text)
    if text_len == 0 or max_span_chars <= 0:
        return 0, 0

    m_start = max(0, min(int(match_start), text_len))
    m_end = max(m_start, min(int(match_end), text_len))
    limit = max(1, int(max_span_chars))
    window = max(0, int(window_chars))

    # If the match itself exceeds limit, clamp to limit starting at match_start.
    if m_end - m_start >= limit:
        span_start = m_start
        span_end = min(text_len, m_start + limit)
        while span_start < span_end and text[span_start].isspace():
            span_start += 1
        while span_end > span_start and text[span_end - 1].isspace():
            span_end -= 1
        return span_start, span_end

    # Initial symmetric window bounded by max_span_chars
    half_budget = max(0, (limit - (m_end - m_start)) // 2)
    eff_window = min(window, half_budget)
    raw_start = max(0, m_start - eff_window)
    raw_end = min(text_len, m_end + eff_window)

    # Expand left to a clean paragraph/sentence boundary when within remaining budget
    start = raw_start
    if start > 0:
        # First check for a clean break inside [raw_start, m_start]
        left_slice = text[raw_start:m_start]
        para_idx = left_slice.find("\n\n")
        if para_idx != -1:
            start = raw_start + para_idx + 2
        else:
            sent_match = re.search(r"(?:[.!?]\s+|\n)", left_slice)
            if sent_match is not None:
                start = raw_start + sent_match.end()
            else:
                # Look slightly further left if budget permits
                slack = limit - (raw_end - raw_start)
                if slack > 0:
                    probe_left = max(0, raw_start - min(slack, 120))
                    extra_left = text[probe_left:raw_start]
                    extra_breaks = list(
                        re.finditer(r"(?:\n\n|[.!?]\s+|\n)", extra_left)
                    )
                    if extra_breaks:
                        start = probe_left + extra_breaks[-1].end()
                    elif probe_left == 0:
                        start = 0
                if start == raw_start and start > 0 and not text[start - 1].isspace():
                    # Avoid starting mid-word
                    ws_idx = text.find(" ", start, m_start)
                    if ws_idx != -1:
                        start = ws_idx + 1

    # Expand right to a clean paragraph/sentence boundary within max_span_chars
    max_end = min(text_len, start + limit)
    end = min(raw_end, max_end)
    if end < text_len:
        right_slice = text[m_end:max_end]
        # Prefer paragraph break or sentence end nearest raw_end (or slightly past it within max_end)
        preferred_offset = max(0, end - m_end)
        para_idx = right_slice.find("\n\n")
        if para_idx != -1 and para_idx >= preferred_offset // 2:
            end = m_end + para_idx
        else:
            # Find sentence endings in right_slice
            sent_ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", right_slice)]
            nl_ends = [m.start() for m in re.finditer(r"\n", right_slice)]
            candidates = [pos for pos in sent_ends + nl_ends if pos > 0]
            if candidates:
                # Pick closest boundary to preferred_offset (preferring >= preferred_offset if close)
                after = [pos for pos in candidates if pos >= preferred_offset]
                before = [pos for pos in candidates if pos < preferred_offset]
                if after and after[0] - preferred_offset <= 120:
                    end = m_end + after[0]
                elif before:
                    end = m_end + before[-1]
                else:
                    end = m_end + after[0]
            elif end < text_len and not text[end].isspace():
                # Avoid cutting mid-word
                ws_idx = text.rfind(" ", m_end, end)
                if ws_idx != -1 and ws_idx >= m_end:
                    end = ws_idx

    # Guarantee match containment and budget
    if start > m_start:
        start = m_start
    if end < m_end:
        end = min(text_len, max(m_end, start + limit))
    if end - start > limit:
        end = start + limit
        if end < m_end:
            end = m_end
            start = max(0, end - limit)

    # Trim leading/trailing whitespace while keeping exact offsets
    while start < m_start and text[start].isspace():
        start += 1
    while end > m_end and text[end - 1].isspace():
        end -= 1

    return start, end


def _fetch_store_doc(
    document_store: Any,
    doc_id: str,
    fallback_map: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any] | None]:
    get_fn = getattr(document_store, "get", None)
    if callable(get_fn):
        try:
            return get_fn(doc_id), fallback_map
        except Exception:
            return None, fallback_map
    if fallback_map is None:
        list_fn = getattr(document_store, "list", None)
        if callable(list_fn):
            try:
                fallback_map = {
                    d.id: d for d in list_fn() if getattr(d, "id", None)
                }
            except Exception:
                fallback_map = {}
        else:
            fallback_map = {}
    return fallback_map.get(doc_id), fallback_map


def find_bridge_spans(
    query: str,
    chunks: list[EvidenceChunk],
    document_store: Any,
    *,
    allowed_doc_ids: set[str] | None = None,
    candidate_ranks: dict[str, int] | None = None,
    is_withheld: Callable[[str], bool] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    missing_aspects: list[str] | None = None,
    max_candidate_docs: int = 6,
    max_bridge_chunks: int = 3,
    window_chars: int = 350,
    max_span_chars: int = 900,
) -> list[EvidenceChunk]:
    """Scan up to max_candidate_docs allowed documents for missing probes and emit bridge spans."""
    if (
        document_store is None
        or max_candidate_docs <= 0
        or max_bridge_chunks <= 0
        or max_span_chars <= 0
    ):
        return []
    if is_cancelled is not None and is_cancelled():
        return []

    probes = extract_missing_probes(query, chunks, missing_aspects=missing_aspects)
    if not probes:
        return []

    compiled_probes = [
        (probe, probe.lower(), _compile_probe_pattern(probe), idx)
        for idx, probe in enumerate(probes)
    ]

    # Track existing spans, snippets, trust levels, and chunk-referenced docs.
    existing_intervals: dict[str, list[tuple[int, int]]] = {}
    existing_snippets: dict[str, list[str]] = {}
    doc_trust: dict[str, str] = {}
    ranks = dict(candidate_ranks or {})
    chunk_doc_order: list[str] = []
    chunk_doc_set: set[str] = set()

    for chunk in chunks:
        doc_id = chunk.doc_id
        if not doc_id:
            continue
        if doc_id not in chunk_doc_set:
            chunk_doc_set.add(doc_id)
            chunk_doc_order.append(doc_id)
            ranks[doc_id] = chunk.retrieval_rank or len(chunk_doc_order)
        if doc_id not in doc_trust and chunk.trust_level:
            doc_trust[doc_id] = chunk.trust_level
        if (
            chunk.start_char is not None
            and chunk.end_char is not None
            and not isinstance(chunk.start_char, bool)
            and not isinstance(chunk.end_char, bool)
            and 0 <= chunk.start_char < chunk.end_char
        ):
            existing_intervals.setdefault(doc_id, []).append(
                (chunk.start_char, chunk.end_char)
            )
        body = chunk.novelty_text or chunk.snippet
        if body:
            existing_snippets.setdefault(doc_id, []).append(body)

    def _doc_permitted(doc_id: str) -> bool:
        if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
            return False
        if is_withheld is not None:
            try:
                if is_withheld(doc_id):
                    return False
            except Exception:
                return False
        return True

    # Build bounded candidate doc list: prioritize docs already in chunks, then allowed store docs.
    candidate_docs: list[Any] = []
    seen_doc_ids: set[str] = set()
    fallback_map: dict[str, Any] | None = None

    for doc_id in chunk_doc_order:
        if len(candidate_docs) >= max_candidate_docs:
            break
        if doc_id in seen_doc_ids or not _doc_permitted(doc_id):
            continue
        doc, fallback_map = _fetch_store_doc(document_store, doc_id, fallback_map)
        if doc is not None and isinstance(getattr(doc, "text", None), str) and doc.text:
            seen_doc_ids.add(doc_id)
            candidate_docs.append(doc)

    if len(candidate_docs) < max_candidate_docs:
        remaining_slots = max_candidate_docs - len(candidate_docs)
        extra_docs: list[Any] = []
        if allowed_doc_ids is not None:
            for doc_id in allowed_doc_ids:
                if doc_id in seen_doc_ids or not _doc_permitted(doc_id):
                    continue
                doc, fallback_map = _fetch_store_doc(document_store, doc_id, fallback_map)
                if doc is not None and isinstance(getattr(doc, "text", None), str) and doc.text:
                    extra_docs.append(doc)
        else:
            list_fn = getattr(document_store, "list", None)
            if callable(list_fn):
                try:
                    all_docs = list_fn()
                except Exception:
                    all_docs = []
                for doc in all_docs:
                    doc_id = getattr(doc, "id", None)
                    if (
                        not doc_id
                        or doc_id in seen_doc_ids
                        or not _doc_permitted(doc_id)
                    ):
                        continue
                    if isinstance(getattr(doc, "text", None), str) and doc.text:
                        extra_docs.append(doc)

        # Prefer extra docs whose title matches a probe or query token
        probe_lowers = [p_low for _, p_low, _, _ in compiled_probes]
        # Stored titles are unique. Only hash whole files for stores that allow duplicates.
        titles = Counter(d.title for d in extra_docs)
        extra_docs.sort(
            key=lambda d: (
                -sum(1 for p_low in probe_lowers if p_low in (getattr(d, "title", "") or "").lower()),
                ranks.get(d.id, float("inf")), d.title,
                content_sha256(d.text) if titles[d.title] > 1 else "",
            )
        )
        for doc in extra_docs[:remaining_slots]:
            seen_doc_ids.add(doc.id)
            candidate_docs.append(doc)

    if not candidate_docs:
        return []

    def _is_already_covered(doc_id: str, start: int, end: int, span_text: str) -> bool:
        for es, ee in existing_intervals.get(doc_id, ()):
            if es <= start and end <= ee:
                return True
        for existing_body in existing_snippets.get(doc_id, ()):
            if span_text in existing_body:
                return True
        return False

    # Candidate tuple: (score, in_existing_doc, -probe_rank, doc, span_start, span_end, snippet)
    raw_candidates: list[tuple[float, int, int, Any, int, int, str]] = []

    for doc in candidate_docs:
        if is_cancelled is not None and is_cancelled():
            return []
        doc_id = doc.id
        scan_text = doc.text[:_MAX_DOC_SCAN_CHARS]
        scan_lower = scan_text.lower()
        seen_spans_in_doc: set[tuple[int, int]] = set()
        in_existing = 1 if doc_id in chunk_doc_set else 0

        for probe, probe_lower, pattern, probe_idx in compiled_probes:
            if probe_lower not in scan_lower:
                continue
            matches_for_probe = 0
            for match in pattern.finditer(scan_text):
                matches_for_probe += 1
                if matches_for_probe > _MAX_MATCHES_PER_PROBE_PER_DOC:
                    break
                span_start, span_end = open_span(
                    scan_text,
                    match.start(),
                    match.end(),
                    window_chars=window_chars,
                    max_span_chars=max_span_chars,
                )
                if span_end <= span_start:
                    continue
                span_key = (span_start, span_end)
                if span_key in seen_spans_in_doc:
                    continue
                snippet = doc.text[span_start:span_end]
                if not snippet.strip():
                    continue
                if _is_already_covered(doc_id, span_start, span_end, snippet):
                    continue
                seen_spans_in_doc.add(span_key)

                # Score by distinct missing probes covered inside this span + priority bonus
                snippet_lower = snippet.lower()
                covered_probes = 0
                priority_bonus = 0.0
                for _, p_low, p_pat, p_idx in compiled_probes:
                    if p_low in snippet_lower and p_pat.search(snippet_lower) is not None:
                        covered_probes += 1
                        priority_bonus += 1.0 / (1.0 + 0.25 * p_idx)
                score = float(covered_probes) + priority_bonus + (0.25 if in_existing else 0.0)
                raw_candidates.append(
                    (score, in_existing, -probe_idx, doc, span_start, span_end, snippet)
                )

    if not raw_candidates:
        return []

    raw_candidates.sort(
        key=lambda item: (
            -item[0], -item[1], -item[2], ranks.get(item[3].id, float("inf")),
            item[3].title, item[4], item[5], content_sha256(item[6]),
        )
    )

    selected: list[EvidenceChunk] = []
    emitted_by_doc: dict[str, list[tuple[int, int]]] = {}

    for score, _, _, doc, span_start, span_end, snippet in raw_candidates:
        if len(selected) >= max_bridge_chunks:
            break
        doc_id = doc.id
        # Skip spans overlapping an already-selected higher-scoring bridge span in the same doc
        if any(
            span_start < ee and es < span_end
            for es, ee in emitted_by_doc.get(doc_id, ())
        ):
            continue
        emitted_by_doc.setdefault(doc_id, []).append((span_start, span_end))
        chunk_id = f"{doc_id}-bridge-{span_start}-{span_end}"
        selected.append(
            EvidenceChunk(
                id=chunk_id,
                title=doc.title,
                snippet=snippet,
                score=round(float(score), 4),
                doc_id=doc_id,
                retrieval_rank=None,
                novelty_text=snippet,
                trust_level=doc_trust.get(doc_id, "unverified"),
                source_document_ids=(),
                start_char=span_start,
                end_char=span_end,
                chunk_id=chunk_id,
            )
        )

    return selected


__all__ = [
    "extract_missing_probes",
    "find_bridge_spans",
    "open_span",
]
