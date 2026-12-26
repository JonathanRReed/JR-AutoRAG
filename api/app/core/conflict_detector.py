"""Conflict detection in retrieved evidence.

Identifies when retrieved chunks contain contradictory information
and provides resolution strategies.

This module implements conflict detection for SOTA RAG:
- Detects negation-based conflicts
- Detects numeric contradictions
- Provides resolution strategies for generation
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk


@dataclass
class StructuredConflict:
    """Structured contradiction between two retrieved claims with provenance."""

    claim_a: str
    claim_b: str
    chunk_id_a: str
    chunk_id_b: str
    doc_id_a: str = ""
    doc_id_b: str = ""
    title_a: str = ""
    title_b: str = ""
    trust_level_a: str = "unverified"
    trust_level_b: str = "unverified"
    conflict_type: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "claim_a": self.claim_a,
            "claim_b": self.claim_b,
            "chunk_id_a": self.chunk_id_a,
            "chunk_id_b": self.chunk_id_b,
            "doc_id_a": self.doc_id_a,
            "doc_id_b": self.doc_id_b,
            "title_a": self.title_a,
            "title_b": self.title_b,
            "trust_level_a": self.trust_level_a,
            "trust_level_b": self.trust_level_b,
            "conflict_type": self.conflict_type,
        }


@dataclass
class ConflictResult:
    """Result of conflict detection."""
    has_conflicts: bool
    conflicts: list[tuple[str, str, str]]  # (claim1, claim2, type)
    resolution_strategy: str
    consensus_claims: list[str]
    details: dict = field(default_factory=dict)
    structured_conflicts: list[StructuredConflict] = field(default_factory=list)


@dataclass(frozen=True)
class _ClaimFeatures:
    """Precomputed per-claim features for O(M) feature extraction."""
    text: str
    chunk_id: str
    doc_id: str
    title: str
    score: float
    trust_level: str
    terms: frozenset[str]
    pattern_flags: tuple[tuple[bool, bool], ...]
    numbers_by_unit: dict[str, tuple[float, ...]]
    dates: frozenset[str]


class ConflictDetector:
    """Detect and resolve conflicting evidence in retrieved chunks.

    Key features:
    - Detects negation conflicts (is vs is not) without false positives on identical negations
    - Extracts all (number, unit) pairs with scale normalization and year/ISO dates
    - Distinguishes temporal_supersession, factual_numeric, and factual_negation
    - Precomputes per-claim features in O(M) before pairwise comparison
    - Suggests resolution strategies based on trust levels
    - Extracts consensus claims for reliable generation
    """

    NEGATION_PATTERNS = [
        (r"\bis\b", r"\b(?:is\s+not|isn['’]t)\b"),
        (r"\bwas\b", r"\b(?:was\s+not|wasn['’]t)\b"),
        (r"\bare\b", r"\b(?:are\s+not|aren['’]t)\b"),
        (r"\bwere\b", r"\b(?:were\s+not|weren['’]t)\b"),
        (r"\bcan\b", r"\b(?:cannot|can\s+not|can['’]t)\b"),
        (r"\bwill\b", r"\b(?:will\s+not|won['’]t)\b"),
        (r"\bshould\b", r"\b(?:should\s+not|shouldn['’]t)\b"),
        (r"\bdoes\b", r"\b(?:does\s+not|doesn['’]t)\b"),
        (r"\bdo\b", r"\b(?:do\s+not|don['’]t)\b"),
        (r"\bdid\b", r"\b(?:did\s+not|didn['’]t)\b"),
        (r"\bhas\b", r"\b(?:has\s+not|hasn['’]t)\b"),
        (r"\bhave\b", r"\b(?:have\s+not|haven['’]t)\b"),
        (r"\balways\b", r"\bnever\b"),
        (r"\bincreased\b", r"\bdecreased\b"),
        (r"\bhigher\b", r"\blower\b"),
        (r"\bmore\b", r"\bless\b"),
        (r"\bbetter\b", r"\bworse\b"),
        (r"\bsupports\b", r"\bopposes\b"),
        (r"\bconfirms\b", r"\bdenies\b"),
        (r"\btrue\b", r"\bfalse\b"),
        (r"\bcorrect\b", r"\bincorrect\b"),
        (r"\bvalid\b", r"\binvalid\b"),
    ]

    STOPWORDS = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'shall', 'can', 'and', 'but', 'or',
        'if', 'then', 'else', 'when', 'where', 'why', 'how', 'all', 'each',
        'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
        'not', 'only', 'same', 'so', 'than', 'too', 'very', 'just', 'also',
    }

    _WORD_RE = re.compile(r'\b[a-z]{3,}\b')
    _SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')
    _ISO_DATE_RE = re.compile(r'\b((?:19|20)\d{2}-\d{2}-\d{2})\b')
    _CONTEXT_YEAR_RE = re.compile(
        r'(?:\b(?:in|since|by|from|until|before|after|during|as\s+of|for|of|the|fy|q[1-4])\s+((?:19|20)\d{2})\b'
        r'|\b((?:19|20)\d{2})\s+(?:report|policy|version|edition|budget|plan|forecast|release|update|guidance|'
        r'rules?|data|figures?|results?|revenue|sales|audit|filing|law|act|standard|survey|study)\b)',
        re.IGNORECASE,
    )
    _BOUNDARY_YEAR_RE = re.compile(
        r'(?:^|(?<=[\n;(\[,]))\s*((?:19|20)\d{2})(?=\s*(?:[:)\],;\u2013\u2014]|-(?!\d{2}\b)))'
    )
    _NUMBER_UNIT_RE = re.compile(
        r'(?:(?P<lead_sign>(?:(?<=^)|(?<=[\s(\[:,=]))[+-])\s*(?P<currency_after_sign>[$€£])?'
        r'|(?P<currency_before_sign>[$€£])\s*(?P<sign_after_currency>[+-])?)?'
        r'\s*(?<!\w)(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)'
        r'(?:(?:\s*(?P<scale>thousand|million|billion|percent|%))|(?P<short_scale>[kmb]\b))?'
        r'(?:\s*(?P<unit>dollars?|usd|euros?|eur|pounds?|gbp|meters?|metres?|days?|hours?|minutes?|seconds?|months?|weeks?|years?|gb|mb|tb|kb|ms|kg|lbs?|miles?|km)\b)?',
        re.IGNORECASE,
    )
    _FINANCIAL_CONTEXT_RE = re.compile(
        r'\b(?:revenue|budget|funding|valuation|profit|sales|cost|price|market\s+cap|'
        r'investment|earnings|income|loss|debt|assets|spend|spending|raised|worth|'
        r'arr|mrr|ebitda|capex|opex|dollars?|usd|euros?|eur|pounds?|gbp)\b',
        re.IGNORECASE,
    )

    _SCALE_MULTIPLIERS = {
        "thousand": 1e3,
        "k": 1e3,
        "million": 1e6,
        "m": 1e6,
        "billion": 1e9,
        "b": 1e9,
    }

    _CURRENCY_UNITS = frozenset({"$", "€", "£", "dollar", "dollars", "usd", "euro", "euros", "eur", "pound", "pounds", "gbp"})

    _UNIT_FAMILIES = {
        "$": "usd",
        "dollar": "usd",
        "dollars": "usd",
        "usd": "usd",
        "€": "eur",
        "euro": "eur",
        "euros": "eur",
        "eur": "eur",
        "£": "gbp",
        "pound": "gbp",
        "pounds": "gbp",
        "gbp": "gbp",
        "meter": "meter",
        "meters": "meter",
        "metre": "meter",
        "metres": "meter",
        "%": "percent",
        "percent": "percent",
        "day": "day",
        "days": "day",
        "hour": "hour",
        "hours": "hour",
        "minute": "minute",
        "minutes": "minute",
        "second": "second",
        "seconds": "second",
        "month": "month",
        "months": "month",
        "week": "week",
        "weeks": "week",
        "year": "year",
        "years": "year",
        "gb": "gb",
        "mb": "mb",
        "tb": "tb",
        "kb": "kb",
        "ms": "ms",
        "kg": "kg",
        "lb": "lb",
        "lbs": "lb",
        "mile": "mile",
        "miles": "mile",
        "km": "km",
    }

    def __init__(self, min_overlap: float = 0.4):
        """Initialize conflict detector.

        Args:
            min_overlap: Minimum term overlap to consider claims related
        """
        self.min_overlap = min_overlap
        self._compiled_patterns = [
            (re.compile(pos, re.IGNORECASE), re.compile(neg, re.IGNORECASE))
            for pos, neg in self.NEGATION_PATTERNS
        ]

    def _tokenize(self, text: str) -> set[str]:
        """Extract content words, filtering stopwords."""
        words = self._WORD_RE.findall(text.lower())
        return {w for w in words if w not in self.STOPWORDS}

    def _extract_dates_and_spans(self, text: str) -> tuple[frozenset[str], list[tuple[int, int]]]:
        dates: set[str] = set()
        spans: list[tuple[int, int]] = []
        for match in self._ISO_DATE_RE.finditer(text):
            dates.add(match.group(1))
            spans.append(match.span(1))
        for match in self._CONTEXT_YEAR_RE.finditer(text):
            year = match.group(1) or match.group(2)
            span = match.span(1) if match.group(1) else match.span(2)
            if year:
                # Don't double-count the year portion of an ISO date
                if not any(s <= span[0] and span[1] <= e for s, e in spans):
                    dates.add(year)
                    spans.append(span)
        for match in self._BOUNDARY_YEAR_RE.finditer(text):
            year = match.group(1)
            span = match.span(1)
            if year and not any(s <= span[0] and span[1] <= e for s, e in spans):
                dates.add(year)
                spans.append(span)
        return frozenset(dates), spans

    def _extract_numbers_by_unit(
        self,
        text: str,
        date_spans: list[tuple[int, int]],
    ) -> dict[str, tuple[float, ...]]:
        grouped: dict[str, list[float]] = {}
        has_financial_context = bool(self._FINANCIAL_CONTEXT_RE.search(text))
        for match in self._NUMBER_UNIT_RE.finditer(text):
            num_start, num_end = match.span("num")
            if any(ds <= num_start and num_end <= de for ds, de in date_spans):
                continue
            raw_num = match.group("num").replace(",", "")
            try:
                value = float(raw_num)
            except ValueError:
                continue

            sign = match.group("lead_sign") or match.group("sign_after_currency") or ""
            currency = match.group("currency_after_sign") or match.group("currency_before_sign") or ""
            long_scale = (match.group("scale") or "").lower()
            short_scale = (match.group("short_scale") or "").lower()
            unit = (match.group("unit") or "").lower()

            treat_short_m_as_meters = (
                short_scale == "m"
                and not long_scale
                and not currency
                and unit not in self._CURRENCY_UNITS
                and not has_financial_context
            )

            scale = long_scale or ("" if treat_short_m_as_meters else short_scale)
            if scale in self._SCALE_MULTIPLIERS:
                value *= self._SCALE_MULTIPLIERS[scale]
            if sign == "-":
                value = -value

            if currency:
                family = self._UNIT_FAMILIES.get(currency, "usd")
            elif scale in ("%", "percent"):
                family = "percent"
            elif treat_short_m_as_meters and not unit:
                family = "meter"
            elif unit:
                family = self._UNIT_FAMILIES.get(unit, unit)
            else:
                family = ""

            grouped.setdefault(family, []).append(value)
        return {unit: tuple(vals) for unit, vals in grouped.items()}

    def _extract_features(
        self,
        claim: str,
        *,
        chunk_id: str = "",
        doc_id: str = "",
        title: str = "",
        score: float = 0.0,
        trust_level: str = "unverified",
    ) -> _ClaimFeatures:
        terms = frozenset(self._tokenize(claim))
        pattern_flags = tuple(
            (bool(pos_pattern.search(claim)), bool(neg_pattern.search(claim)))
            for pos_pattern, neg_pattern in self._compiled_patterns
        )
        dates, date_spans = self._extract_dates_and_spans(claim)
        numbers_by_unit = self._extract_numbers_by_unit(claim, date_spans)
        return _ClaimFeatures(
            text=claim,
            chunk_id=chunk_id,
            doc_id=doc_id,
            title=title,
            score=score,
            trust_level=trust_level,
            terms=terms,
            pattern_flags=pattern_flags,
            numbers_by_unit=numbers_by_unit,
            dates=dates,
        )

    def _extract_claims(self, chunk: EvidenceChunk) -> list[str]:
        """Extract sentence-level claims from chunk."""
        sentences = self._SENTENCE_SPLIT_RE.split(chunk.snippet)
        claims = []
        for s in sentences:
            s = s.strip()
            if chunk.trimmed:
                # A sentence chosen for the question counts, also when it is short or stands in a list.
                s = s.removeprefix("… ")
                if len(s.split()) > 2:
                    claims.append(s)
            elif len(s.split()) > 3 and not s.startswith(('#', '**', '-', '*')):
                claims.append(s)
        return claims

    @staticmethod
    def _has_distinct_temporal_markers(dates1: frozenset[str], dates2: frozenset[str]) -> bool:
        return bool(dates1 and dates2 and dates1 != dates2 and dates1.isdisjoint(dates2))

    @staticmethod
    def _values_conflict(vals1: tuple[float, ...], vals2: tuple[float, ...]) -> bool:
        """True if any value in one tuple has no match within 20% (and same sign) in the other."""
        def has_close_match(val: float, others: tuple[float, ...]) -> bool:
            return any(
                (val == 0.0 and other == 0.0)
                or (
                    not ((val < 0 < other) or (other < 0 < val))
                    and abs(val - other) / max(abs(val), abs(other), 1.0) <= 0.2
                )
                for other in others
            )

        return any(not has_close_match(v, vals2) for v in vals1) or any(
            not has_close_match(v, vals1) for v in vals2
        )

    def _features_conflict(self, f1: _ClaimFeatures, f2: _ClaimFeatures) -> tuple[bool, str]:
        """Compare precomputed claim features for contradiction."""
        if not f1.terms or not f2.terms:
            return False, ""

        overlap = len(f1.terms & f2.terms) / min(len(f1.terms), len(f2.terms))
        if overlap < self.min_overlap:
            return False, ""

        distinct_dates = self._has_distinct_temporal_markers(f1.dates, f2.dates)

        # Check negation polarity (guarding against pos matching inside neg, e.g. "is" in "is not")
        for (pos1, neg1), (pos2, neg2) in zip(f1.pattern_flags, f2.pattern_flags, strict=True):
            pos_only_1 = pos1 and not neg1
            pos_only_2 = pos2 and not neg2
            if (pos_only_1 and neg2) or (neg1 and pos_only_2):
                return True, ("temporal_supersession" if distinct_dates else "factual_negation")

        # Check ALL (number, unit) pairs across shared unit families
        if overlap > 0.5 and f1.numbers_by_unit and f2.numbers_by_unit:
            shared_units = set(f1.numbers_by_unit) & set(f2.numbers_by_unit)
            for unit in shared_units:
                if self._values_conflict(f1.numbers_by_unit[unit], f2.numbers_by_unit[unit]):
                    return True, ("temporal_supersession" if distinct_dates else "factual_numeric")

        return False, ""

    def _claims_conflict(self, claim1: str, claim2: str) -> tuple[bool, str]:
        """Check if two claims conflict.

        Returns:
            Tuple of (is_conflict, conflict_type)
        """
        f1 = self._extract_features(claim1)
        f2 = self._extract_features(claim2)
        return self._features_conflict(f1, f2)

    def detect(
        self,
        chunks: list[EvidenceChunk],
    ) -> ConflictResult:
        """Detect conflicts in retrieved evidence.

        Args:
            chunks: List of evidence chunks to analyze

        Returns:
            ConflictResult with detected conflicts and resolution strategy
        """
        # O(M) feature extraction pass
        all_features: list[_ClaimFeatures] = []
        for chunk in chunks:
            raw_trust = getattr(chunk, "trust_level", "unverified")
            trust = "verified" if raw_trust == "verified" else "unverified"
            src_docs = getattr(chunk, "source_document_ids", ()) or ()
            doc_id = str(getattr(chunk, "doc_id", None) or (src_docs[0] if src_docs else "") or "")
            title = str(getattr(chunk, "title", "") or "")
            for claim in self._extract_claims(chunk):
                all_features.append(
                    self._extract_features(
                        claim,
                        chunk_id=chunk.id,
                        doc_id=doc_id,
                        title=title,
                        score=chunk.score,
                        trust_level=trust,
                    )
                )

        conflicts: list[tuple[str, str, str]] = []
        structured_conflicts: list[StructuredConflict] = []
        conflict_sources: dict[str, float] = {}  # chunk_id -> score, reported for diagnostics only
        mixed_trust_conflicts = 0

        for i, feat1 in enumerate(all_features):
            for feat2 in all_features[i + 1:]:
                if feat1.chunk_id == feat2.chunk_id:
                    continue

                is_conflict, conflict_type = self._features_conflict(feat1, feat2)
                if is_conflict:
                    conflicts.append((feat1.text, feat2.text, conflict_type))
                    structured_conflicts.append(
                        StructuredConflict(
                            claim_a=feat1.text,
                            claim_b=feat2.text,
                            chunk_id_a=feat1.chunk_id,
                            chunk_id_b=feat2.chunk_id,
                            doc_id_a=feat1.doc_id,
                            doc_id_b=feat2.doc_id,
                            title_a=feat1.title,
                            title_b=feat2.title,
                            trust_level_a=feat1.trust_level,
                            trust_level_b=feat2.trust_level,
                            conflict_type=conflict_type,
                        )
                    )
                    conflict_sources[feat1.chunk_id] = max(conflict_sources.get(feat1.chunk_id, 0), feat1.score)
                    conflict_sources[feat2.chunk_id] = max(conflict_sources.get(feat2.chunk_id, 0), feat2.score)
                    if feat1.trust_level != feat2.trust_level:
                        mixed_trust_conflicts += 1

        # Resolution depends on trust, never on retrieval score or recency.
        # A verified source prevails over an unverified one. Sources with the
        # same trust level are reported as disagreeing, without a winner.
        if not conflicts:
            strategy = "none_needed"
        elif mixed_trust_conflicts == len(conflicts):
            strategy = "prefer_verified"
        else:
            strategy = "state_disagreement"

        conflicting_claims = set()
        for c1, c2, _ in conflicts:
            conflicting_claims.add(c1)
            conflicting_claims.add(c2)
        consensus = [feat.text for feat in all_features if feat.text not in conflicting_claims]

        details = {
            "total_claims_analyzed": len(all_features),
            "conflict_types": list({c[2] for c in conflicts}),
            "conflicting_sources": list(conflict_sources.keys()),
            "mixed_trust_conflicts": mixed_trust_conflicts,
        }

        return ConflictResult(
            has_conflicts=len(conflicts) > 0,
            conflicts=conflicts[:5],  # Limit to top 5
            resolution_strategy=strategy,
            consensus_claims=consensus[:10],
            details=details,
            structured_conflicts=structured_conflicts[:5],
        )


__all__ = ["ConflictResult", "ConflictDetector", "StructuredConflict"]
