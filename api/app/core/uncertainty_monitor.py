"""Confidence/uncertainty monitoring during generation."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

UNCERTAINTY_PATTERNS: tuple[str, ...] = (
    r"\b(maybe|perhaps|possibly|might|could be|I think|I believe)\b",
    r"\b(not sure|uncertain|unclear|unknown)\b",
    r"\b(approximately|around|about|roughly)\b",
    r"\b(appears to|seems to|it seems)\b",
    r"\?+$",
)

# Assertive tone words ("definitely", "obviously", "clearly") are intentionally
# excluded: models often use confident phrasing when hallucinating, so rewarding
# assertive tone inverts calibration. Confidence must come from grounding/coverage
# and model logprob/entropy signals, while hedges remain penalized.
CONFIDENCE_PATTERNS: tuple[str, ...] = ()

_COVERAGE_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "and", "but", "or",
    "if", "then", "else", "when", "where", "why", "how", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such", "no",
    "not", "only", "same", "so", "than", "too", "very", "just", "also",
    "now", "here", "there", "this", "that", "these", "those", "for", "to",
    "of", "in", "on", "at", "by", "with", "from", "as", "into", "through",
    "it", "its", "they", "their", "them", "we", "our", "you", "your",
})
_COVERAGE_TOKEN_RE = re.compile(r"\b[a-z0-9]+(?:[./-][a-z0-9]+)*\b")
_CITATION_MARKER_RE = re.compile(
    r"\[\d+\]|\[Source:\s*\d+\]|\(Doc:\s*[^\)]+\)|\(Source:\s*[^\)]+\)"
)
_FRAMING_LINE_RE = re.compile(r"^<<<EVIDENCE-[^>]+>>>$", re.MULTILINE)


def tokenize_evidence_terms(text: str) -> set[str]:
    """Extract content words and numeric tokens for cheap lexical coverage."""
    if not text:
        return set()
    cleaned = _FRAMING_LINE_RE.sub(" ", text)
    cleaned = _CITATION_MARKER_RE.sub(" ", cleaned)
    tokens = _COVERAGE_TOKEN_RE.findall(cleaned.lower())
    return {
        tok
        for tok in tokens
        if any(ch.isdigit() for ch in tok) or (len(tok) > 2 and tok not in _COVERAGE_STOPWORDS)
    }


def compute_evidence_coverage(
    sentence: str,
    context_tokens: set[str] | frozenset[str] | str,
) -> float | None:
    """Return fraction of content tokens in ``sentence`` present in retrieved context.

    Returns ``None`` when either the sentence or the retrieved context has no
    extractable content terms so callers gracefully fall back to neutral heuristics.
    """
    sentence_terms = tokenize_evidence_terms(sentence)
    if not sentence_terms:
        return None
    ctx_terms = tokenize_evidence_terms(context_tokens) if isinstance(context_tokens, str) else context_tokens
    if not ctx_terms:
        return None
    return len(sentence_terms & ctx_terms) / len(sentence_terms)


@dataclass
class ConfidenceSignal:
    """Snapshot of generation confidence for a span of text."""

    text: str
    heuristic_score: float
    avg_logprob: float | None = None
    entropy: float | None = None
    logit_margin: float | None = None
    aggregate: float = 0.0
    evidence_coverage: float | None = None

    def should_trigger(self, threshold: float) -> bool:
        return self.aggregate < threshold


class UncertaintyMonitor:
    """Combines grounding/hedge heuristics and optional model signals to detect uncertainty."""

    def __init__(
        self,
        threshold: float = 0.35,
        heuristic_weight: float = 0.6,
        uncertainty_patterns: Iterable[str] | None = None,
        confidence_patterns: Iterable[str] | None = None,
    ) -> None:
        self.threshold = threshold
        self.heuristic_weight = heuristic_weight
        unc_patterns = uncertainty_patterns or UNCERTAINTY_PATTERNS
        # Keep parameter for backward compatibility; assertive tone is not rewarded.
        self._uncertainty_re = [re.compile(p, re.IGNORECASE) for p in unc_patterns]
        self._confidence_re = [re.compile(p, re.IGNORECASE) for p in (confidence_patterns or ())]

    def score_heuristics(
        self,
        text: str,
        *,
        evidence_coverage: float | None = None,
    ) -> float:
        """Return heuristic confidence score in [0, 1].

        Derives confidence from evidence coverage (when provided) and absence
        of hedging/uncertainty cues rather than assertive tone words.
        """
        clean = text.strip()
        if not clean:
            return 0.4 if evidence_coverage is None else max(0.0, min(1.0, float(evidence_coverage) * 0.4))
        uncertainty_hits = sum(1 for pattern in self._uncertainty_re if pattern.search(clean))
        if evidence_coverage is not None:
            clamped_coverage = max(0.0, min(1.0, float(evidence_coverage)))
            base = 0.20 + (0.75 * clamped_coverage)
        else:
            base = 0.55
        penalty = 0.12 * uncertainty_hits
        if len(clean) < 40:
            penalty += 0.08
        if len(clean) > 320:
            penalty += 0.05
        score = base - penalty
        return max(0.0, min(1.0, score))

    def _score_logprob(self, avg_logprob: float | None) -> float | None:
        if avg_logprob is None:
            return None
        try:
            return 1.0 / (1.0 + math.exp(-avg_logprob))
        except OverflowError:
            return 0.0 if avg_logprob < 0 else 1.0

    def _score_entropy(self, entropy: float | None) -> float | None:
        if entropy is None:
            return None
        # Assume entropy roughly in [0, 10]; convert to confidence
        entropy = max(0.0, min(10.0, entropy))
        return 1.0 - (entropy / 10.0)

    def _score_logit_margin(self, margin: float | None) -> float | None:
        if margin is None:
            return None
        # Margin already proportional to confidence; squash to [0,1]
        return max(0.0, min(1.0, 0.5 + (margin / 10.0)))

    def estimate(
        self,
        text: str,
        *,
        avg_logprob: float | None = None,
        entropy: float | None = None,
        logit_margin: float | None = None,
        evidence_coverage: float | None = None,
    ) -> ConfidenceSignal:
        """Combine available signals into a single confidence estimate."""
        heuristic_score = self.score_heuristics(text, evidence_coverage=evidence_coverage)
        extras: list[float] = []
        logprob_score = self._score_logprob(avg_logprob)
        if logprob_score is not None:
            extras.append(logprob_score)
        entropy_score = self._score_entropy(entropy)
        if entropy_score is not None:
            extras.append(entropy_score)
        margin_score = self._score_logit_margin(logit_margin)
        if margin_score is not None:
            extras.append(margin_score)

        if extras:
            stats_score = sum(extras) / len(extras)
            aggregate = (self.heuristic_weight * heuristic_score) + (
                (1 - self.heuristic_weight) * stats_score
            )
        else:
            aggregate = heuristic_score

        aggregate = max(0.0, min(1.0, aggregate))
        return ConfidenceSignal(
            text=text,
            heuristic_score=heuristic_score,
            avg_logprob=avg_logprob,
            entropy=entropy,
            logit_margin=logit_margin,
            aggregate=aggregate,
            evidence_coverage=evidence_coverage,
        )

    def should_trigger(self, signal: ConfidenceSignal) -> bool:
        return signal.aggregate < self.threshold


__all__ = [
    "CONFIDENCE_PATTERNS",
    "UNCERTAINTY_PATTERNS",
    "ConfidenceSignal",
    "UncertaintyMonitor",
    "compute_evidence_coverage",
    "tokenize_evidence_terms",
]
