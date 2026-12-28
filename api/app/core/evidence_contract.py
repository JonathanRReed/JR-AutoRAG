"""Heuristic evidence screening for generation.

Requires model to extract/quote spans before composing answers.
Rejects claims without matching evidence; lexical screening is not semantic entailment.

This module implements the "evidence-first contract" from SOTA RAG research:
- Answers are constrained to claims supported by retrieved passages
- Unsupported claims trigger additional retrieval or clarification
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .citation_verifier import CitationVerifier
from .words import Nots, content_words, count_words, find_nots, is_other_alphabet, original_words, plain_numbers, split_sentences

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk


@dataclass
class ClaimVerification:
    """Result of verifying a single claim against evidence."""
    claim: str
    supported: bool
    supporting_span: str | None = None
    chunk_id: str | None = None
    confidence: float = 0.0


@dataclass
class EvidenceContractResult:
    """Result of evidence contract verification."""
    verified_claims: list[ClaimVerification]
    unsupported_claims: list[str]
    coverage_ratio: float
    pass_threshold: bool
    suggested_retrievals: list[str] = field(default_factory=list)


class EvidenceContract:
    """Enforce evidence-first generation contract.

    Verifies that generated claims have supporting evidence,
    and suggests additional retrieval for unsupported claims.

    Key features:
    - Extract factual claims from generated text
    - Find supporting spans in source chunks
    - Flag unsupported claims for verification
    - Generate targeted retrieval queries for gaps
    """

    CLAIM_PATTERNS = [
        r'([A-Z][^.!?]*(?:is|are|was|were|has|have|will|can|should)[^.!?]+[.!?])',
        r'([A-Z][^.!?]*\d+[^.!?]+[.!?])',
        r'([A-Z][^.!?]*(?:always|never|typically|often|usually)[^.!?]+[.!?])',
    ]

    STOPWORDS = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'must', 'shall', 'can', 'and', 'but', 'or',
        'if', 'then', 'else', 'when', 'where', 'why', 'how', 'all', 'each',
        'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
        'not', 'only', 'same', 'so', 'than', 'too', 'very', 'just', 'also',
        'now', 'here', 'there', 'this', 'that', 'these', 'those', 'for', 'to',
        'of', 'in', 'on', 'at', 'by', 'with', 'from', 'as', 'into', 'through',
    }

    _NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[,.]\d+)*(?:%)?")
    _QUANTITY_RE = re.compile(
        r"(?<!\w)(?P<currency>[$€£¥])?\s*(?P<number>[+-]?\d+(?:[,.]\d+)*)"
        r"\s*(?P<unit>%|(?:business\s+|calendar\s+)?(?:second|minute|hour|day|week|month|year)s?\b"
        r"|(?:percent|usd|eur|gbp|dollars?|euros?|kg|mg|km|cm|gb|mb|tb)\b)?",
        re.IGNORECASE,
    )
    _NEGATION_RE = re.compile(
        r"\b(?:not|no|never|without|cannot|can't|won't|isn't|aren't|doesn't|didn't)\b",
        re.IGNORECASE,
    )

    def __init__(self, min_coverage: float = 0.7, min_overlap: float = 0.3):
        """Initialize evidence contract.

        Args:
            min_coverage: Minimum ratio of supported claims to pass (0-1)
            min_overlap: Minimum term overlap to consider a match (0-1)
        """
        self.min_coverage = min_coverage
        self.min_overlap = min_overlap
        self._patterns = [re.compile(p, re.IGNORECASE) for p in self.CLAIM_PATTERNS]
        self._citation_verifier = CitationVerifier()

    def _tokenize(self, text: str) -> set[str]:
        """Tokenize and filter stopwords."""
        return set(content_words(text)) - self.STOPWORDS

    def _extract_numbers(self, text: str) -> set[str]:
        text = plain_numbers(text)
        numbers = set(self._NUMBER_RE.findall(text))
        # Keep the number on its own for claims that omit units, and require
        # explicit units and currencies to accompany the same value.
        for match in self._QUANTITY_RE.finditer(text):
            number = match["number"]
            if match["currency"]:
                numbers.add(match["currency"] + number)
            if match["unit"]:
                unit = " ".join(match["unit"].lower().split())
                numbers.add(number + ":" + unit)
        return numbers

    def _index_chunks(
        self,
        chunks: list[EvidenceChunk],
    ) -> dict[str, list[tuple[str, set[str], set[str], Nots]]]:
        """Pre-tokenize chunk sentences once per verify_answer call."""
        indexed: dict[str, list[tuple[str, set[str], set[str], Nots]]] = {}
        for chunk in chunks:
            entries: list[tuple[str, set[str], set[str], Nots]] = []
            for sentence in split_sentences(chunk.snippet):
                sent_terms = self._tokenize(sentence)
                if not sent_terms:
                    continue
                entries.append((
                    sentence.strip(),
                    sent_terms,
                    self._extract_numbers(sentence),
                    find_nots(sentence, self._NEGATION_RE),
                ))
            indexed[chunk.id] = entries
        return indexed

    def extract_claims(self, text: str) -> list[str]:
        """Extract factual claims from generated text.

        Args:
            text: Generated answer text

        Returns:
            List of extracted claim sentences
        """
        claims = []
        for sentence in split_sentences(text):
            sentence = sentence.strip()
            if count_words(sentence) < 3:
                continue
            if sentence.lower().startswith(('sources:', 'references:', '##')):
                continue
            if is_other_alphabet(sentence):  # The patterns are English. There every sentence is looked at.
                claims.append(sentence)
                continue
            for pattern in self._patterns:
                if pattern.search(sentence if sentence.endswith((".", "!", "?")) else sentence + "."):
                    claims.append(sentence)
                    break

        return list(dict.fromkeys(claims))

    def _find_supporting_span_indexed(
        self,
        claim: str,
        chunks: list[EvidenceChunk],
        chunk_index: dict[str, list[tuple[str, set[str], set[str], Nots]]],
        citations: list[tuple[str, str]] | None = None,
    ) -> tuple[str | None, str | None, float]:
        clean_claim = claim
        extracted = citations if citations is not None else self._citation_verifier.extract_citations(claim)
        for _, marker in extracted:
            clean_claim = clean_claim.replace(marker, "")
        claim_terms = self._tokenize(clean_claim)
        if not claim_terms:
            return (None, None, 0.0)

        claim_numbers = self._extract_numbers(clean_claim)
        claim_nots = find_nots(clean_claim, self._NEGATION_RE)
        best_match: tuple[str | None, str | None, float] = (None, None, 0.0)

        for chunk in chunks:
            for sentence_text, sent_terms, sent_numbers, sent_nots in chunk_index.get(chunk.id, ()):
                # Lexical overlap alone cannot establish entailment. Reject
                # obvious numerical and polarity mismatches conservatively.
                if not claim_numbers.issubset(sent_numbers):
                    continue
                if not claim_nots.agree(sent_nots):
                    continue
                # This score is a lexical heuristic, not a probability of truth.
                overlap = len(claim_terms & sent_terms) / len(claim_terms | sent_terms)

                if overlap > best_match[2] and overlap > self.min_overlap:
                    best_match = (sentence_text, chunk.id, overlap)

        return best_match

    def find_supporting_span(
        self,
        claim: str,
        chunks: list[EvidenceChunk],
    ) -> tuple[str | None, str | None, float]:
        """Find a supporting span for a claim in the evidence chunks.

        Args:
            claim: The claim to find support for
            chunks: List of evidence chunks to search

        Returns:
            Tuple of (supporting_span, chunk_id, confidence)
        """
        return self._find_supporting_span_indexed(claim, chunks, self._index_chunks(chunks))

    def verify_answer(
        self,
        answer: str,
        chunks: list[EvidenceChunk],
    ) -> EvidenceContractResult:
        """Verify that answer claims are supported by evidence.

        Args:
            answer: The generated answer to verify
            chunks: Source evidence chunks

        Returns:
            EvidenceContractResult with verification details
        """
        claims = self.extract_claims(answer)
        verified: list[ClaimVerification] = []
        unsupported: list[str] = []

        valid_ids = self._citation_verifier.get_valid_chunk_ids(chunks)
        chunk_index = self._index_chunks(chunks)

        for claim in claims:
            citations = self._citation_verifier.extract_citations(claim)
            valid_citations = all(value in valid_ids for value, _ in citations)
            cited_ids = {valid_ids[value] for value, _ in citations if value in valid_ids}
            candidate_chunks = ([chunk for chunk in chunks if chunk.id in cited_ids]
                                if citations else chunks)
            span, chunk_id, confidence = self._find_supporting_span_indexed(
                claim, candidate_chunks, chunk_index, citations=citations
            )
            is_supported = valid_citations and span is not None and confidence > 0.35

            verification = ClaimVerification(
                claim=claim,
                supported=is_supported,
                supporting_span=span,
                chunk_id=chunk_id,
                confidence=confidence if valid_citations else 0.0,
            )
            verified.append(verification)

            if not verification.supported:
                unsupported.append(claim)

        total_claims = len(claims)
        supported_claims = total_claims - len(unsupported)
        coverage = supported_claims / max(total_claims, 1)

        suggestions = self._generate_retrieval_suggestions(unsupported)

        return EvidenceContractResult(
            verified_claims=verified,
            unsupported_claims=unsupported,
            coverage_ratio=coverage,
            pass_threshold=coverage >= self.min_coverage,
            suggested_retrievals=suggestions,
        )

    def follow_up_query(self, question: str, answer: str, chunks: list[EvidenceChunk]) -> str:
        """The question with the names the draft took from the passages, or nothing without a new name.

        The first search can only know the words of the question. "Which county is the town where X died in?"
        needs the name of the town, and the draft has just found it.
        """
        for _, marker in self._citation_verifier.extract_citations(answer):
            answer = answer.replace(marker, " ")
        answer = re.sub(r"\[[A-Z_]+_REDACTED\]", " ", answer)
        known = {word.casefold() for word in original_words(question)} | self.STOPWORDS
        shown = {word for chunk in chunks for word in original_words(chunk.snippet)}
        names = [word for word in dict.fromkeys(original_words(answer))
                 if len(word) >= 2 and word in shown and word.casefold() not in known
                 and (word[0].isupper() or (word[0].isalpha() and word.lower() == word.upper()))]
        return f"{question} {' '.join(names[:8])}" if names else ""

    def _generate_retrieval_suggestions(
        self,
        unsupported_claims: list[str],
    ) -> list[str]:
        """Generate targeted retrieval queries for unsupported claims."""
        suggestions = []

        for claim in unsupported_claims[:3]:  # Limit to 3 suggestions
            key_terms = []

            proper_nouns = re.findall(r'\b[A-Z][a-z]+\b', claim)
            key_terms.extend(proper_nouns[:2])

            words = [w for w in claim.split() if len(w) > 5 and w.lower() not in self.STOPWORDS]
            key_terms.extend(words[:3])

            numbers = re.findall(r'\b\d+[\d,\.]*\b', claim)
            key_terms.extend(numbers[:1])

            if key_terms:
                suggestions.append(" ".join(key_terms))

        return suggestions


__all__ = [
    "ClaimVerification",
    "EvidenceContractResult",
    "EvidenceContract",
]
