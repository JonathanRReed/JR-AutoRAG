"""Check that citations point at passages the model was shown.

Reads [Source: N], [N], (Doc: X) and ChunkID: X. A citation of anything else is
reported; the answer is not changed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk


@dataclass
class CitationCheck:
    """Result of checking a single citation."""
    citation_id: str
    original_text: str
    valid: bool
    matched_chunk_id: str | None = None
    reason: str = ""


@dataclass
class VerificationResult:
    """Complete verification result for an answer."""
    original_answer: str
    verified_answer: str
    all_valid: bool
    citation_checks: list[CitationCheck] = field(default_factory=list)
    pass_rate: float = 0.0
    final_pass: bool = False

    def to_trace_dict(self) -> dict[str, Any]:
        """Export for trace bundle (E1 requirement)."""
        return {
            "citation_check_pass_rate": round(self.pass_rate, 3),
            "final_pass": self.final_pass,
            "total_citations": len(self.citation_checks),
            "valid_citations": sum(1 for c in self.citation_checks if c.valid),
            # "citation", not "id": this is the text the model wrote inside
            # the citation, which can be anything, and "id" is exempt from
            # PII redaction as a server-generated identifier.
            "invalid_citations": [
                {"citation": c.citation_id, "reason": c.reason}
                for c in self.citation_checks if not c.valid
            ],
        }


class CitationVerifier:
    """Verify citations against retrieved chunk IDs.

    Implements G1: Deterministic citation validity guarantee.

    Key features:
    - Parse multiple citation formats: [Source: N], [N], (Doc: X), ChunkID: X
    - Verify citations map to actually-retrieved chunk IDs
    - Unit-testable: fake citations are always rejected
    """

    CITATION_PATTERNS = [
        r'\[Source:\s*(\d+)\]',
        r'\[(\d{1,3})\]',  # [2024] is a year, not a source
        r'\(Doc:\s*([^\)]+)\)',
        r'\(Source:\s*([^\)]+)\)',
        r'ChunkID:\s*([^\s\]\)]+)',
    ]

    def __init__(self) -> None:
        self._patterns = [re.compile(p) for p in self.CITATION_PATTERNS]

    def extract_citations(self, text: str) -> list[tuple[str, str]]:
        """Extract all citation IDs and their full match text from answer.

        Returns:
            List of (citation_id, matched_text) tuples
        """
        citations: list[tuple[str, str]] = []
        for pattern in self._patterns:
            for match in pattern.finditer(text):
                citations.append((match.group(1), match.group(0)))
        return citations

    def get_valid_chunk_ids(self, chunks: list[EvidenceChunk]) -> dict[str, str]:
        """Build mapping of valid citation IDs to chunk IDs.

        Returns dict mapping valid citation forms (e.g., "1", "doc-chunk0")
        to actual chunk IDs.
        """
        valid: dict[str, str] = {}
        for i, chunk in enumerate(chunks):
            chunk_id = getattr(chunk, 'id', None) or getattr(chunk, 'chunk_id', None)
            if chunk_id:
                valid[str(chunk_id)] = str(chunk_id)
                # Also map 1-based numeric index
                valid[str(i + 1)] = str(chunk_id)
        return valid

    def verify(
        self,
        answer: str,
        chunks: list[EvidenceChunk],
    ) -> VerificationResult:
        """Verify all citations in answer against retrieved chunks.

        Args:
            answer: Generated answer to verify
            chunks: Source evidence chunks that were in model context

        Returns:
            VerificationResult with pass/fail for each citation
        """
        valid_ids = self.get_valid_chunk_ids(chunks)
        citations = self.extract_citations(answer)

        checks: list[CitationCheck] = []
        for cid, match_text in citations:
            matched_chunk_id = valid_ids.get(cid)
            is_valid = matched_chunk_id is not None
            checks.append(CitationCheck(
                citation_id=cid,
                original_text=match_text,
                valid=is_valid,
                matched_chunk_id=matched_chunk_id,
                reason="" if is_valid else f"Citation '{cid}' not found in retrieved chunks",
            ))

        valid_count = sum(1 for c in checks if c.valid)
        total = len(checks) if checks else 1  # Avoid div by zero
        pass_rate = valid_count / total if checks else 1.0  # No citations = pass

        return VerificationResult(
            original_answer=answer,
            verified_answer=answer,
            all_valid=all(c.valid for c in checks) if checks else True,
            citation_checks=checks,
            pass_rate=pass_rate,
            final_pass=pass_rate >= 1.0,
        )


__all__ = [
    "CitationCheck",
    "VerificationResult",
    "CitationVerifier",
]
