"""The conflict detector."""

from app.core.conflict_detector import ConflictDetector
from app.core.gatherer import EvidenceChunk


class TestConflictDetector:
    def test_no_conflicts(self):
        detector = ConflictDetector()
        chunks = [
            EvidenceChunk(id="1", title="A", snippet="Python is popular.", score=0.9),
            EvidenceChunk(id="2", title="B", snippet="Python runs on many platforms.", score=0.8),
        ]
        result = detector.detect(chunks)
        assert not result.has_conflicts

    def test_detects_negation_conflict(self):
        detector = ConflictDetector()
        chunks = [
            EvidenceChunk(id="1", title="A", snippet="Python is easy to learn. It is beginner-friendly.", score=0.9),
            EvidenceChunk(id="2", title="B", snippet="Python is not easy to learn. It has complex syntax.", score=0.8),
        ]
        result = detector.detect(chunks)
        assert result.has_conflicts
        # Both sources are unverified: report the disagreement, no score-based winner.
        assert result.resolution_strategy == "state_disagreement"

    def test_verified_source_prevails_over_unverified(self):
        detector = ConflictDetector()
        chunks = [
            EvidenceChunk(id="1", title="A", snippet="Python is not easy to learn. It has complex syntax.", score=0.2),
            EvidenceChunk(id="2", title="B", snippet="Python is easy to learn. It is beginner-friendly.", score=0.9),
        ]
        chunks[0].trust_level = "verified"
        result = detector.detect(chunks)
        assert result.has_conflicts
        assert result.resolution_strategy == "prefer_verified"
