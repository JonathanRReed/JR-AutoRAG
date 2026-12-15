from app.core.gatherer import EvidenceChunk
from app.core.semantic_evidence import verify_claims


def test_semantic_review_checks_only_cited_sources_and_vetoes_contradictions():
    rows = [
        {"claim": "A [1].", "status": "supported", "cited_source_ids": ["one"], "term_overlap": 0.8},
        {"claim": "B [2].", "status": "unsupported", "cited_source_ids": ["two"]},
        {"claim": "C [1][2].", "status": "supported", "cited_source_ids": ["one", "two"], "term_overlap": 1},
        {"claim": "D [3].", "status": "invalid_citation", "cited_source_ids": []},
    ]
    def predict(pairs):
        assert [p[0] for p in pairs] == ["First", "Second", "First", "Second"]
        return ["contradiction", "entailment", "entailment", "contradiction"]

    result = verify_claims(rows, [
        EvidenceChunk("one", "A", "First", 1), EvidenceChunk("two", "B", "Second", 1),
    ], predict)
    assert not result["passed"]
    assert [row["semantic_verdict"] for row in rows] == [
        "contradicted", "insufficient", "conflicting", "insufficient",
    ]
    assert not verify_claims([], [], predict)["passed"]
