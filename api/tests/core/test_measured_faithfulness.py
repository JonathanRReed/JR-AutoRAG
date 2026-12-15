import pytest

from app.core.gatherer import EvidenceChunk
from app.core.ragas_eval import RAGASEvaluator


@pytest.mark.parametrize(("answer", "score"), [
    ("The retention period is 30 days [1].", 1),
    ("The retention period is 90 days [1].", 0),
    ("The retention period is not 30 days [1].", 0),
    ("The capital of France is Berlin [1].", 0),
    ("The retention period is 30 days [2].", 0),
    ("The retention period is 30 days [99].", 0),
    ("The retention period is 30 days [1]. The moon is blue [1].", 0.5),
    ("No evidence.", 0),
])
def test_claim_support(answer, score):
    chunks = [
        EvidenceChunk("old", "Old", "The retention period is 30 days.", 1),
        EvidenceChunk("new", "New", "The retention period is 90 days.", 1),
    ]
    assert RAGASEvaluator().evaluate_faithfulness(answer, chunks)[0] == score
