import pytest
from app.core.adaptive_gate import AdaptiveGate, GateDecision


@pytest.mark.parametrize("query", [
    "IT policy for travel?", "VAT rate", "退款期限", "What is 401-1?", "401-1", "9/11", "10-12", "24/7",
    "Hello, what does the contract say about termination?",
    "Help me understand the retention policy",
    "Calculate the total for 2026 from the uploaded invoices",
    "Today which policy is in effect?",
    "What is 2 + 2 according to the uploaded worksheet?",
])
def test_factual_requests_never_skip_retrieval(query):
    assert AdaptiveGate().gate_heuristic(query).decision in (
        GateDecision.SINGLE_RETRIEVAL, GateDecision.ITERATIVE_RETRIEVAL,
    )


@pytest.mark.parametrize("query", [
    "hello!", "Thanks.", "what can you do?", "who are you?", "what is 2 + 2?",
    "2+2", "3 × 4", "8 ÷ 2", "10 - 3", "12 / 4",
])
def test_pure_smalltalk_or_arithmetic_can_skip(query):
    assert AdaptiveGate().gate_heuristic(query).decision == GateDecision.NO_RETRIEVAL


@pytest.mark.asyncio
async def test_model_self_confidence_cannot_bypass_grounding():
    class Provider:
        async def chat(self, messages):
            return "DECISION: NO_RETRIEVAL\nCONFIDENCE: 1.0\nREASONING: I know it"
    result = await AdaptiveGate().gate_llm("What is the company retention policy?", Provider())
    assert result.decision == GateDecision.SINGLE_RETRIEVAL
