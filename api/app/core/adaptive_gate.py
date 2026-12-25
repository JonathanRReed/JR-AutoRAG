"""Decide whether a question needs the documents at all.

Only small talk and plain arithmetic do without a search. Everything else is a
question about the documents, so there is nothing here to ask a model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class GateDecision(str, Enum):
    NO_RETRIEVAL = "no_retrieval"
    SINGLE_RETRIEVAL = "single"


@dataclass
class GateResult:
    decision: GateDecision
    confidence: float  # 0-1, kept for the training logs
    reasoning: str


_NO_SEARCH = [
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"(?:hi|hello|hey|thanks|thank you|bye|goodbye)[!.?]*",
        r"(?:what can you do|who are you)[!.?]*",
        r"(?:(?:what is|what's|calculate|compute)\s+)?[+-]?\d+(?:\.\d+)?\s*[+*/-]\s*[+-]?\d+(?:\.\d+)?[?.!]*",
    )
]


class AdaptiveGate:
    def gate_heuristic(self, query: str) -> GateResult:
        if any(pattern.fullmatch(query.strip()) for pattern in _NO_SEARCH):
            return GateResult(GateDecision.NO_RETRIEVAL, 0.9, "Small talk or arithmetic")
        return GateResult(GateDecision.SINGLE_RETRIEVAL, 0.9, "A question about the documents")

    async def should_retrieve(self, query: str) -> GateResult:
        return self.gate_heuristic(query)


__all__ = ["AdaptiveGate", "GateDecision", "GateResult"]
