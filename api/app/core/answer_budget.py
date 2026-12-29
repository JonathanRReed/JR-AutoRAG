"""A question owns its deadline, including work in nested tasks and retry loops."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class AnswerBudget:
    deadline: float
    skipped: set[str] = field(default_factory=set)
    report: Callable[[str], None] | None = None


current: ContextVar[AnswerBudget | None] = ContextVar("answer_budget", default=None)


def optional(step: str, *, report: bool = True) -> bool:
    """Check before starting work. Never cancel a running call or skip verification."""
    budget = current.get()
    if budget is None or time.perf_counter() < budget.deadline:
        return True
    if step not in budget.skipped:
        budget.skipped.add(step)
        if report and budget.report:
            budget.report(step)
    return False
