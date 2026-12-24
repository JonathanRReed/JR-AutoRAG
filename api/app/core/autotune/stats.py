"""Decide whether one search setup is really better than another on the same questions.

Everything here compares two setups question by question. Questions written from
the same document tend to win or lose together, so documents, not questions, are
the units that get resampled or sign-flipped.

Two numbers come out of a comparison:

- an interval for the average gain, from a paired bootstrap, for people to read;
- a p-value from a sign-flip test, which is the gate. With a few dozen questions
  most of them tie, and the bootstrap alone would call four lucky wins proof.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from enum import Enum
from statistics import NormalDist

import numpy as np

ALPHA = 0.05
DRAWS = 10_000
# Up to this many documents, every sign pattern is tried instead of a sample.
_EXACT_UNITS = 13
# Values this close are the same score reached by a different sum order.
_TIE = 1e-9


class Verdict(str, Enum):
    BETTER = "better"
    CHEAPER = "cheaper_and_not_worse"
    WORSE = "worse"
    NOT_PROVEN = "not_proven"


@dataclass(frozen=True)
class Comparison:
    questions: int
    documents: int
    gain: float
    low: float
    high: float
    p_value: float
    wins: int
    losses: int
    ties: int
    # The smallest gain this many questions would find four times out of five.
    detectable: float


def _units(deltas: np.ndarray, groups: Sequence[Hashable] | None) -> tuple[np.ndarray, np.ndarray]:
    """Sum of deltas and number of questions for each document."""
    if groups is None:
        return deltas.copy(), np.ones(len(deltas))
    if len(groups) != len(deltas):
        raise ValueError("Give one document for each question.")
    index = {key: i for i, key in enumerate(dict.fromkeys(groups))}
    owner = np.array([index[key] for key in groups])
    return np.bincount(owner, weights=deltas), np.bincount(owner).astype(float)


def _signs(units: int, rng: np.random.Generator, draws: int) -> tuple[np.ndarray, bool]:
    if units <= _EXACT_UNITS:
        patterns = np.arange(2**units)[:, None] >> np.arange(units) & 1
        return 1.0 - 2.0 * patterns, True
    return rng.integers(0, 2, size=(draws, units), dtype=np.int8) * 2.0 - 1.0, False


def adjusted_p_values(
    baseline: Sequence[float],
    candidates: Sequence[Sequence[float]],
    groups: Sequence[Hashable] | None = None,
    *,
    draws: int = DRAWS,
    seed: int = 0,
) -> list[float]:
    """One-sided p-values for "this candidate beats the baseline".

    Each value already allows for having tried all the candidates: it is the
    chance that the luckiest of them would look this good if none were better.
    """
    base = np.asarray(baseline, dtype=float)
    if not len(candidates):
        return []
    sums = []
    for scores in candidates:
        values = np.asarray(scores, dtype=float)
        if values.shape != base.shape or base.ndim != 1 or not len(base):
            raise ValueError("Score every setup on the same questions.")
        if not (np.isfinite(values).all() and np.isfinite(base).all()):
            raise ValueError("Scores must be finite numbers.")
        sums.append(_units(values - base, groups)[0])
    matrix = np.stack(sums, axis=1)
    # Scale so a candidate that changes many questions does not hide one that
    # changes few. The scale is the same for every sign pattern.
    scale = np.sqrt((matrix**2).sum(axis=0))
    scale[scale <= _TIE] = np.inf
    observed = matrix.sum(axis=0) / scale
    signs, exact = _signs(len(matrix), np.random.default_rng(seed), draws)
    luckiest = (signs @ (matrix / scale)).max(axis=1)
    beats = (luckiest[:, None] >= observed - _TIE).sum(axis=0)
    if exact:
        return (beats / len(signs)).tolist()
    return ((beats + 1) / (len(signs) + 1)).tolist()


def compare(
    baseline: Sequence[float],
    candidate: Sequence[float],
    groups: Sequence[Hashable] | None = None,
    *,
    draws: int = DRAWS,
    seed: int = 0,
) -> Comparison:
    """Compare two setups scored on the same questions."""
    p_value = adjusted_p_values(baseline, [candidate], groups, draws=draws, seed=seed)[0]
    deltas = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    sums, counts = _units(deltas, groups)
    gain = float(deltas.mean())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return Comparison(
        questions=len(deltas),
        documents=len(sums),
        gain=gain,
        low=float(low),
        high=float(high),
        p_value=p_value,
        wins=int((deltas > _TIE).sum()),
        losses=int((deltas < -_TIE).sum()),
        ties=int((np.abs(deltas) <= _TIE).sum()),
        detectable=_detectable(sums - gain * counts, counts),
    )


def _detectable(residuals: np.ndarray, counts: np.ndarray, power: float = 0.8) -> float:
    if len(residuals) < 2:
        return float("inf")
    error = np.sqrt((residuals**2).sum() * len(residuals) / (len(residuals) - 1)) / counts.sum()
    normal = NormalDist()
    return float((normal.inv_cdf(1 - ALPHA) + normal.inv_cdf(power)) * error)


def look_alpha(look: int, alpha: float = ALPHA) -> float:
    """The bar for the ``look``-th decision made on the same held-out questions.

    Every look uses up some of the same total, so asking again and again cannot
    turn luck into proof: the bars over any number of looks add up to ``alpha``.
    """
    if look < 1:
        raise ValueError("Looks are counted from 1.")
    return alpha / (look * (look + 1))


def judge(
    result: Comparison,
    *,
    look: int = 1,
    p_value: float | None = None,
    margin: float = 0.01,
    cheaper: bool = False,
    alpha: float = ALPHA,
) -> Verdict:
    """Turn a held-out comparison into a decision.

    ``p_value`` replaces the pair's own when several finalists were compared
    (see ``adjusted_p_values``). A cheaper setup may replace the current one
    without being better, but only if a loss of ``margin`` or more is ruled out.
    """
    if margin <= 0:
        raise ValueError("The margin must be above zero.")
    bar = look_alpha(look, alpha)
    p_value = result.p_value if p_value is None else p_value
    if result.high < 0:
        return Verdict.WORSE
    if p_value <= bar and result.low > 0:
        return Verdict.BETTER
    if cheaper and result.low > -margin and result.documents >= 30:
        return Verdict.CHEAPER
    return Verdict.NOT_PROVEN
