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

# The acceptance rule for a search setup. The false-accept rate follows from
# SEALED_USES and ALPHA. The other limits are judgment calls: they keep small
# exams and tiny gains from changing a working setup.
SEALED_USES = 3
MIN_QUESTIONS = 60
MIN_DOCUMENTS = 20
MIN_GAIN = 0.03
CHEAPER_QUESTIONS = 150
CHEAPER_DOCUMENTS = 30
CHEAPER_MARGIN = 0.05
MAX_FALSE_ANSWER_RISE = 0.05
# With more of the sealed questions than this left out because the model gave no usable reply, nothing is decided.
MAX_UNDECIDED = 0.05

# What 2,000 simulated rounds through ``decide`` gave for setups no better than the current one: at most 1.6% and 4.2%.
LUCK = (
    "A setup that is no better is called better in under 2% of single decisions, "
    f"and in up to about 4% of sealed sets over the {SEALED_USES} times each may be used."
)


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


def _p_value(sums: np.ndarray, *, draws: int, seed: int) -> float:
    """One-sided paired sign-flip p-value for "candidate beats baseline"."""
    scale = float(np.sqrt((sums**2).sum()))
    if scale <= _TIE:
        return 1.0
    unit = sums / scale
    signs, exact = _signs(len(sums), np.random.default_rng(seed), draws)
    beats = int(((signs @ unit) >= unit.sum() - _TIE).sum())
    if exact:
        return beats / len(signs)
    return (beats + 1) / (len(signs) + 1)


def compare(
    baseline: Sequence[float],
    candidate: Sequence[float],
    groups: Sequence[Hashable] | None = None,
    *,
    draws: int = DRAWS,
    seed: int = 0,
    alpha: float = ALPHA,
) -> Comparison:
    """Compare two setups scored on the same questions.

    ``alpha`` is the bar the result will be held to. It sets ``detectable`` and
    widens the interval when it is stricter than 95% needs.
    """
    base = np.asarray(baseline, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if cand.shape != base.shape or base.ndim != 1 or not len(base):
        raise ValueError("Score every setup on the same questions.")
    if not (np.isfinite(cand).all() and np.isfinite(base).all()):
        raise ValueError("Scores must be finite numbers.")
    deltas = cand - base
    sums, counts = _units(deltas, groups)
    p_value = _p_value(sums, draws=draws, seed=seed)
    gain = float(deltas.mean())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    # A stricter bar widens the interval too, so a verdict read from it keeps the same promise.
    tail = min(0.025, alpha)
    low, high = np.quantile(means, (tail, 1 - tail))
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
        detectable=_detectable(sums - gain * counts, counts, alpha),
    )


def _detectable(residuals: np.ndarray, counts: np.ndarray, alpha: float, power: float = 0.8) -> float:
    if len(residuals) < 2:
        return float("inf")
    error = np.sqrt((residuals**2).sum() * len(residuals) / (len(residuals) - 1)) / counts.sum()
    normal = NormalDist()
    return float((normal.inv_cdf(1 - alpha) + normal.inv_cdf(power)) * error)


def judge(
    result: Comparison,
    *,
    margin: float = 0.01,
    cheaper: bool = False,
    bar: float = ALPHA,
) -> Verdict:
    """Turn a held-out comparison into a decision.

    A cheaper setup may replace the current one without being better, but only
    if a loss of ``margin`` or more is ruled out.
    """
    if margin <= 0:
        raise ValueError("The margin must be above zero.")
    if result.high < 0:
        return Verdict.WORSE
    if result.p_value <= bar and result.low > 0:
        return Verdict.BETTER
    if cheaper and result.low > -margin and result.documents >= CHEAPER_DOCUMENTS:
        return Verdict.CHEAPER
    return Verdict.NOT_PROVEN


@dataclass(frozen=True)
class FalseAnswers:
    """How often each setup answered a question the documents cannot answer."""

    questions: int
    before: int
    after: int


def too_small(questions: int, documents: int, *, cheaper: bool = False) -> str | None:
    """Why an exam of this size cannot prove a change, or None if it can."""
    needed, spread = (CHEAPER_QUESTIONS, CHEAPER_DOCUMENTS) if cheaper else (MIN_QUESTIONS, MIN_DOCUMENTS)
    if questions >= needed and documents >= spread:
        return None
    return (
        f"The sealed test has {questions} answerable questions from {documents} documents. "
        f"Proof needs at least {needed} from {spread}."
    )


def decide(
    sealed: Comparison,
    *,
    cheaper: bool = False,
    user: Comparison | None = None,
    false_answers: FalseAnswers | None = None,
) -> tuple[Verdict, str]:
    """The whole acceptance rule for one frozen challenger, with the reason in one sentence.

    ``user`` compares the setups on questions the user wrote. ``false_answers``
    must be given for a change to be accepted: better search can make the app
    answer questions it should refuse.
    """
    record = f"It won {sealed.wins} sealed questions, lost {sealed.losses} and tied {sealed.ties}"
    verdict = judge(sealed, margin=CHEAPER_MARGIN, cheaper=cheaper, bar=ALPHA / SEALED_USES)
    if verdict is Verdict.WORSE:
        return verdict, f"{record}, which is worse than the current setup."
    if verdict is Verdict.BETTER and sealed.gain < MIN_GAIN:
        verdict = Verdict.NOT_PROVEN
        if not cheaper:
            return verdict, f"{record}. The gain of {sealed.gain:.3f} is real but too small to be worth a change."
    if verdict is Verdict.NOT_PROVEN and cheaper and sealed.low > -CHEAPER_MARGIN:
        verdict = Verdict.CHEAPER
    if verdict is Verdict.NOT_PROVEN:
        return verdict, (
            f"{record}, which could be luck. The smallest gain this exam could reliably see is {sealed.detectable:.3f}."
        )
    small = too_small(sealed.questions, sealed.documents, cheaper=verdict is Verdict.CHEAPER)
    if small:
        return Verdict.NOT_PROVEN, small
    if user is not None and user.gain < -_TIE:
        return Verdict.NOT_PROVEN, (
            f"{record}, but it did worse on the questions you wrote ({user.wins} won, {user.losses} lost)."
        )
    if false_answers is None or not false_answers.questions:
        return Verdict.NOT_PROVEN, (
            f"{record}, but it was not checked on questions your documents cannot answer, so it stays a suggestion."
        )
    rise = (false_answers.after - false_answers.before) / false_answers.questions
    if rise > MAX_FALSE_ANSWER_RISE + _TIE:
        return Verdict.NOT_PROVEN, (
            f"{record}, but it answered {false_answers.after} of {false_answers.questions} questions it should "
            f"refuse, up from {false_answers.before}."
        )
    if verdict is Verdict.CHEAPER:
        return verdict, f"{record}. It is faster, and a loss of {CHEAPER_MARGIN} or more is ruled out."
    return verdict, f"{record}. {LUCK}"
