"""Which passages hold a term, how often, and what that is worth in a search (BM25)."""

from __future__ import annotations

import hashlib
import math
from array import array
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np


class WordIndex:
    """The numbers of BM25 Okapi, kept so that passages can be added without reading the earlier ones again.

    Scores are those of ``rank_bm25.BM25Okapi``: a term in more than half of the passages gets ``epsilon`` times the
    average weight. That average needs only how many terms stand in 1, 2, 3... passages, so it is kept as such.
    Nothing here is locked, and what is returned are copies.
    """

    k1, b, epsilon = 1.5, 0.75, 0.25

    def __init__(self, passages: Iterable[Sequence[str]] = ()) -> None:
        self._places: dict[str, array[int]] = {}  # term -> passage, count, passage, count...
        self._spread: Counter[int] = Counter()  # number of passages -> how many terms stand in that many
        self._lengths = array("i")
        self._words = 0
        self._common_weight: float | None = None
        self.add(passages)

    def __len__(self) -> int:
        return len(self._lengths)

    @property
    def lengths(self) -> np.ndarray:
        return np.array(self._lengths, dtype=np.float64)

    @property
    def average_length(self) -> float:
        return self._words / len(self._lengths) if self._lengths else 0.0

    def add(self, passages: Iterable[Sequence[str]]) -> None:
        """Add passages, as lists of words, after the ones already here."""
        for words in passages:
            number = len(self._lengths)
            for term, count in Counter(words).items():
                places = self._places.get(term)
                if places is None:
                    places = self._places[term] = array("i")
                else:
                    self._spread[len(places) // 2] -= 1
                places.extend((number, count))
                self._spread[len(places) // 2] += 1
            self._lengths.append(len(words))
            self._words += len(words)
        self._common_weight = None

    def get(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(ascending passage numbers, counts), or None for an unknown term."""
        places = self._places.get(term)
        if places is None:
            return None
        pairs = np.array(places, dtype=np.int32)
        return pairs[::2], pairs[1::2]

    def weight(self, term: str) -> float:
        """How much a term says: the fewer passages hold it, the more."""
        places = self._places.get(term)
        if places is None:
            return 0.0
        weight = self._weight(len(places) // 2)
        if weight >= 0:
            return weight
        if self._common_weight is None:
            # fsum: the same number in whatever order the passages came.
            total = math.fsum(terms * self._weight(held) for held, terms in self._spread.items() if terms)
            self._common_weight = self.epsilon * (total / len(self._places))
        return self._common_weight

    def _weight(self, held: int) -> float:
        return math.log(len(self._lengths) - held + 0.5) - math.log(held + 0.5)

    def terms(self) -> dict[str, set[int]]:
        """Every term with the passages that hold it."""
        return {term: set(places[::2]) for term, places in self._places.items()}


def with_all(found: Sequence[tuple[np.ndarray, np.ndarray] | None]) -> np.ndarray:
    """Ascending passages that stand in every one of these results of ``WordIndex.get``."""
    if not found or any(item is None for item in found):
        return np.empty(0, dtype=np.int32)
    rows = sorted((item[0] for item in found), key=len)
    common = rows[0]
    for other in rows[1:]:
        common = np.intersect1d(common, other, assume_unique=True)
    return common


def passage_order(passages: Iterable[tuple[str, int, str]]) -> np.ndarray:
    """Map index rows to file order without moving any vectors or postings."""
    keys = [(title, start, hashlib.sha256(text.encode()).digest()) for title, start, text in passages]
    order = np.empty(len(keys), dtype=np.intp)
    order[sorted(range(len(keys)), key=keys.__getitem__)] = np.arange(len(keys))
    return order


def top_positions(scores: np.ndarray, rows: np.ndarray, top_k: int, order: np.ndarray | None) -> np.ndarray:
    """Positions in a scored subset. Keep every tie at the cutoff until file order is known."""
    if top_k <= 0:
        return np.empty(0, dtype=np.intp)
    if len(scores) > top_k:
        limit = np.partition(scores, len(scores) - top_k)[len(scores) - top_k]
        positions = np.flatnonzero(scores >= limit)
    else:
        positions = np.arange(len(scores))
    tied = rows[positions]
    keys = tied if order is None else order[tied]
    return positions[np.lexsort((keys, -scores[positions]))[:top_k]]


def best(scores: np.ndarray, top_k: int, order: np.ndarray | None = None) -> list[tuple[int, float]]:
    """The highest positive scores, ties in passage order."""
    rows = np.flatnonzero(scores > 0)
    selected = top_positions(scores[rows], rows, top_k, order)
    return [(int(row), float(scores[row])) for row in rows[selected]]
