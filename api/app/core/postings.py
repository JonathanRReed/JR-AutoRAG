"""Which passages hold a term, how often, and what that is worth in a search (BM25)."""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left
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
        # Postings point to stable slots. Only these two short arrays change
        # when the rows after a file move. Each is the inverse of the other.
        self._slots = array("i")
        self._rows = array("i")
        self._free = array("i")
        self._moved = False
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
            if self._free:
                number = self._free.pop()
                self._rows[number] = len(self._slots)
            else:
                number = len(self._rows)
                self._rows.append(len(self._slots))
            self._slots.append(number)
            for term, count in Counter(words).items():
                places = self._places.get(term)
                if places is None:
                    places = self._places[term] = array("i")
                else:
                    self._spread[len(places) // 2] -= 1
                if places and places[-2] > number:
                    at = 2 * bisect_left(memoryview(places)[::2], number)
                    places[at:at] = array("i", (number, count))
                else:
                    places.extend((number, count))
                self._spread[len(places) // 2] += 1
            self._lengths.append(len(words))
            self._words += len(words)
        self._common_weight = None

    def slot(self, row: int) -> int:
        return self._slots[row]

    def rows(self, slots: Iterable[int]) -> list[int]:
        return [self._rows[slot] for slot in slots]

    def replace(self, start: int, old: Sequence[Sequence[str]], new: Sequence[Sequence[str]]) -> None:
        """Replace contiguous passages, touching only the terms in the old and new text."""
        end = start + len(old)
        self._moved = True
        for slot, words in zip(self._slots[start:end], old, strict=True):
            for term in set(words):
                places = self._places[term]
                self._spread[len(places) // 2] -= 1
                at = 2 * bisect_left(memoryview(places)[::2], slot)
                del places[at:at + 2]
                if places:
                    self._spread[len(places) // 2] += 1
                else:
                    del self._places[term]
            self._words -= len(words)
            self._free.append(slot)
        del self._slots[start:end]
        del self._lengths[start:end]
        self.add(new)
        if new:
            for values in (self._slots, self._lengths):
                added = values[-len(new):]
                del values[-len(new):]
                values[start:start] = added
        stop = start + len(new) if len(new) == len(old) else len(self)
        slots = np.frombuffer(self._slots, dtype=np.int32)[start:stop]
        np.frombuffer(self._rows, dtype=np.int32)[slots] = np.arange(start, stop, dtype=np.int32)

    def get(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(ascending passage numbers, counts), or None for an unknown term."""
        places = self._places.get(term)
        if places is None:
            return None
        pairs = np.array(places, dtype=np.int32)
        if not self._moved:
            return pairs[::2], pairs[1::2]
        rows = np.frombuffer(self._rows, dtype=np.int32)[pairs[::2]]
        order = np.argsort(rows, kind="stable")
        return rows[order], pairs[1::2][order]

    def weight(self, term: str) -> float:
        """How much a term says: the fewer passages hold it, the more."""
        places = self._places.get(term)
        return 0.0 if places is None else self.worth(len(places) // 2, len(self._lengths))

    def worth(self, held: int, passages: int) -> float:
        """The weight of a term that stands in ``held`` of ``passages`` passages."""
        weight = math.log(passages - held + 0.5) - math.log(held + 0.5)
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
        return {term: set(self.rows(places[::2])) for term, places in self._places.items()}


def with_all(found: Sequence[tuple[np.ndarray, np.ndarray] | None]) -> np.ndarray:
    """Ascending passages that stand in every one of these results of ``WordIndex.get``."""
    if not found or any(item is None for item in found):
        return np.empty(0, dtype=np.int32)
    rows = sorted((item[0] for item in found), key=len)
    common = rows[0]
    for other in rows[1:]:
        common = np.intersect1d(common, other, assume_unique=True)
    return common


def best(scores: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    """The highest positive scores, ties in passage order."""
    if top_k <= 0:
        return []
    rows = np.flatnonzero(scores > 0)
    if len(rows) > top_k:
        limit = np.partition(scores[rows], len(rows) - top_k)[len(rows) - top_k]
        rows = rows[scores[rows] >= limit]
    order = np.lexsort((rows, -scores[rows]))[:top_k]
    return [(int(row), float(scores[row])) for row in rows[order]]
