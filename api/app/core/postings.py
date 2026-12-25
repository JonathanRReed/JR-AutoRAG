"""Which passages hold a term, and how often, in two flat arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


class Postings:
    def __init__(self, counts: Sequence[Mapping[str, int]] = ()) -> None:
        """``counts`` holds term counts per passage, in passage order."""
        slots: dict[str, int] = {}
        sizes = np.fromiter((len(count) for count in counts), dtype=np.int64, count=len(counts))
        total = int(sizes.sum())
        terms = np.fromiter((slots.setdefault(term, len(slots)) for count in counts for term in count),
                            dtype=np.int32, count=total)
        amounts = np.fromiter((n for count in counts for n in count.values()), dtype=np.int32, count=total)
        order = np.argsort(terms, kind="stable")  # stable keeps passages ascending within a term
        self._slots = slots
        self._rows = np.repeat(np.arange(len(counts), dtype=np.int32), sizes)[order]
        self._amounts = amounts[order]
        self._starts = np.concatenate([[0], np.cumsum(np.bincount(terms, minlength=len(slots)))]).astype(np.int64)

    def get(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(ascending passage numbers, counts), or None for an unknown term."""
        slot = self._slots.get(term)
        if slot is None:
            return None
        part = slice(self._starts[slot], self._starts[slot + 1])
        return self._rows[part], self._amounts[part]

    def with_all(self, terms: Sequence[str]) -> np.ndarray:
        """Ascending passages that hold every one of these terms."""
        found = [self.get(term) for term in terms]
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
