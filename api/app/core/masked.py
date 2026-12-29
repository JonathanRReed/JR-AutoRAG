"""Search the passages as one caller may see them: some documents not at all, and personal data in others masked.

The index holds the texts as they are stored. A hit on a masked value, a better place in the list or one more passage in the
count would tell that the value is there. So a passage with a masked value is searched by the words that are left of it.
"""

from __future__ import annotations

import math
from collections import Counter
from functools import cached_property

import numpy as np

from .chunking import Chunk
from .postings import WordIndex
from .words import words


class MaskedDocument:
    """A document with masked values. ``text`` has one sign for each sign of the stored text."""

    def __init__(self, version: str, title: str, text: str) -> None:
        self.version, self.title, self.text = version, title, text
        self._passages: dict[tuple[int, int], tuple[str, list[str], Counter[str]] | None] = {}

    @cached_property
    def title_words(self) -> set[str]:
        return set(words(self.title))

    @cached_property
    def words(self) -> set[str]:
        return self.title_words | set(words(self.text))

    def passage(self, chunk: Chunk) -> tuple[str, list[str], Counter[str]] | None:
        """The text of a passage, its words, and how often each is in it. None when nothing in it is masked, nor in the headings it is searched by."""
        place = chunk.start_char, chunk.end_char
        if place not in self._passages:
            text = self.text[slice(*place)]
            lead = (chunk.metadata or {}).get("lead") or ""
            if text == chunk.text and self.words.issuperset(words(lead)):
                self._passages[place] = None
            else:
                held = words(text)
                self._passages[place] = text, held, Counter(held)
        return self._passages[place]


class Shown:
    """The passages of one search. ``rows`` are those that may be shown, or None for all."""

    def __init__(self, chunks: list[tuple[str, Chunk]], rows: set[int] | None, masked: dict[str, MaskedDocument],
                 rows_of: dict[str, list[int]]) -> None:
        self._chunks, self._documents = chunks, masked
        self._inside = np.ones(len(chunks), dtype=bool)
        if rows is not None:
            self._inside[:] = False
            self._inside[list(rows)] = True
        self.passages = int(np.count_nonzero(self._inside))
        self.masked = {
            row: passage for doc_id, document in masked.items() for row in rows_of.get(doc_id, ())
            if self._inside[row] and (passage := document.passage(chunks[row][1])) is not None
        }
        self._untouched = self._inside.copy()
        self._untouched[list(self.masked)] = False

    def get(self, index: WordIndex, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        """As ``WordIndex.get``, for what may be shown."""
        rows, counts = index.get(term) or (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
        keep = self._untouched[rows]
        rows, counts = rows[keep], counts[keep]
        more = [(row, count) for row, (_, _, held) in self.masked.items() if (count := held.get(term))]
        if more:
            rows = np.concatenate([rows, np.array([row for row, _ in more], dtype=np.int32)])
            counts = np.concatenate([counts, np.array([count for _, count in more], dtype=np.int32)])
            order = np.argsort(rows, kind="stable")
            rows, counts = rows[order], counts[order]
        return (rows, counts) if len(rows) else None

    def rarity(self, found: tuple[np.ndarray, np.ndarray] | None) -> float:
        """How much a word of the question says. One that stands nowhere says most."""
        return math.log(1 + self.passages / (1 + (0 if found is None else len(found[0]))))

    def text(self, row: int) -> str | None:
        """The masked text of this passage, or None when it is searched as it is."""
        return self.masked[row][0] if row in self.masked else None

    def in_title(self, doc_id: str, term: str) -> bool:
        return doc_id not in self._documents or term in self._documents[doc_id].title_words

    def in_heading(self, row: int, term: str) -> bool:
        doc_id = self._chunks[row][0]
        return doc_id not in self._documents or term in self._documents[doc_id].words
