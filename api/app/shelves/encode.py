"""Make the vectors of files whose words are on the shelf already.

This goes on beside the reading, in processes of their own that only get the time that nobody else wants. Files are taken in the
order of their numbers, so one number says how far this is. A file that changes gets a new number, and new vectors with it.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from .meaning import Vectors, excerpts, made
from .models import NUMBERS, SEARCH
from .store import Shelf, ShelfError, Snapshot

if TYPE_CHECKING:
    from .build import Readers

_EXCERPTS_AT_ONCE = 512
_FILES_AT_ONCE = 10_000
THREADS = 4  # Of one process.


class Encoder:
    def __init__(self, shelf: Shelf, upto: int, workers: Readers) -> None:
        self._shelf, self._workers = shelf, workers
        self._files: deque[int] = deque()  # That come next.
        self._listed = self._given = self._reached = upto  # Files below these numbers were looked up, given out, and are done.
        self._sent = self._taken = 0
        self._early: dict[int, tuple[Vectors | None, int]] = {}  # Results that came before the one in front of them.
        self._done: list[Vectors] = []
        self._lost: set[int] = set()

    def drop(self, numbers: list[int]) -> None:
        """These files were replaced or taken out."""
        self._lost.update(numbers)

    def step(self, end: int, wait: float = 0.0) -> bool:
        """Give out work for the files below ``end``, and take what is done. False when nothing is left to do."""
        self._fill(end)
        while self._workers.open and (got := self._workers.results(wait)) is not None:
            (number, entries, upto), data = got[0]["entry"], got[1]
            whole = len(data) == len(entries) * NUMBERS * 2
            halves = np.frombuffer(data if whole else b"", "<f2")
            if not whole or not np.isfinite(halves).all():
                raise ShelfError("encoder_failed", "The process that makes the vectors ended.", "shelf update goes on with them.")
            self._take(number, made(entries, halves.reshape(-1, NUMBERS)), upto)
            wait = 0.0
        self._fill(end)  # All of it may have been done already, so only now it shows whether there is more.
        return bool(self._workers.open)

    def _fill(self, end: int) -> None:
        while self._workers.open < 2 * self._workers.count and self._give(end):
            pass

    def _give(self, end: int) -> bool:
        entries: list[tuple[int, int, int, str]] = []
        texts: list[str] = []
        seen: Snapshot | None = None
        while len(texts) < _EXCERPTS_AT_ONCE:
            if self._files:
                if (number := self._files.popleft()) in self._lost:
                    continue
                seen = seen or self._shelf.snapshot()
                facts, batch = seen.file(number), seen.batch_of(number)
                for row, text in excerpts(facts["title"], facts["first_row"], facts["rows"], lambda row: batch.passage(row, number)[1]):
                    entries.append((number, row, facts["day"], facts["type"]))
                    texts.append(text)
            elif self._listed < end:
                first, self._listed = self._listed, min(end, self._listed + _FILES_AT_ONCE)
                seen = seen or self._shelf.snapshot()
                self._files.extend(seen.alive(seen.with_text(first, self._listed)))
            else:
                break
        upto = self._files[0] if self._files else self._listed
        if upto == self._given:
            return False
        self._sent, self._given = self._sent + 1, upto
        if texts:
            self._workers.add([{"texts": texts, "entry": (self._sent, entries, upto)}])
        else:
            self._take(self._sent, None, upto)
        return True

    def _take(self, number: int, vectors: Vectors | None, upto: int) -> None:
        self._early[number] = vectors, upto
        while (found := self._early.pop(self._taken + 1, None)) is not None:
            self._taken += 1
            self._reached = found[1]
            if found[0] is not None:
                self._done.append(found[0])

    @property
    def excerpts(self) -> int:
        """That are done and not on the shelf yet."""
        return sum(len(one.files) for one in self._done)

    def results(self) -> tuple[list[Vectors], int]:
        """What is done since the last time, and up to which file."""
        lost = np.fromiter(self._lost, "<u4")
        found = [one.only(~np.isin(one.files, lost)) for one in self._done]
        self._done = []
        return [one for one in found if len(one.files)], self._reached

    def close(self) -> None:
        self._workers.close()


def main() -> int:
    """Read jobs from stdin, one JSON object per line, and write the vectors to stdout with their length in front."""
    from ..model_store import load_embedder

    os.nice(19)
    model = load_embedder(SEARCH)
    out = sys.stdout.buffer
    out.write(b"ready\n")
    out.flush()
    for line in sys.stdin.buffer:
        data = model.encode(json.loads(line)["texts"]).astype("<f2").tobytes()
        out.write(struct.pack("<Q", len(data)) + data)
        out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
