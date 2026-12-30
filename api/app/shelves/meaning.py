"""Search by meaning: a few excerpts of each file as vectors, on disk and compared with a question.

Needs numpy, so it is only imported for a shelf that has vectors.

A file of vectors never changes. For each excerpt it holds one bit per number, which is enough to pick the ones that are worth a
closer look, and the numbers in half precision. The bits lie in columns, because many of them are compared at once.
"""

from __future__ import annotations

import heapq
import json
import mmap
import os
import re
import struct
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from .models import NUMBERS, processors

_LETTERS = 225  # Of an excerpt.
_PARTS = 5  # After the opening, one excerpt from each fifth of the file.
_LONG_WORD = re.compile(r"[^\W\d_]{5,}")
_COLUMNS = NUMBERS // 64
CLOSER = 4000  # So many excerpts are compared by their numbers, over all shelves that were named.
_MOST_ALIKE = 4 * CLOSER
_NOT_ASKED = NUMBERS + 1  # The distance of an excerpt that may not be found.
_AT_ONCE = 250_000
_SMALL = 100_000  # Neighbouring files of vectors with fewer excerpts than this are made into one, at a clean-up
_MANY = 16  # or when there are more of them than this.
_ONE_BY_ONE = [("files", "<u4"), ("rows", "<u4"), ("days", "<u4"), ("types", "S8")]


def excerpts(title: str, first: int, count: int, text_of: Callable[[int], str]) -> list[tuple[int, str]]:
    """The places of a file that stand for it: its title with its opening, then from each fifth of the rest the passage with
    the most different long words, out of three. ``text_of`` gives a passage by its number."""
    opening = text_of(first)
    seen = {opening[:64]}
    found = [(first, " ".join(f"{title[:105]} {opening}".split())[:_LETTERS])]
    for part in range(_PARTS):
        low, high = (first + 1 + (count - 1) * end // _PARTS for end in (part, part + 1))
        best = None
        for row in sorted({low, (low + high) // 2, high - 1}) if high > low else ():
            text = text_of(row)
            if text[:64] not in seen:
                seen.add(text[:64])
                excerpt = " ".join(text.split())[:_LETTERS]
                one = len(set(_LONG_WORD.findall(excerpt))), row, excerpt
                best = one if best is None else max(best, one)
        if best:
            found.append(best[1:])
    return found


def bits(halves: np.ndarray) -> np.ndarray:
    """One bit for each number, in columns of 64."""
    return np.packbits(~np.signbit(halves), axis=1).view("<u8").T


class Vectors(NamedTuple):
    """Excerpts in the order of their files, on disk or before they get there."""

    files: np.ndarray
    rows: np.ndarray
    days: np.ndarray
    types: np.ndarray
    bits: np.ndarray
    halves: np.ndarray

    def only(self, kept: np.ndarray) -> Vectors:
        return Vectors(*(one[:, kept] if name == "bits" else one[kept] for name, one in zip(self._fields, self, strict=True)))


def made(entries: list[tuple[int, int, int, str]], halves: np.ndarray) -> Vectors:
    """``entries``: file, passage, day and type of each excerpt."""
    columns = zip(*entries, strict=True)
    return Vectors(*(np.array(column, kind) for column, (_, kind) in zip(columns, _ONE_BY_ONE, strict=True)), bits(halves), halves)


def write(path: Path, parts: list[Vectors]) -> int:
    count = sum(len(one.files) for one in parts)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
        for column in range(_COLUMNS):
            for one in parts:
                out.write(np.ascontiguousarray(one.bits[column]).data)
        for name, _ in _ONE_BY_ONE:
            for one in parts:
                out.write(np.ascontiguousarray(getattr(one, name)).tobytes())
        for one in parts:
            for at in range(0, len(one.files), 65_536):
                out.write(np.ascontiguousarray(one.halves[at:at + 65_536]).data)
        last = json.dumps({"excerpts": count, "numbers": NUMBERS}).encode()
        out.write(last + struct.pack("<Q", len(last)))
        out.flush()
        os.fsync(out.fileno())
    return count


def opened(path: Path) -> Vectors:
    with open(path, "rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    size, = struct.unpack("<Q", data[-8:])
    count, at = json.loads(data[-8 - size:-8])["excerpts"], 0

    def take(kind: str, *shape: int) -> np.ndarray:
        nonlocal at
        found = np.frombuffer(data, kind, int(np.prod(shape)), at).reshape(shape)
        at += found.nbytes
        return found

    columns = take("<u8", _COLUMNS, count)
    return Vectors(*(take(kind, count) for _, kind in _ONE_BY_ONE), columns, take("<f2", count, NUMBERS))


# What a shelf holds of them


def _gone(folder: Path, state: dict[str, Any]) -> np.ndarray:
    return np.fromfile(folder / state["gone"], "<u4") if state["gone"] else np.empty(0, "<u4")


def _places_of(vectors: Vectors, numbers: np.ndarray) -> np.ndarray:
    """Where the excerpts of these files are."""
    return np.flatnonzero(np.isin(vectors.files, numbers))


def without(folder: Path, state: dict[str, Any], numbers: Iterable[int], generation: int) -> dict[str, Any]:
    """The same vectors, but those of these files don't count any more. They leave the disk at the next clean-up."""
    dropped = np.unique(np.fromiter(numbers, "<u4"))
    held = [dropped[np.isin(dropped, opened(folder / name).files)] for name in state["batches"]] if len(dropped) else []
    if not any(map(len, held)):
        return state
    name = f"gone.{generation}"
    with open(os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as out:
        out.write(np.unique(np.concatenate([_gone(folder, state), *held])).astype("<u4").tobytes())
        out.flush()
        os.fsync(out.fileno())
    return {**state, "gone": name}


def merged(folder: Path, state: dict[str, Any], generation: int) -> dict[str, Any]:
    """Make small files of vectors into few when there are many of them. A reader keeps each one open."""
    small = sum((folder / name).stat().st_size < _SMALL * (4 + 2 * NUMBERS) for name in state["batches"])
    return {**cleaned(folder, {**state, "gone": None}, generation), "gone": state["gone"]} if small > _MANY else state


def cleaned(folder: Path, state: dict[str, Any], generation: int) -> dict[str, Any]:
    """Write the files of vectors again that hold some of deleted files, and make small neighbours into one."""
    gone, names = _gone(folder, state), []
    waiting: list[tuple[str, Vectors, bool]] = []

    def flush() -> None:
        if len(waiting) == 1 and not waiting[0][2]:
            names.append(waiting[0][0])
        elif waiting:
            names.append(f"{waiting[0][0].partition('.')[0]}.{generation}")
            write(folder / names[-1], [one for _, one, _ in waiting])
        waiting.clear()

    for name in state["batches"]:
        vectors = opened(folder / name)
        if changed := len(dead := _places_of(vectors, gone)) > 0:
            kept = np.ones(len(vectors.files), bool)
            kept[dead] = False
            vectors = vectors.only(kept)
        if not changed and len(vectors.files) >= _SMALL:
            flush()
            names.append(name)
        elif len(vectors.files):
            waiting.append((name, vectors, changed))
            if sum(len(one.files) for _, one, _ in waiting) >= _SMALL:
                flush()
    flush()
    return {**state, "batches": names, "gone": None}


class Meaning:
    """The vectors of a shelf in one state."""

    def __init__(self, folder: Path, state: dict[str, Any], gone: frozenset[int], held: dict[str, Vectors]) -> None:
        self.parts = {name: held.get(name) or opened(folder / name) for name in state["batches"]}
        numbers = np.union1d(_gone(folder, state), np.fromiter(gone, "<u4"))
        self.dead = {name: _places_of(one, numbers) for name, one in self.parts.items()}


# From a question to files


class Near(NamedTuple):
    """An excerpt, and how close it is to the question."""

    shelf: int
    number: int
    row: int
    alike: float


@cache
def _threads() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(min(16, processors()), thread_name_prefix="shelf-vectors")


def nearest(shelves: list[Meaning | None], chosen: list[Any], question: np.ndarray, files: int, path_of: Callable[[int, int], list[str]]) -> list[Near]:
    """The excerpts that are closest to the question, from at least so many files, as far as there are any.

    The bits pick the excerpts for a closer look. It's the same number of them on one shelf or on several, and all that are as
    close as the last one come along, so it doesn't matter how the files are spread. When that would be too many, those come along
    whose names are first. ``path_of`` gives the parts of a file's path by its shelf and number, see ``search.upwards``.
    """
    mark = bits(question.astype("<f2")[None])[:, 0]
    work = [(place, part, dead, at) for place, shelf in enumerate(shelves) if shelf
            for name, part in shelf.parts.items() for dead in (shelf.dead[name],) for at in range(0, len(part.files), _AT_ONCE)]

    def look(job: tuple[int, Vectors, np.ndarray, int]) -> tuple[np.ndarray, np.ndarray]:
        place, part, dead, at = job
        far = _distances(part, mark, slice(at, at + _AT_ONCE), chosen[place])
        far[dead[(dead >= at) & (dead < at + _AT_ONCE)] - at] = _NOT_ASKED
        return far, np.bincount(far, minlength=_NOT_ASKED + 1)

    looked = list(_threads().map(look, work))
    if not looked:
        return []
    reached = np.cumsum(sum(counts for _, counts in looked)[:_NOT_ASKED])
    limit = min(int(np.searchsorted(reached, min(CLOSER, reached[-1]))), NUMBERS)
    if limit and reached[limit] > _MOST_ALIKE and reached[limit - 1]:
        limit -= 1
    picked = [np.flatnonzero(far <= limit) + start for (*_, start), (far, _) in zip(work, looked, strict=True)]
    if sum(map(len, picked)) > _MOST_ALIKE:
        picked = _first_by_path([(place, part, at) for (place, part, *_), at in zip(work, picked, strict=True)], path_of)
    found = []
    exact = question.astype("<f8")
    for (place, part, *_), at in zip(work, picked, strict=True):
        # Rounded, so that the last digits, which depend on the processor, decide nothing.
        alike = np.round(part.halves[at].astype("<f8") @ exact, 4)
        found += zip([place] * len(at), part.files[at].tolist(), part.rows[at].tolist(), alike.tolist(), strict=True)
    found.sort(key=lambda one: -one[3])
    return [Near(*one) for one in _from_files(found, files)]


def _first_by_path(picked: list[tuple[int, Vectors, np.ndarray]], path_of: Callable[[int, int], list[str]]) -> list[np.ndarray]:
    """As many of these excerpts as get a closer look, in the order that ``path_of`` gives."""
    path = cache(path_of)
    everything = ((path(place, number), place, row, job, one) for job, (place, part, at) in enumerate(picked)
                  for one, number, row in zip(at.tolist(), part.files[at].tolist(), part.rows[at].tolist(), strict=True))
    first: list[list[int]] = [[] for _ in picked]
    for *_, job, one in heapq.nsmallest(_MOST_ALIKE, everything):
        first[job].append(one)
    return [np.array(sorted(ones), np.int64) for ones in first]


def _distances(part: Vectors, mark: np.ndarray, here: slice, chosen: Any) -> np.ndarray:
    """In how many bits each excerpt differs from the question."""
    far = np.zeros(len(part.files[here]), np.uint16)
    for column, sign in zip(part.bits, mark, strict=True):
        far += np.bitwise_count(column[here] ^ sign)
    asked = np.ones(len(far), bool)
    if chosen.files is not None:
        asked &= np.isin(part.files[here], np.fromiter(chosen.files, "<u4"))
    if chosen.types:
        asked &= np.isin(part.types[here], np.array([kind.encode() for kind in chosen.types]))
    if chosen.after or chosen.before != 99_999_999:
        asked &= (part.days[here] >= max(1, chosen.after)) & (part.days[here] <= chosen.before)
    far[~asked] = _NOT_ASKED
    return far


def _from_files(found: list[tuple[int, int, int, float]], files: int) -> Iterator[tuple[int, int, int, float]]:
    """From the best one down until there are so many files, with those that are as good as the last one."""
    seen: set[tuple[int, int]] = set()
    least = None
    for one in found:
        if least is not None and one[3] < least:
            return
        seen.add(one[:2])
        if least is None and len(seen) >= files:
            least = one[3]
        yield one
