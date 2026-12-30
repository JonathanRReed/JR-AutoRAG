"""Search one or many shelves at once. What a shelf that is not asked holds has no influence on any score."""

from __future__ import annotations

import fnmatch
import heapq
import math
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Any, NamedTuple

import tantivy

from ..core.words import words
from .models import processors
from .reading import PART, READY, Passage, index_words
from .store import NAMES, SCHEMAS, WORDS, Snapshot, Words, key

POOL = 200  # So many passages are put in order.
_FILES = 100  # From so many files, when there are as many.
_SPARE = 1.1  # The index picks more than that, because its own order is a little off.
_MOST_HITS = 3200
BY_MEANING = 100  # Files that are closest to the question by meaning.
RERANKED = 50  # Files that the second model puts in order. Chosen on 122 questions over 200 GB, like its weight.
_CLOSE, _FITTING = 0.5, 7.0  # A similarity, and a score of the second model. On the same questions, hardly a right file is below them.
_FIRST = 9  # The first file of a list gets 1/10, the next one 1/11 and so on.
_BY_NAME = 50  # Files whose names fit are looked at as well.
_LOOSE = 0.02  # The scores of two groups of a word index may differ by this much. Otherwise it's searched as a whole.
_WINDOW = 12
_BEHIND = 400  # Bytes behind a passage, where a word that is broken at its end goes on.
_LISTED = 5000  # The word index gets a list of files up to this length. Above it, their passages are picked out afterwards.
_FIRST_LETTERS = 3000  # Counts as the first page of a file without pages.
Query, Occur = tantivy.Query, tantivy.Occur


class Which(NamedTuple):
    """The files of one shelf that are asked for. ``None``: all of them."""

    files: frozenset[int] | None
    types: tuple[str, ...]
    after: int
    before: int

    def allows(self, number: int) -> bool:
        return self.files is None or number in self.files


class Candidate(NamedTuple):
    """A passage that may answer the question. Later models can put these in another order, see ``rank``."""

    shelf: int
    number: int
    row: int
    words: float  # How well its words fit the question. 0 when only the name of the file fits.
    facts: dict[str, Any]
    passage: Passage
    text: str
    held: list[str]  # Its words, as the index has them.


class Ranked(NamedTuple):
    score: float
    parts: dict[str, float]
    candidate: Candidate
    facts: dict[str, dict[str, float]] = {}  # What else is known about some parts.


def which(shelf: Snapshot, files: frozenset[int] | None, args: dict[str, Any]) -> Which:
    if path := args["path"]:
        found = _with_path(shelf, path)
        files = found if files is None else files & found
    types = tuple(sorted({kind.lower().lstrip(".") for kind in args["type"]}))
    return Which(files, types, _day(args["after"], 0), _day(args["before"], 99_999_999))


def _day(day: str | None, other: int) -> int:
    return int(day.replace("-", "")) if day else other


def _with_path(shelf: Snapshot, path: str) -> frozenset[int]:
    pattern = key(path if "*" in path else f"*{path}*")
    plain, choice, _ = pattern.partition("[")
    loose = "".join({"*": ".*", "?": "."}.get(sign, _literal(sign)) for sign in plain) + (".*" if choice else "")
    found = shelf.alive(Query.regex_query(SCHEMAS[NAMES], "path", loose))
    if choice:  # Of letters. The files that fit up to there are looked at one by one.
        found = [number for number in found if fnmatch.fnmatchcase(key(shelf.file(number)["path"]), pattern)]
    return frozenset(found)


def _literal(sign: str) -> str:
    return "\\" + sign if sign in "\\.+*?()|[]{}^$#&-~" else sign


def _narrow(index: Words, query: tantivy.Query, chosen: Which) -> tantivy.Query:
    """Leave out what isn't asked for. What is left can hold more files than the chosen ones."""
    must = [query]
    if chosen.files is not None and len(chosen.files) <= _LISTED:
        must.append(index.any_of("file", sorted(chosen.files)))
    if chosen.types:
        must.append(index.any_of("type", list(chosen.types)))
    if chosen.after or chosen.before != 99_999_999:
        must.append(Query.range_query(index.schema, "day", tantivy.FieldType.Unsigned, max(1, chosen.after), chosen.before))
    if len(must) == 1:
        return query
    return Query.boolean_query([(Occur.Must, query), *((Occur.Must, Query.const_score_query(one, 0.0)) for one in must[1:])])


def _scored(index: Words, weights: dict[str, float]) -> tantivy.Query | None:
    """The index has its own weight for a word, which is next to nothing for a frequent one. The boost puts this one in its place."""
    terms = []
    for word, weight in weights.items():
        if number := index.searcher.doc_freq("words", word):
            own = math.log(1 + (index.whole - number + 0.5) / (number + 0.5))
            terms.append((Occur.Should, Query.boost_query(Query.term_query(index.schema, "words", word, "freq"), weight / own)))
    return Query.boolean_query(terms) if terms else None


def _weights(shelves: list[Snapshot], kind: str, asked: list[str]) -> dict[str, float]:
    """How much each word says among the files that are there, on all shelves that were named."""
    entries = sum(shelf.passages if kind == WORDS else shelf.files for shelf in shelves)
    return {word: math.log(1 + (entries + 1) / (sum(shelf.frequency(kind, word) for shelf in shelves) + 0.5)) for word in asked}


# The numbers of BM25, as in the word index.
_OFTEN, _LONG = 1.2, 0.75


def _fits(held: list[str], weights: dict[str, float], usual: float) -> float:
    """How well a passage with these words fits. ``usual``: the length of a passage on all named shelves."""
    counts = Counter(word for word in held if word in weights)
    longer = _OFTEN * (1 - _LONG + _LONG * len(held) / usual)
    return math.fsum(weights[word] * (1 + _OFTEN) * often / (often + longer) for word, often in sorted(counts.items()))


def candidates(shelves: list[Snapshot], chosen: list[Which], asked: list[str]) -> tuple[list[Candidate], dict[str, float]]:
    """The passages that share most with the question, and how much each of its words says.

    The index only picks them. It rounds the lengths and counts those of deleted files, so the score is worked out again here.
    """
    picked = _picked(shelves, chosen, WORDS, asked, int(_SPARE * POOL), int(_SPARE * _FILES))
    named = set(_by_name(shelves, chosen, asked))
    weights = _weights(shelves, WORDS, asked)
    usual = max(1.0, sum(shelf.all_words for shelf in shelves) / max(1, sum(shelf.passages for shelf in shelves)))
    facts: dict[tuple[int, int], dict[str, Any]] = {}
    found = []
    for place, row, number in dict.fromkeys([*picked, *sorted(named)]):
        if (place, number) not in facts:
            facts[place, number] = shelves[place].file(number)
        passage, text, first = shelves[place].around(row, number, _BEHIND)
        start, end = passage.start - first, passage.start - first + passage.letters
        held = index_words(text, start, end)
        fits = round(_fits(held, weights, usual), 6)
        found.append(Candidate(place, number, row, fits, facts[place, number], passage, text[start:end], held))
    found.sort(key=lambda one: -one.words)
    least = _least([(one.words, (one.shelf, one.number)) for one in found], POOL, _FILES)
    return [one for one in found if least is None or one.words >= least or (one.shelf, one.row, one.number) in named], weights


def _least(scores: list[tuple[float, tuple[int, int]]], most: int, files: int) -> float | None:
    """The score, from the best one down, at which there are so many entries from so many files."""
    seen = set()
    for count, (score, file) in enumerate(scores, 1):
        seen.add(file)
        if count >= most and len(seen) >= files:
            return score
    return None


def _picked(shelves: list[Snapshot], chosen: list[Which], kind: str, asked: list[str], most: int, files: int,
            states: tuple[str, ...] = ()) -> list[tuple[int, int, int]]:
    """The entries that the index puts first, at least so many from at least so many files, as shelf, row and file.

    Those that are as good as the last one come along. So it doesn't matter on how many shelves they are.
    """
    index = Words.joined([shelf.words if kind == WORDS else shelf.names for shelf in shelves])
    weights = _weights(shelves, kind, asked)
    wanted = None if any(one.files is None for one in chosen) else frozenset(number for one in chosen for number in one.files or ())
    if wanted is not None and not wanted:
        return []

    def query_on(one: Words) -> tantivy.Query | None:
        query = _scored(one, weights)
        if query is not None and states:
            query = Query.boolean_query([(Occur.Must, query), (Occur.Must, Query.const_score_query(one.any_of("state", list(states)), 0.0))])
        return query and _narrow(one, query, chosen[0]._replace(files=wanted))

    if query_on(index) is None:
        return []
    limit = 2 * most
    while True:
        hits = _hits(index, query_on, limit)
        at = [address for _, address in hits]
        numbers = index.searcher.fast_field_values("file", at)
        rows = index.searcher.fast_field_values("row", at) if kind == WORDS else numbers
        found = []
        for (score, address), row, number in zip(hits, rows, numbers, strict=True):
            place = index.shelf_of[address.segment_ord]
            if number not in shelves[place].gone and chosen[place].allows(number):
                found.append((round(score, 4), place, row, number))
        least = _least([(score, (place, number)) for score, place, _, number in found], most, files)
        if len(hits) < limit or least is not None and least > round(hits[-1][0], 4) or limit >= _MOST_HITS and len(found) >= most:
            return [(place, row, number) for score, place, row, number in found if least is None or score >= least]
        limit *= 2


@cache
def _searchers() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(processors(), thread_name_prefix="shelf-words")


def _hits(index: Words, query_on: Callable[[Words], tantivy.Query | None], limit: int) -> list[tuple[float, Any]]:
    """What the index puts first.

    A large index is searched in groups at the same time. Passages are a little longer or shorter in one group than in another, and
    that changes the scores a little. So the groups only name the files that can be among the best, and then the whole index looks
    at these files alone. That gives the same as if it had looked at all of them.
    """
    query = query_on(index)

    def best_of(group: Words) -> list[tuple[float, int, tuple[int, int]]]:
        if (its := query_on(group)) is None:
            return []
        hits = group.searcher.search(its, limit, count=False).hits
        at = [address for _, address in hits]
        files, rows = (group.searcher.fast_field_values(field, at) for field in ("file", "row"))
        return [(score, file, (group.shelf_of[address.segment_ord], row)) for (score, address), file, row in zip(hits, files, rows, strict=True)]

    if index.kind == WORDS and len(index.groups) > 1:
        found = list(_searchers().map(best_of, index.groups))
        scores = heapq.nlargest(limit, (score for group in found for score, *_ in group))
        least = scores[-1] * (1 - _LOOSE) if len(scores) == limit else 0
        likely = [one for group in found for place, one in enumerate(group) if one[0] >= least or place < 3]
        files = index.any_of("file", sorted({file for _, file, _ in likely}))
        hits = index.searcher.search(Query.boolean_query([(Occur.Must, query), (Occur.Must, Query.const_score_query(files, 0.0))]), limit, count=False).hits
        at = [address for _, address in hits]
        there = {(index.shelf_of[address.segment_ord], row): score for (score, address), row in zip(hits, index.searcher.fast_field_values("row", at), strict=True)}
        apart = [there[place] / score for score, _, place in likely if place in there]
        if not apart or max(apart) <= (1 + _LOOSE) * min(apart):
            return hits
    return index.searcher.search(query, limit, count=False).hits


def _by_name(shelves: list[Snapshot], chosen: list[Which], asked: list[str]) -> list[tuple[int, int, int]]:
    """The first passage of each file whose name and path share most with the question."""
    return [(place, shelves[place].file(number)["first_row"], number)
            for place, _, number in _picked(shelves, chosen, NAMES, asked, _BY_NAME, _BY_NAME, (READY, PART))]


def unread(shelves: list[Snapshot], chosen: list[Which], asked: list[str], states: tuple[str, ...], most: int) -> list[tuple[int, dict[str, Any]]]:
    """Files without text here whose names hold more than half of what the question says."""
    weights = _weights(shelves, NAMES, asked)
    found = []
    for place, _, number in _picked(shelves, chosen, NAMES, asked, most, most, states):
        facts = shelves[place].file(number)
        held = set(words(f"{facts['path']} {facts['title']}"))
        share = math.fsum(weight for word, weight in weights.items() if word in held)
        if 2 * share > math.fsum(weights.values()):
            found.append((-round(share, 6), upwards(facts["path"]), place, facts))
    found.sort(key=lambda one: one[:3])
    return [(place, facts) for *_, place, facts in found[:most]]


def rank(found: list[Candidate], asked: list[str]) -> list[Ranked]:
    """Best first, by the words.

    The weights were chosen on 100 questions over 2 TB of public files and tried on 100 others.
    """
    if not found:
        return []
    question = set(asked)
    best = max(one.words for one in found) or 1.0
    named: dict[tuple[int, int], float] = {}
    ranked = []
    for one in found:
        file = one.shelf, one.number
        if file not in named:
            title = set(words(f"{one.facts['title']} {one.facts['path'].rpartition('/')[2]}"))
            named[file] = len(title & question) / len(question)
        parts = {"words": one.words / best, "title": 0.5 * named[file],
                 "first_page": 0.15 * (one.passage.start < (one.facts["first_page"] or _FIRST_LETTERS)),
                 "near": 0.6 * _near(question, one.held)}
        ranked.append(Ranked(sum(parts.values()), parts, one))
    return sorted(ranked, key=_order)


def upwards(path: str) -> list[str]:
    """What is equally good comes in the order of the file names, then of the folders above them. So it doesn't matter in which folder a shelf begins."""
    return key(path).split("/")[::-1]


def _order(one: Ranked) -> tuple[Any, ...]:
    """The best score first, then as ``upwards`` says, so that it never changes."""
    return *_files_in_order(one), one.candidate.passage.start


def _files_in_order(one: Ranked) -> tuple[Any, ...]:
    """The same, but passages of one file that score the same stay as they were: the one that fits best is ahead."""
    return -round(one.score, 6), upwards(one.candidate.facts["path"]), one.candidate.shelf


def joined(shelves: list[Snapshot], by_words: list[Ranked], near: list[Any]) -> list[Ranked]:
    """The list by words and the one by meaning as one. A file gets a part from its place in each list, and both count the same.

    That is all they say, so no score of one kind has to be weighed against another kind. A file that is in both is shown with
    its passage by words. A file that is only close in meaning is shown with the passage that is closest.
    """
    parts: dict[tuple[int, int], dict[str, float]] = {}
    more: dict[tuple[int, int], dict[str, dict[str, float]]] = {}
    held: dict[tuple[int, int], Candidate] = {}
    shown: dict[tuple[int, int], tuple[int, int]] = {}  # The passage of each file.

    def add(kind: str, file: tuple[int, int], passage: tuple[int, int], files: set[tuple[int, int]], **known: float) -> None:
        first = file not in files
        files.add(file)
        for one in {passage, shown.setdefault(file, passage)} if first else {passage}:
            parts.setdefault(one, {})[kind] = 1 / (_FIRST + len(files))
            more.setdefault(one, {})[kind] = {"rank": len(files), **known}

    files: set[tuple[int, int]] = set()
    for ranked in by_words:
        one = ranked.candidate
        held[one.shelf, one.row] = one
        add("words", (one.shelf, one.number), (one.shelf, one.row), files)
    facts = {(one.shelf, one.number): one.facts for one in held.values()}
    for one in near:
        if (one.shelf, one.number) not in facts:
            facts[one.shelf, one.number] = shelves[one.shelf].file(one.number)
    files = set()
    for one in sorted(near, key=lambda one: (-one.alike, upwards(facts[one.shelf, one.number]["path"]), one.shelf, one.row)):
        file, place = (one.shelf, one.number), (one.shelf, one.row)
        if place not in held:
            held[place] = Candidate(one.shelf, one.number, one.row, 0.0, facts[file], *shelves[one.shelf].passage(one.row, one.number), [])
        if "meaning" not in parts.get(place, {}):
            add("meaning", file, place, files, similarity=one.alike)
    ranked = [Ranked(math.fsum(found.values()), found, held[place], more[place]) for place, found in parts.items()]
    return sorted(ranked, key=_files_in_order)


def reranked(found: list[Ranked], question: str, predict: Callable[[list[tuple[str, str]]], Any], most: int = RERANKED) -> list[Ranked]:
    """The best files, put in order by a second model that reads the question and the passage together. Its order is a third list."""
    first: dict[tuple[int, int], Ranked] = {}
    for one in found:
        if len(first) == most:
            break
        first.setdefault((one.candidate.shelf, one.candidate.number), one)
    # The scores change a little with the texts that are read at the same time, so these always come in the same order.
    texts = sorted({one.candidate.text for one in first.values()})
    scores = dict(zip(texts, (round(float(score), 3) for score in predict([(question, text) for text in texts])), strict=True))
    order = sorted(first.values(), key=lambda one: (-scores[one.candidate.text], *_files_in_order(one)))
    better = {}
    for place, one in enumerate(order, 1):
        parts = {**one.parts, "rerank": 1 / (_FIRST + place)}
        better[id(one)] = Ranked(math.fsum(parts.values()), parts, one.candidate,
                                 {**one.facts, "rerank": {"rank": place, "model_score": scores[one.candidate.text]}})
    return sorted((better.get(id(one), one) for one in found), key=_files_in_order)


def is_close(one: Ranked) -> bool:
    """Whether a passage without the words of the question is close enough in meaning to be shown. That is weak evidence at best."""
    if "rerank" in one.facts:
        return one.facts["rerank"]["model_score"] >= _FITTING
    return one.facts.get("meaning", {}).get("similarity", 0) >= _CLOSE


def _near(question: set[str], held: list[str]) -> float:
    """How many of the question's words stand within a few words of each other."""
    places = [(place, word) for place, word in enumerate(held) if word in question]
    best = 0
    for first, (start, _) in enumerate(places):
        together = set()
        for place, word in places[first:first + _WINDOW]:
            if place >= start + _WINDOW:
                break
            together.add(word)
        best = max(best, len(together))
    return max(0, best - 1) / max(1, len(question) - 1)


# Exact words


def holding(shelf: Snapshot, chosen: Which, asked: list[list[str]], *, inside: bool, most: int) -> tuple[list[tuple[int, int]], bool]:
    """The passages that hold all words of one of these lists, or have them around their end, by file and row. And whether these are all."""
    index = shelf.words
    if chosen.files is not None and not chosen.files or not asked:
        return [], True

    def all_in(field: str, way: list[str]) -> tantivy.Query:
        return Query.boolean_query([(Occur.Must, term) for term in _terms(index, field, way, inside)])

    query = _narrow(index, Query.boolean_query([(Occur.Should, all_in(field, way)) for way in asked for field in ("words", "edge")]), chosen)
    hits = index.searcher.search(query, most, count=False, order_by_field="row", order=tantivy.Order.Asc).hits
    at = [address for _, address in hits]
    files, rows = (index.searcher.fast_field_values(field, at) for field in ("file", "row"))
    return [(number, row) for number, row in zip(files, rows, strict=True) if number not in shelf.gone and chosen.allows(number)], len(hits) < most


def _terms(index: Words, field: str, asked: list[str], inside: bool) -> list[tantivy.Query]:
    if not inside:
        return [index.term(field, word) for word in dict.fromkeys(asked[:_WINDOW])]
    last = len(asked) - 1
    return [Query.regex_query(index.schema, field, (".*" if not place else "") + re.escape(word) + (".*" if place == last else ""))
            for place, word in enumerate(asked) if place in (0, last) or place < _WINDOW]
