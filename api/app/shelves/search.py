"""Search one or many shelves at once. What a shelf that is not asked holds has no influence on any score."""

from __future__ import annotations

import fnmatch
import math
import re
from typing import Any, NamedTuple

import tantivy

from ..core.words import words
from .reading import PART, READY, Passage
from .store import NAMES, SCHEMAS, Snapshot, Words, key

POOL = 200  # So many passages are put in order.
_FILES = 100  # From so many files, when there are as many.
_MOST_HITS = 3200
_BY_NAME = 50  # Files whose names fit are looked at as well.
_WINDOW = 12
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
    words: float  # The score of the word index. 0 when only the name of the file fits.
    facts: dict[str, Any]
    passage: Passage
    text: str


class Ranked(NamedTuple):
    score: float
    parts: dict[str, float]
    candidate: Candidate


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


def _weights(indexes: list[Words], asked: list[str]) -> tuple[dict[str, float], list[dict[str, int]]]:
    """How much each word says in all these indexes together, and how often it stands in each."""
    held = [{word: index.searcher.doc_freq("words", word) for word in asked} for index in indexes]
    entries = sum(index.entries for index in indexes)
    return {word: math.log(1 + (entries + 1) / (sum(one[word] for one in held) + 0.5)) for word in asked}, held


def _scored(index: Words, weights: dict[str, float], held: dict[str, int]) -> tantivy.Query | None:
    """The index weighs a word by its own entries alone. The boost makes that the weight over all indexes."""
    entries = index.searcher.num_docs
    terms = []
    for word, weight in weights.items():
        if number := held[word]:
            entries = max(entries, number)
            own = math.log(1 + (entries - number + 0.5) / (number + 0.5))
            terms.append((Occur.Should, Query.boost_query(Query.term_query(index.schema, "words", word, "freq"), weight / own)))
    return Query.boolean_query(terms) if terms else None


def candidates(shelves: list[Snapshot], chosen: list[Which], asked: list[str]) -> tuple[list[Candidate], dict[str, float]]:
    """The passages that share most with the question, and how much each of its words says."""
    weights, held = _weights([shelf.words for shelf in shelves], asked)
    hits: list[tuple[float, int, int, int]] = []
    for place, (shelf, one, counts) in enumerate(zip(shelves, chosen, held, strict=True)):
        if (one.files is None or one.files) and (query := _scored(shelf.words, weights, counts)) is not None:
            hits += [(-round(score, 6), place, row, number) for score, row, number in _best(shelf, _narrow(shelf.words, query, one), one)]
    hits.sort()
    kept, files = [], set()
    for hit in hits:
        if len(kept) >= POOL and len(files) >= _FILES:
            break
        kept.append(hit)
        files.add((hit[1], hit[3]))
    seen = {(place, row) for _, place, row, _ in kept}
    for place, row, number in _by_name(shelves, chosen, asked):
        if (place, row) not in seen:
            kept.append((0.0, place, row, number))
    facts: dict[tuple[int, int], dict[str, Any]] = {}
    found = []
    for score, place, row, number in kept:
        if (place, number) not in facts:
            facts[place, number] = shelves[place].file(number)
        found.append(Candidate(place, number, row, -score, facts[place, number], *shelves[place].passage(row, number)))
    return found, weights


def _best(shelf: Snapshot, query: tantivy.Query, chosen: Which) -> list[tuple[float, int, int]]:
    limit = 2 * POOL
    while True:
        hits = shelf.words.searcher.search(query, limit, count=False).hits
        at = [address for _, address in hits]
        files = shelf.words.searcher.fast_field_values("file", at)
        rows = shelf.words.searcher.fast_field_values("row", at)
        found = [(score, row, number) for (score, _), row, number in zip(hits, rows, files, strict=True)
                 if number not in shelf.gone and chosen.allows(number)]
        enough = len(found) >= POOL and (len({number for *_, number in found}) >= _FILES or limit >= _MOST_HITS)
        if enough or len(hits) < limit:
            return found
        limit *= 2


def _by_name(shelves: list[Snapshot], chosen: list[Which], asked: list[str]) -> list[tuple[int, int, int]]:
    """The first passage of each file whose name and path share most with the question."""
    found = []
    for place, score, number in _names(shelves, chosen, asked, (READY, PART), _BY_NAME):
        found.append((place, shelves[place].file(number)["first_row"], number))
    return found


def _names(shelves: list[Snapshot], chosen: list[Which], asked: list[str], states: tuple[str, ...], most: int) -> list[tuple[int, float, int]]:
    weights, held = _weights([shelf.names for shelf in shelves], asked)
    hits = []
    for place, (shelf, one, counts) in enumerate(zip(shelves, chosen, held, strict=True)):
        if (query := _scored(shelf.names, weights, counts)) is None or one.files is not None and not one.files:
            continue
        query = Query.boolean_query([(Occur.Must, _narrow(shelf.names, query, one)),
                                     (Occur.Must, Query.const_score_query(shelf.names.any_of("state", list(states)), 0.0))])
        hits += [(-round(score, 6), place, number) for score, number in shelf.names.rows(query, most + len(shelf.gone), "file")
                 if number not in shelf.gone and one.allows(number)]
    return [(place, -score, number) for score, place, number in sorted(hits)[:most]]


def unread(shelves: list[Snapshot], chosen: list[Which], asked: list[str], states: tuple[str, ...], most: int) -> list[tuple[int, dict[str, Any]]]:
    """Files without text here whose names hold more than half of what the question says."""
    weights, _ = _weights([shelf.names for shelf in shelves], asked)
    found = []
    for place, _, number in _names(shelves, chosen, asked, states, most):
        facts = shelves[place].file(number)
        held = set(words(f"{facts['path']} {facts['title']}"))
        if 2 * sum(weight for word, weight in weights.items() if word in held) > sum(weights.values()):
            found.append((place, facts))
    return found


def rank(found: list[Candidate], asked: list[str]) -> list[Ranked]:
    """Best first. This is the place for a comparison by meaning and for a second model: each adds a part to the score.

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
                 "near": 0.6 * _near(question, words(one.text))}
        ranked.append(Ranked(sum(parts.values()), parts, one))
    ranked.sort(key=lambda one: (-round(one.score, 6), one.candidate.shelf, key(one.candidate.facts["path"]), one.candidate.passage.start))
    return ranked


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


def holding(shelf: Snapshot, chosen: Which, asked: list[str], *, inside: bool, most: int) -> tuple[list[tuple[int, int]], bool]:
    """The passages that hold all these words, or have them around their end, by file and row. And whether these are all."""
    index = shelf.words
    if chosen.files is not None and not chosen.files or not asked:
        return [], True

    def all_in(field: str) -> tantivy.Query:
        return Query.boolean_query([(Occur.Must, term) for term in _terms(index, field, asked, inside)])

    query = _narrow(index, Query.boolean_query([(Occur.Should, all_in("words")), (Occur.Should, all_in("edge"))]), chosen)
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
