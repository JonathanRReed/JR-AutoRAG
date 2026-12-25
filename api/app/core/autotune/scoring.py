"""Score search results against every passage that answers a question, not only the one it was written from."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from .job import Job
from .judge import Decider, rule_on
from .model import Passage
from .store import ExamStore, Gold, Question

# A question counts as "found" when what it needs is this near the top.
FOUND_WITHIN = 5


def covers(passage: Passage, gold: Gold) -> bool:
    """The passage holds at least half of the answering text, or is itself mostly made of it."""
    if passage.document_id != gold.document_id:
        return False
    for start, end in gold.spans:
        shared = min(passage.end, end) - max(passage.start, start)
        if shared > 0 and 2 * shared >= min(end - start, passage.end - passage.start):
            return True
    return False


def ranks(parts: Sequence[Sequence[Gold]], hits: Sequence[Passage]) -> list[int | None]:
    """For each part of the answer, the position of the first passage that holds it."""
    return [next((n for n, hit in enumerate(hits, 1) if any(covers(hit, g) for g in part)), None) for part in parts]


def score(question: Question, hits: Sequence[Passage]) -> float:
    """Reciprocal rank, averaged over the parts of the answer."""
    places = ranks(question.parts, hits)
    return sum(1 / n for n in places if n) / len(places) if places else 0.0


def found(question: Question, hits: Sequence[Passage]) -> bool:
    places = ranks(question.parts, hits)
    return bool(places) and all(n is not None and n <= FOUND_WITHIN for n in places)


async def pool(
    job: Job,
    store: ExamStore,
    questions: Iterable[Question],
    found_by_setup: Sequence[dict[str, list[Passage]]],
    decider: Decider,
    locate: Callable[[Gold], Gold],
) -> set[str]:
    """Judge what the setups found and keep every supporting passage as gold.

    Only passages ranked above a setup's first known gold are judged. Nothing
    below it can change that setup's score, so the rest would be wasted calls.
    All of them are judged, in an order that does not depend on which setup
    found them. ``locate`` finds a quote in the current text. The questions'
    ``gold`` lists are updated in place.

    Returns the facts with a passage the model gave no usable reply about.
    Their questions cannot be scored fairly for any setup.
    """
    undecided: set[str] = set()
    facts: dict[str, list[Question]] = {}
    for q in questions:
        # Two-passage answers are defined by their two quotes. One passage alone does not hold them.
        if q.answerable and q.style != "two_passage":
            facts.setdefault(q.fact_id, []).append(q)
    for number, (fact_id, siblings) in enumerate(facts.items()):
        job.step("Checking which passages answer each question", number, len(facts))
        gold = siblings[0].gold
        ruled_out = store.ruled_out(fact_id)
        waiting: dict[tuple[str, int, int], Passage] = {}
        for q in siblings:
            for hits in found_by_setup:
                for hit in hits.get(q.id, ()):
                    if any(covers(hit, g) for g in gold):
                        break
                    inside = any(d == hit.document_id and s <= hit.start and hit.end <= e for d, s, e in ruled_out)
                    if not inside:
                        waiting[hit.document_id, hit.start, hit.end] = hit
        if not waiting:
            continue
        passages = [waiting[place] for place in sorted(waiting)]
        asked = next((q for q in siblings if q.style != "keyword"), siblings[0])
        rulings = await rule_on(job, asked.text, asked.answer, passages, decider)
        new_gold, refused = [], []
        for passage, ruling in zip(passages, rulings, strict=True):
            if ruling is None:
                undecided.add(fact_id)
            elif ruling.supports and ruling.span is not None:
                new_gold.append(locate(Gold(0, passage.document_id, passage.text[slice(*ruling.span)], ruling.by)))
            else:
                refused.append((passage.document_id, passage.start, passage.end, ruling.by))
        with store.writing():
            store.add_gold(fact_id, new_gold)
            store.rule_out(fact_id, refused)
        for q in siblings:
            q.gold = [*gold, *new_gold]
    return undecided


def clusters(questions: Sequence[Question]) -> list[str]:
    """One label per question, shared by every question that leans on a common document."""
    parent: dict[str, str] = {}

    def root(name: str) -> str:
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def home(q: Question) -> list[str]:
        # Not every place an answer turned up: one common fact would tie the whole collection together.
        return sorted(q.written_from) or [q.fact_id]

    for q in questions:
        first, *others = home(q)
        for other in others:
            parent[root(other)] = root(first)
    return [root(home(q)[0]) for q in questions]
