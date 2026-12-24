"""Write exam questions from the user's documents, and keep only the ones that hold up.

The model proposes. Code decides: the quote must be in the passage word for
word, the answer must be in the quote, and the question must make sense on its
own. Then the model has to answer the question from the quote alone.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ..directive_detector import detect_assistant_directives
from ..prompt_guard import ThreatLevel, get_prompt_guard
from ..question_drafts import draft_questions
from .job import Job
from .model import LocalModel, Passage, text_of
from .spans import (
    Originals,
    asks,
    content_words,
    find_quote,
    has_answer,
    numbers,
    passages,
    same_answer,
    same_question,
    share,
    stands_alone,
)
from .store import Gold, Question

NOT_FOUND = "NOT FOUND"
MAX_PER_DOCUMENT = 10


@dataclass(frozen=True)
class Source:
    """One document the exam may use."""

    id: str
    title: str
    text: str
    digest: str
    trust: str


@dataclass
class Draft:
    """What one passage gave: the questions kept, a question it cannot answer, and why the rest went."""

    questions: list[Question]
    missing: str = ""
    dropped: str = ""


def _gives_orders(text: str) -> bool:
    """Text written to steer a model, by the same two checks documents go through."""
    return detect_assistant_directives(text).detected or get_prompt_guard().get_threat_level(text) in (
        ThreatLevel.HIGH, ThreatLevel.CRITICAL)


def sample_passages(
    sources: Sequence[Source], wanted: int, seed: int, taken: Iterable[tuple[str, int, int]], private: Callable[[str], bool]
) -> list[tuple[str, int, int]]:
    """Pick passages evenly across documents, skipping near-copies and passages with personal data."""
    rng = random.Random(seed)
    used: dict[str, list[tuple[int, int]]] = {}
    for document_id, start, end in taken:
        used.setdefault(document_id, []).append((start, end))
    whole = Originals()
    originals = [s for s in sources if whole.add(s.text)]
    cap = min(MAX_PER_DOCUMENT, max(1, -(-2 * wanted // max(1, len(originals)))))
    piles: list[tuple[Source, list[tuple[int, int]]]] = []
    for source in originals:
        have = used.get(source.id, [])
        free = [p for p in passages(source.text) if not any(p[0] < e and p[1] > s for s, e in have)]
        rng.shuffle(free)
        if len(have) < cap and free:
            piles.append((source, free[: 3 * (cap - len(have))]))
    rng.shuffle(piles)
    chosen: list[tuple[str, int, int]] = []
    pieces = Originals()
    counts = {source.id: len(used.get(source.id, [])) for source, _ in piles}
    # One passage from each document per round, so a long file cannot crowd out short ones.
    while piles and len(chosen) < wanted:
        for source, free in list(piles):
            while free:
                start, end = free.pop()
                text = source.text[start:end]
                if private(text) or _gives_orders(text) or not pieces.add(text):
                    continue
                chosen.append((source.id, start, end))
                counts[source.id] += 1
                break
            if not free or counts[source.id] >= cap:
                piles.remove((source, free))
            if len(chosen) >= wanted:
                break
    return chosen


_WRITE_SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in ("quote", "answer", "natural", "reworded", "keyword", "missing")},
    "required": ["quote", "answer", "natural", "reworded", "keyword", "missing"],
}

_WRITE_TASK = (
    "You write test questions for a document search tool. The people who will answer have never seen the passage, so "
    "every question must name what it is about. Never write 'the passage', 'the document', 'the study' or 'this'."
)

_WRITE_REQUEST = """Pick one specific fact from the passage and reply with:
- "quote": one or two full sentences copied word for word from the passage that state the fact and name its subject
- "answer": the shortest correct answer, copied word for word from the quote (a name, number, date or short phrase)
- "natural": a question a curious person would type, 6 to 14 words
- "reworded": the same question in different words, avoiding the passage's own phrasing
- "keyword": the same question as a search box entry, 3 to 7 words, no question mark
- "missing": a sensible question about the same subject that the passage does not answer

Do not put the answer in any question."""


async def write(job: Job, model: LocalModel, source: Source, place: tuple[str, int, int]) -> Draft:
    """Two calls: one to write, one to check."""
    _, start, end = place
    text = source.text[start:end]
    passage = Passage(source.id, source.title, start, end, text, source.trust)
    reply = await model.ask(job, _WRITE_TASK, [passage], _WRITE_REQUEST, _WRITE_SCHEMA)
    if reply is None:
        return Draft([], dropped="The model did not reply in the right form.")
    missing = text_of(reply.get("missing"), 200)
    # A line lifted from the passage is something the passage says, not something it leaves open.
    if not asks(missing) or not stands_alone(missing) or _gives_orders(missing) or find_quote(text, missing):
        missing = ""
    answer = text_of(reply.get("answer"), 160)
    span = find_quote(text, text_of(reply.get("quote"), 700))
    if span is None:
        return Draft([], missing, "The quote is not in the document.")
    quote = text[slice(*span)]
    if not answer or not has_answer(quote, answer):
        return Draft([], missing, "The answer is not in the quote.")
    gold = Gold(0, source.id, source.digest, start + span[0], start + span[1], quote)
    questions, why = _kept_wordings(reply, ("natural", "reworded", "keyword"), answer, quote)
    if questions:
        questions, why = await _round_trip(job, model, source, quote, answer, questions)
    if not questions:
        return Draft([], missing, why)
    fact_id = uuid.uuid4().hex
    return Draft([
        Question(
            text=wording, style=style, answer=answer, fact_id=fact_id, split="", gold=[gold],
            overlap=round(share(content_words(wording), content_words(quote)), 3),
            origin_document_id=source.id, writer=model.name,
        )
        for style, wording in questions
    ], missing)


def _kept_wordings(
    reply: dict[str, Any], styles: Sequence[str], answer: str, quote: str
) -> tuple[list[tuple[str, str]], str]:
    kept: list[tuple[str, str]] = []
    why = "No usable question."
    for style in styles:
        wording = text_of(reply.get(style), 200)
        if not wording:
            continue
        if _gives_orders(wording) or (style != "keyword" and not asks(wording)):
            why = "The question reads like an instruction."
        elif not stands_alone(wording):
            why = "The question makes no sense without the passage."
        elif has_answer(wording, answer):
            why = "The question gives its own answer away."
        elif share(content_words(wording), content_words(quote)) < 0.2 and style != "reworded":
            why = "The question is not about the quote."
        elif style == "keyword" and len(wording.split()) > 9:
            why = "The keyword version is a full sentence."
        elif any(wording.casefold() == other.casefold() for _, other in kept):
            why = "No usable question."
        else:
            kept.append((style, wording))
    return kept, why


async def _round_trip(
    job: Job, model: LocalModel, source: Source, quote: str, answer: str, questions: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], str]:
    """Answer each question from the quote alone and keep the ones that come back right."""
    given = await answers_from(
        job, model, [Passage(source.id, source.title, 0, 0, quote, source.trust)], [w for _, w in questions]
    )
    kept = [q for q, reply in zip(questions, given, strict=True) if same_answer(answer, reply)]
    return kept, "The quote alone does not answer the question."


async def answers_from(job: Job, model: LocalModel, passages: Sequence[Passage], questions: Sequence[str]) -> list[str]:
    """Answer short questions from these passages only. An empty string means the model found no answer."""
    schema = {
        "type": "object",
        "properties": {"answers": {"type": "array", "items": {"type": "string"}}},
        "required": ["answers"],
    }
    listed = "\n".join(f"{n}. {q}" for n, q in enumerate(questions, 1))
    reply = await model.ask(
        job,
        "You answer questions using only the passages you are given. Never use what you know from elsewhere. "
        f"If the passages do not contain the answer, the answer is {NOT_FOUND}.",
        passages,
        f"Questions:\n{listed}\n\nGive one short answer per question, in order, in the list \"answers\". "
        f"Use {NOT_FOUND} when the passages do not say.",
        schema,
        max_tokens=60 + 60 * len(questions),
    )
    given = reply.get("answers") if reply else None
    answers = [text_of(a) for a in given] if isinstance(given, list) else []
    answers = ["" if refused(a) else a for a in answers[: len(questions)]]
    return answers + [""] * (len(questions) - len(answers))


def refused(answer: str) -> bool:
    plain = answer.casefold().strip(" .\"'")
    return not plain or "not found" in plain or plain in {"unknown", "n/a", "none", "not stated", "not specified"}


# --- questions that need two passages ---

_PAIR_SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in ("question", "answer", "quote_1", "quote_2")},
    "required": ["question", "answer", "quote_1", "quote_2"],
}


def linked_pairs(facts: Sequence[Question], sources: dict[str, Source]) -> list[tuple[Question, Question, str]]:
    """Facts whose quotes share a name that is rare in the collection, rarest first."""
    holders: dict[str, list[Question]] = {}
    for fact in facts:
        quote = fact.gold[0].quote
        for name in {w.strip(".,;:()'\"") for w in quote.split()[1:] if w[:1].isupper() and len(w) > 3}:
            holders.setdefault(name, []).append(fact)
    pairs, used = [], set()
    for name, held in sorted(holders.items(), key=lambda item: (len(item[1]), item[0])):
        if not 2 <= len(held) <= 4:
            continue
        a, b = held[0], held[1]
        if a.split != b.split or a.gold[0].start == b.gold[0].start or {a.fact_id, b.fact_id} & used:
            continue
        if a.gold[0].document_id not in sources or b.gold[0].document_id not in sources:
            continue
        used |= {a.fact_id, b.fact_id}
        pairs.append((a, b, name))
    return pairs


async def write_pair(
    job: Job, model: LocalModel, a: Question, b: Question, link: str, sources: dict[str, Source]
) -> Question | None:
    """A question that needs both quotes. Kept only if both together answer it and neither does alone."""
    golds = [a.gold[0], b.gold[0]]
    shown = [
        Passage(g.document_id, sources[g.document_id].title, g.start, g.end, g.quote, sources[g.document_id].trust)
        for g in golds
    ]
    reply = await model.ask(
        job, _WRITE_TASK, shown,
        f"Both passages mention {link}. Write one question that can only be answered by combining a fact from passage 1 "
        "with a fact from passage 2. Do not name the connecting fact in the question. The answer must be a short phrase "
        "copied word for word from one of the passages. In quote_1 and quote_2 copy the words used from each passage.",
        _PAIR_SCHEMA,
    )
    if reply is None:
        return None
    wording, answer = text_of(reply.get("question"), 250), text_of(reply.get("answer"), 160)
    if (
        not wording or not answer or not asks(wording) or not stands_alone(wording) or has_answer(wording, answer)
        or _gives_orders(wording)
        or not any(has_answer(g.quote, answer) for g in golds)
        or any(find_quote(g.quote, text_of(reply.get(key), 700)) is None
               for g, key in zip(golds, ("quote_1", "quote_2"), strict=True))
    ):
        return None
    if not same_answer(answer, (await answers_from(job, model, shown, [wording]))[0]):
        return None
    holder = next(p for p in shown if has_answer(p.text, answer))
    if same_answer(answer, (await answers_from(job, model, [holder], [wording]))[0]):
        return None
    return Question(
        text=wording, style="two_passage", answer=answer, fact_id=uuid.uuid4().hex, split=a.split,
        gold=[Gold(i, g.document_id, g.content_sha256, g.start, g.end, g.quote) for i, g in enumerate(golds)],
        overlap=round(share(content_words(wording), content_words(" ".join(g.quote for g in golds))), 3),
        origin_document_id=a.origin_document_id, writer=model.name,
    )


# --- without a model ---

def pattern_questions(store: Any, sources: dict[str, Source], limit: int) -> list[Question]:
    """The old sentence patterns. They copy the document's own words, which flatters keyword search."""
    questions = []
    for draft in draft_questions(store, lambda text: text, limit):
        source = sources.get(draft["document_id"])
        span = find_quote(source.text, draft["reference"]) if source else None
        if source is None or span is None or not stands_alone(draft["question"]):
            continue
        quote = source.text[slice(*span)]
        questions.append(Question(
            text=draft["question"], style="natural", answer=quote, fact_id=uuid.uuid4().hex, split="",
            gold=[Gold(0, source.id, source.digest, *span, quote)],
            overlap=round(share(content_words(draft["question"]), content_words(quote)), 3),
            origin_document_id=source.id, writer="patterns",
        ))
    return questions


def not_repeated(new: Iterable[Question], existing: Iterable[Question]) -> list[Question]:
    """Drop questions that repeat one about another fact with the same numbers in it."""
    known = [(q.fact_id, q.text) for q in existing]
    kept = []
    for q in new:
        if any(f != q.fact_id and numbers(t) == numbers(q.text) and same_question(t, q.text) for f, t in known):
            continue
        known.append((q.fact_id, q.text))
        kept.append(q)
    return kept
