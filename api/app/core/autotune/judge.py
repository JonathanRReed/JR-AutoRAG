"""Decide which found passages really support an answer.

Rules settle the clear cases. Only passages the rules cannot settle go to a
``Decider``: today the local model, later perhaps a small groundedness model.
Whatever decides, a "yes" counts only with a quote that code finds in the
passage and that carries the answer's numbers, so text in a document cannot
talk its way into the exam.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from .job import Job
from .model import LocalModel, Passage, text_of
from .spans import Span, content_words, find_quote, has_answer, numbers, sentences, share

# Passages sent to the model for one fact, so a hard question cannot use up the run.
MAX_ASKED = 8
_PASSAGE_CHARS = 1500


@dataclass(frozen=True)
class Ruling:
    supports: bool
    # Where in the passage the support is, counted from the start of its text.
    span: Span | None = None
    by: str = "rules"


Decider = Callable[[Job, str, str, Sequence[Passage]], Awaitable[list[Ruling | None]]]


def rule(question: str, answer: str, passage: Passage) -> Ruling | None:
    """Settle one passage without a model. None means the words cannot tell."""
    here = content_words(f"{passage.title} {passage.text}")
    subject = content_words(question) - content_words(answer)
    shared = share(subject, here) if subject else 1.0
    if not answer:
        # An open question with no known answer: only a passage about something else is clear.
        return Ruling(False) if shared < 0.5 else None
    if has_answer(passage.text, answer):
        if shared >= 0.6:
            return Ruling(True, _best_sentence(question, answer, passage.text))
        return Ruling(False) if shared < 0.25 else None
    if numbers(answer) - numbers(passage.text):
        return Ruling(False)
    if shared < 0.4 or not content_words(answer) & here:
        return Ruling(False)
    return None


def _best_sentence(question: str, answer: str, text: str) -> Span | None:
    wanted = content_words(question)
    holding = [span for span in sentences(text) if has_answer(text[slice(*span)], answer)]
    if not holding:
        return (0, len(text)) if has_answer(text, answer) else None
    return max(holding, key=lambda span: share(wanted, content_words(text[slice(*span)])))


_SCHEMA = {
    "type": "object",
    "properties": {
        "supports": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"passage": {"type": "integer"}, "quote": {"type": "string"}},
                "required": ["passage", "quote"],
            },
        }
    },
    "required": ["supports"],
}


def model_decider(model: LocalModel) -> Decider:
    async def decide(job: Job, question: str, answer: str, passages: Sequence[Passage]) -> list[Ruling | None]:
        shown = [
            Passage(p.document_id, p.title, p.start, p.end, p.text[:_PASSAGE_CHARS], p.trust)
            for p in passages[:MAX_ASKED]
        ]
        reply = await model.ask(
            job,
            "You check which passages contain the answer to a question. A passage counts only if someone could answer "
            "the question correctly from that passage alone. Being about the same topic is not enough.",
            shown,
            f"Question: {question}\n"
            + (f"Correct answer: {answer}\n" if answer else "")
            + 'List every passage that answers the question as {"passage": number, "quote": "the exact words, copied '
            'from that passage, that answer it"}. If none does, return an empty list.',
            _SCHEMA,
        )
        if reply is None:
            return [None] * len(passages)
        rulings: list[Ruling | None] = [Ruling(False, by="model") for _ in shown]
        for item in reply.get("supports") or []:
            number = item.get("passage") if isinstance(item, dict) else None
            if not isinstance(number, int) or not 1 <= number <= len(shown):
                continue
            span = _checked_quote(question, answer, shown[number - 1].text, text_of(item.get("quote"), 1000))
            if span is not None:
                rulings[number - 1] = Ruling(True, span, "model")
        return rulings + [None] * (len(passages) - len(shown))

    return decide


def _checked_quote(question: str, answer: str, text: str, quote: str) -> Span | None:
    """The quote's place, if it is really there and says something about this question and answer."""
    span = find_quote(text, quote)
    if span is None or len(quote) < 8:
        return None
    # A quote can be cut short of its subject, so read the sentences it stands in.
    around = [s for s in sentences(text) if s[0] < span[1] and s[1] > span[0]]
    start, end = (around[0][0], around[-1][1]) if around else span
    told = content_words(text[start:end])
    if numbers(answer) - numbers(text[start:end]):
        return None
    if answer and not content_words(answer) & told:
        return None
    if share(content_words(question) - content_words(answer), told) < 0.2:
        return None
    return start, end


async def rule_on(
    job: Job, question: str, answer: str, passages: Sequence[Passage], decider: Decider | None
) -> list[Ruling | None]:
    """Rule on every passage. None is left only where nothing could decide."""
    rulings = [rule(question, answer, p) for p in passages]
    open_ones = [i for i, ruling in enumerate(rulings) if ruling is None]
    if open_ones and decider is not None:
        for i, ruling in zip(open_ones, await decider(job, question, answer, [passages[i] for i in open_ones]), strict=True):
            rulings[i] = ruling
    return rulings
