"""Choose which passages the model reads.

Whole passages only. They fill one token budget from the best ranked down, and
what does not fit is left out and named, so the trace can say so.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .gatherer import EvidenceChunk

CHARS_PER_TOKEN = 4  # A rough rate for English. Counted in bytes, it also holds for other scripts.

_COMMON = frozenset(
    "about after also and any are been before both but can could did does each for from had has have how into "
    "its many may more most much not of our say says shall should some such tell than that the their them then "
    "there these they this those through under use used using was were what when where which while who whom whose "
    "why will with would you your".split()
)
_CARRIES_MEANING = re.compile(r"\d|^(?:not|no|never|without|except|unless|cannot)$|n't$")


def stem(word: str) -> str:
    """A rough English word stem, so that "requests" and "requested" count as one word."""
    return re.sub(r"(?:ing|ed|es|s|e)$", "", word) if len(word) > 4 else word


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.casefold())


def question_coverage(question: str, chunks: Iterable[EvidenceChunk]) -> tuple[float, list[str]]:
    """Share of the question's own words that the passages contain, and the words they do not."""
    wanted = {stem(word): word for word in _words(question) if len(word) > 2 and word not in _COMMON}
    if not wanted:
        return 1.0, []
    found = {stem(word) for chunk in chunks for word in _words(f"{chunk.title} {chunk.snippet}")}
    missing = [word for key, word in wanted.items() if key not in found]
    return 1 - len(missing) / len(wanted), missing


def _repeats(chunk: EvidenceChunk, kept: Iterable[EvidenceChunk]) -> bool:
    """True when a passage already kept says the same.

    A different number, or a "not" on one side only, makes two passages differ
    however alike the rest is.
    """
    text = " ".join(_words(chunk.snippet))
    words = set(text.split())
    for other in kept:
        other_text = " ".join(_words(other.snippet))
        if text in other_text:
            return True
        different = words ^ set(other_text.split())
        if len(different) <= 0.1 * len(words) and not any(_CARRIES_MEANING.search(word) for word in different):
            return True
    return False


def pack_evidence(
    chunks: list[EvidenceChunk], budget_tokens: int
) -> tuple[list[EvidenceChunk], list[EvidenceChunk], list[EvidenceChunk]]:
    """Return (kept, repeated, left out).

    ``chunks`` come best first, verified sources before the rest. The best
    passage is always kept, even when it is larger than the budget. The kept
    ones are put in reading order: documents by their best passage, passages by
    their place in the document. Verified sources stay first.
    """
    kept: list[EvidenceChunk] = []
    repeated: list[EvidenceChunk] = []
    left_out: list[EvidenceChunk] = []
    room = budget_tokens * CHARS_PER_TOKEN
    for chunk in chunks:
        size = len(chunk.snippet.encode())
        if _repeats(chunk, kept):
            repeated.append(chunk)
        elif left_out or (kept and size > room):
            left_out.append(chunk)
        else:
            kept.append(chunk)
            room -= size
    first_seen: dict[tuple[bool, str], int] = {}
    for position, chunk in enumerate(kept):
        first_seen.setdefault((chunk.trust_level != "verified", chunk.doc_id or chunk.id), position)
    kept.sort(key=lambda chunk: (
        chunk.trust_level != "verified",
        first_seen[(chunk.trust_level != "verified", chunk.doc_id or chunk.id)],
        chunk.start_char or 0,
    ))
    return kept, repeated, left_out
