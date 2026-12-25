"""The lines that versions before December 2026 wrote into a stored text, in front of each piece of it.

They are found by how they were made: the same title every time, and a summary that begins with the first words right
below it. Whatever does not fit is the user's own text and stays.
"""

from __future__ import annotations

import re
from itertools import islice
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .documents import Document

# Set on every text stored since uploads are no longer cut before they are stored.
STORED_AS_READ = "stored_as_read"

_AT_A_PIECE = r"(?:\A|(?<=\n\n))"
# Up to 0.3.2 headings in capitals that follow each other were taken for one, line ends and all.
_SECTION_AND_CONTEXT = r"\n(?:Section: (?P<section>[A-Z][A-Z\s]*|[^\n]*)\n)?Context: "
_FIRST = re.compile(r"Document: (?P<title>[^\n]*)" + _SECTION_AND_CONTEXT)
_DATE_AND_AUTHOR = r" \[Date: [^\]\n]*\](?: \[Author: [^\n]*\])?\n"
# A summary holds at most 100 letters of the text, so no more lines "---" than this.
_MOST_RULES = 30
_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"
_KEY_TOPICS = re.compile(f"{_NAME}(?:, {_NAME}){{0,2}}")
_RULE = re.compile(r"\n---(?=\n)")


class AddedLines(NamedTuple):
    start: int
    end: int
    title: str
    section: str


def added_lines(doc: Document) -> list[AddedLines]:
    """Where the added lines stand, in order. They begin at the start of the text, or there are none."""
    text = doc.text
    if STORED_AS_READ in doc.metadata:
        return []
    if plain := re.match(re.escape(f"[Document: {doc.title}]") + _DATE_AND_AUTHOR, text):
        return [AddedLines(*match.span(), doc.title, "")
                for match in re.finditer(_AT_A_PIECE + re.escape(plain.group()), text)]
    if not (first := _FIRST.match(text)):
        return []
    title = first["title"]
    heads = list(re.finditer(f"{_AT_A_PIECE}Document: {re.escape(title)}{_SECTION_AND_CONTEXT}", text))
    found: list[AddedLines] = []
    for head, limit in zip(heads, [head.start() for head in heads[1:]] + [len(text)], strict=True):
        # The summary may hold a line "---" of the document itself, so the first one need not be the added one.
        for line in islice(_RULE.finditer(text, head.end(), limit), _MOST_RULES):
            below = line.end() + 1
            summary = text[head.end():line.start()]
            if _is_summary(summary, text[below:min(limit, below + len(summary) + 1000)]):
                found.append(AddedLines(head.start(), below, title, " ".join((head["section"] or "").split())))
                break
        if not found:
            return []
    return found


def _is_summary(summary: str, piece: str) -> bool:
    """True when ``summary`` was made from ``piece``: its first sentence, cut off when it was over 100 letters."""
    piece = piece.strip()
    before, _, topics = summary.rpartition(". Key topics: ")
    for said in (before if _KEY_TOPICS.fullmatch(topics) else "", summary):
        if said and piece.startswith(said) and piece[len(said):].lstrip()[:1] in ("", ".", "!", "?"):
            return True
        words = said.removesuffix("...")
        if len(words) < len(said) and piece.startswith(words) and (len(words) >= 97 or words == piece):
            return True
    return False
