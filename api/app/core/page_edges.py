"""Set the lines at the top and bottom of PDF pages apart from the text.

A running head, a page number or a licence line in the middle of the text cuts sentences in two and
fills passages with words that say nothing about them. Such a line may also hold the date of a report, so none is
thrown away except a bare page number: each stands once, with its page, in a list at the end of the document.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import defaultdict
from itertools import count
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .pdf_pages import PdfPage

EDGE_LIST_TITLE = "Lines from the top and bottom of the pages"
# How far from the upper or lower end of the page such a line stands, as a share of its height.
_ZONE = 0.13
_MOST_LINES = 3
# The free space between it and the text, against the usual distance of two lines, which is this many times their size.
_FREE_SPACE = 1.5
_FREE_SPACE_ACROSS = 1.25
_LINE_DISTANCE = 1.2
# pypdf gives the start of a piece of text and not its end. Letters are about half as wide as high.
_LETTER_WIDTH = 0.5
# Pieces further apart than this many letter heights stand in different columns.
_COLUMN_GAP = 2.0
_MOST_ROWS = 12
# A larger line is a title.
_LARGEST = 1.25
_FEWEST_LINES = 6
# More pieces of text than this are a drawing or a trap, not a page to read.
_MOST_PIECES = 20_000
# Lines at an end of the page's text that are looked at. Lines a reader left out are added at the end.
_LINES_AT_TOP, _LINES_AT_BOTTOM = 5, 9
_LONGEST_LINE = 300
_MANY_PAGES = 3
_SAME_HEIGHT = 0.01  # as a share of the page's height
_MARKED_RE = re.compile(r"\s*(?:#{1,6}\s|\||[-*+\u2022]\s|\d{1,3}[.)]\s)")
_NUMBER_RE = re.compile(r"(?<!\d)\d{1,5}(?!\d)")
_LINK_TARGET_RE = re.compile(r"\]\([^)\s]*\)")


def _bare(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def _letters(line: str) -> str:
    """The line without its numbers, so that "Report 2" and "Report 3" are the same running head."""
    return re.sub(r"\d+", "", _bare(line))


class EdgeFinder:
    """Collects where pypdf finds each piece of text: `source.extract_text(visitor_text=finder)`."""

    def __init__(self, page: Any) -> None:
        self.pieces: list[tuple[float, float, float, str]] = []
        try:
            box = page.cropbox
            self.bottom, self.height = float(box.bottom), float(box.height)
            self.upright = not (page.rotation or 0) % 360
        except Exception:  # A damaged page box. The text is read all the same.
            self.bottom, self.height, self.upright = 0.0, 0.0, False

    def __call__(self, text: str, cm: Any, tm: Any, _font: Any, size: Any) -> None:
        if not text.strip() or len(self.pieces) > _MOST_PIECES:
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        scale = abs(tm[2] * cm[1] + tm[3] * cm[3])
        self.pieces.append((float(y), float(x), float(scale * size) or abs(float(size)), text))

    def lines(self) -> list[tuple[str, float]]:
        """The lines at the top and the bottom that free space sets apart from the text, and how far down each stands."""
        if not self.upright or self.height <= 0 or len(self.pieces) > _MOST_PIECES:
            return []
        rows: list[list[Any]] = []  # depth in points, size, start, end, pieces
        for y, x, size, text in sorted(self.pieces, key=lambda piece: (-piece[0], piece[1])):
            depth = self.height - (y - self.bottom)
            if not -0.02 < depth / self.height < 1.02:
                continue
            end = x + _LETTER_WIDTH * size * len(text.strip())
            near = next((row for row in rows[:-4:-1] if depth - row[0] < max(2.0, 0.35 * size)
                         and x - row[3] < _COLUMN_GAP * size and row[2] - end < _COLUMN_GAP * size), None)
            if near is None:
                rows.append([depth, size, x, end, [(x, text)]])
            else:
                near[1], near[2], near[3] = max(near[1], size), min(near[2], x), max(near[3], end)
                near[4].append((x, text))
        if len(rows) < _FEWEST_LINES:
            return []
        body = statistics.median(row[1] for row in rows for _ in range(1 + sum(len(text) for _, text in row[4]) // 10))
        found: list[tuple[str, float]] = []
        for ordered in (rows, rows[::-1]):
            # Free space across the whole page ends the head or the foot. In a form each label has space around it.
            apart, heights = 0, 1
            for place, (row, following) in enumerate(zip(ordered[:_MOST_ROWS], ordered[1:], strict=False), 1):
                distance = abs(following[0] - row[0])
                if distance > _FREE_SPACE_ACROSS * _LINE_DISTANCE * body:
                    apart = place
                heights += distance > 0.5 * body
                if heights > _MOST_LINES:
                    break
            ends = [row for row in ordered[:apart] if min(row[0], self.height - row[0]) <= _ZONE * self.height]
            for row in ends:
                if row[1] > _LARGEST * body:
                    continue
                # Walk from this line towards the text, as far as lines follow each other closely.
                block, here = 1, row
                while block <= _MOST_LINES and (following := self._next(here, ordered)) is not None:
                    if abs(following[0] - here[0]) > _FREE_SPACE * _LINE_DISTANCE * max(body, here[1]):
                        break
                    block, here = block + 1, following
                if block <= _MOST_LINES:
                    found.append((" ".join(text.strip() for _, text in sorted(row[4])), row[0] / self.height))
        return found

    @staticmethod
    def _next(row: list[Any], ordered: list[list[Any]]) -> list[Any] | None:
        """The closest line towards the text that stands in the same column."""
        towards = 1 if ordered[-1][0] > ordered[0][0] else -1
        beyond = [other for other in ordered if (other[0] - row[0]) * towards > 1.0
                  and min(other[3], row[3]) - max(other[2], row[2]) > 0]
        return min(beyond, key=lambda other: abs(other[0] - row[0]), default=None)


def set_edges_apart(pages: list[PdfPage]) -> None:
    """Move the edge lines out of each page's text, into a list below the last page.

    Only free space on the page itself decides. That a line comes back on every page does not: so does the
    first row of a long table. Headings, table rows and list items stay where they are.
    """
    from .darkline import _without_page_numbers
    from .pdf_pages import page_ranges

    # With enough pages, a line that is set apart but stands at this height on no other page may well be a title.
    many = sum(bool(page.text.strip()) for page in pages) >= _MANY_PAGES
    seen_on: dict[tuple[str, int], set[int]] = defaultdict(set)
    for page in pages:
        for line, height in page.edge_lines:
            seen_on[_letters(line), round(height / _SAME_HEIGHT)].add(page.number)

    def comes_back(page: PdfPage, line: str, height: float) -> bool:
        letters, about = _letters(line), round(height / _SAME_HEIGHT)
        return any(seen_on.get((letters, about + step), set()) - {page.number} for step in (-1, 0, 1))

    moved: dict[int, list[str]] = {}
    for page in pages:
        edges = [bare for line, height in page.edge_lines if (bare := _bare(line)) and len(line) <= _LONGEST_LINE
                 and (not many or comes_back(page, line, height))]
        if not edges:
            continue
        together = "".join(edges)
        lines = page.text.split("\n")
        filled = [place for place, line in enumerate(lines) if _bare(line)]
        taken = {
            place for place in (*filled[:_LINES_AT_TOP], *filled[-_LINES_AT_BOTTOM:])
            if len(lines[place]) <= _LONGEST_LINE and not _MARKED_RE.match(lines[place])
            and _is_edge(lines[place], edges, together)
        }
        if taken:
            moved[page.number] = [lines[place].strip() for place in sorted(taken)]
            rest = "\n".join(line for place, line in enumerate(lines) if place not in taken)
            page.text = re.sub(r"\n{3,}", "\n\n", rest).strip("\n")

    numbers = _without_page_numbers({number: "\n".join(lines) for number, lines in moved.items()})
    # A number that goes up with the page is its page number, also behind a year: "Report 2024 7", "Report 2024 8".
    going_up: dict[tuple[str, int, int], set[int]] = defaultdict(set)
    for number, lines in moved.items():
        for line in lines:
            for place, found in enumerate(_NUMBER_RE.finditer(line)):
                going_up[_letters(line), place, int(found[0]) - number].add(number)
    kept: dict[str, tuple[str, list[int]]] = {}
    for number, lines in moved.items():
        for line in lines:
            places, letters = count(), _letters(line)
            named = _NUMBER_RE.sub(lambda found, places=places, letters=letters, number=number: (
                " " if len(going_up.get((letters, next(places), int(found[0]) - number), ())) >= _MANY_PAGES else found[0]), line)
            if key := _bare(numbers.get((number, line), named)):
                kept.setdefault(key, (line, []))[1].append(number)
    if kept:
        last = next((page for page in reversed(pages) if page.text.strip()), pages[-1])
        listed = [f"Page{'s' if len(set(on)) > 1 else ''} {page_ranges(on)}: {line}" for line, on in kept.values()]
        last.text = "\n\n".join(filter(None, [last.text, EDGE_LIST_TITLE, "\n".join(listed)]))


def _is_edge(line: str, edges: list[str], together: str) -> bool:
    bare = _bare(_LINK_TARGET_RE.sub("]", line))
    if not bare:
        return False
    if any(bare in edge or (edge in bare and len(bare) <= 1.15 * len(edge)) for edge in edges):
        return True
    words = [word for part in line.split() if (word := _bare(part))]
    # The reader may give two edge lines as one, or their words in another order.
    return (
        len(words) > 1
        and len(bare) <= 1.1 * len(together)
        and sum(len(word) for word in words if word in together) >= 0.95 * len(bare)
    )
