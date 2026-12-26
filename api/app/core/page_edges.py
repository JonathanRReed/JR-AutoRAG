"""Set the lines at the top and bottom of PDF pages apart from the text.

A running head, a page number or a licence line in the middle of the text cuts sentences in two and fills passages
with words that say nothing about them. Such a line may also hold the date of a report or an order to the assistant.
So each goes into a list after the text, with its page and beside the lines it stood with. Only a line that is
nothing but the number of the page itself, such as "7" or "7 of 12" in a file of 12 pages, is left out.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from .pdf_pages import PdfPage

EDGE_LIST_TITLE = "Lines from the top and bottom of the pages"
# How far from the upper or lower end of the page such a line stands, as a share of its height.
_ZONE = 0.13
_MOST_LINES = 3
_IMPRINT_ROWS = 8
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
_LONG_FILE = 10  # In so many pages, two lines may be alike and at the same height by chance.
# Fewer pages say little about what comes back. There a line has to look like a head or a foot: small, or one of these.
_SMALL = 0.92
_IMPRINT = (
    r"\u00a9|\bcopyright\b|\ball rights reserved\b|\bissn\b|\bisbn\b|\bdoi\b"
    r"|\bdownloaded from\b|\bcreative commons\b|\b(?:publication|publishing) licen[cs]e\b"
)
_IMPRINT_RE = re.compile(_IMPRINT, re.IGNORECASE)
_WEB_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PUBLICATION_LINE_RE = re.compile(
    r"(?:printed (?:in|by)|published by|vol(?:ume)?\.? \d+|edition \d+)\b", re.IGNORECASE,
)
# These lines belong with what comes before or after them, whatever their type size.
_BODY_RE = re.compile(
    r"[$€£¥₹%]|\b(?:USD|GBP|EUR|CAD|AUD|CHF|price|fee|payment|pay|payable|total due|deadline|due|until|before"
    r"|expires?|disputes?|signature|signed|approved?|approval|return (?:mail|address)|consent|phone"
    r"|quantity|qty|number of|requested|shipping|dispatch|contact|address|invoice total)\b"
    r"|^\s*(?:sincerely|regards)\b", re.IGNORECASE,
)
_CAPTION_RE = re.compile(
    r"^\s*(?:notes?(?!\s+to\b)|fig(?:ure)?|caption|source|table)\b", re.IGNORECASE,
)
_HEAD_OR_FOOT_RE = re.compile(
    _IMPRINT + r"|https?://|\bwww\.|\b(?:vol(?:ume)?|issue)\.? ?\d|\bpp?\. ?\d|\bpage \d",
    re.IGNORECASE,
)
_AMOUNT_RE = re.compile(r"(?<![\d.])\d+[.,]\d\d(?!\d|\.\d)")
# A number that goes up by one with each of more pages than this is written once, with its first and its last value.
_LONG_RUN = 20
_SAME_HEIGHT = 0.01  # as a share of the page's height
_MARKED_RE = re.compile(r"\s*(?:#{1,6}\s|\||[-*+\u2022]\s|\d{1,3}[.)]\s)")
_NUMBER_RE = re.compile(r"(?<!\d)\d{1,5}(?!\d)")
# No other signs: "$7", "7%" and "+7" are values.
_AROUND_A_NUMBER = r"[\s|()\[\].\u2013\u2014-]*"
# "Side 2" is page 2 in Danish and Norwegian. In "Rooms on the East Side 2" it is part of a name.
_PAGE_WORD = r"\b(?:page|p\.|p[\u00e1a]g(?:ina|\.)?|seite|(?<![^\W\d_]\s)side|sida|sivu|strona)"
_OF = r"(?:of|/|de|von|sur|di|van|af|av|z)"
_PAGE_MARK_RE = re.compile(
    rf"{_AROUND_A_NUMBER}(?:{_PAGE_WORD}\s*)?(\d{{1,5}})(?:\s*{_OF}\s*(\d{{1,5}}))?{_AROUND_A_NUMBER}",
    re.IGNORECASE,
)
_HEAD_AND_NUMBER_RE = re.compile(r"\D+[^|]*\|\s*(\d{1,3})")
# A page with fewer letters may be an invoice or a short letter, whatever number stands on it.
_FULL_PAGE = 1000
_TITLE_LETTERS = 12
# Running heads stand beside every passage of the file in the search.
_LONGEST_LEAD = 200
_LINK_TARGET_RE = re.compile(r"\]\([^)\s]*\)")
_GROUP_RE = re.compile(r"Page(s?) \d[\d, -]*:")
_FEWEST_HEAD_LETTERS = 4
_RUN_NOTE = "The number goes up by one with each page, from the first to the last of these lines:"


def _bare(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def _letters(line: str) -> str:
    """The line without its numbers, so that "Report 2" and "Report 3" are the same running head."""
    return re.sub(r"\d+", "", _bare(line))


class EdgeLine(NamedTuple):
    text: str
    height: float  # how far down the page, as a share of it
    small: bool = False
    imprint: bool = False
    isolated: bool = False


_Matrix = tuple[float, float, float, float, float, float]


def _times(one: Any, two: Any) -> _Matrix:
    a, b, c, d, e, f = one
    g, h, i, j, k, m = two
    return a * g + b * i, a * h + b * j, c * g + d * i, c * h + d * j, e * g + f * i + k, e * h + f * j + m


class EdgeFinder:
    """Collects where pypdf finds each piece of text: `finder.read(page)` is `page.extract_text()`."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.pieces: list[tuple[float, float, float, str]] = []
        self.inside: list[_Matrix | None] = []  # The drawings (forms) we are in, and where each stands on the page.
        self.unsure = False
        try:
            box = page.cropbox
            self.bottom, self.height = float(box.bottom), float(box.height)
            self.upright = not (page.rotation or 0) % 360
        except Exception:  # A damaged page box. The text is read all the same.
            self.bottom, self.height, self.upright = 0.0, 0.0, False

    def read(self) -> str:
        try:
            return self.page.extract_text(
                visitor_text=self, visitor_operand_before=self._before, visitor_operand_after=self._after
            ) or ""
        except Exception:  # Something odd about the places must not cost the text.
            self.pieces, self.unsure = [], True
            return self.page.extract_text() or ""

    def _before(self, operator: Any, operands: Any, cm: Any, _tm: Any) -> None:
        if operator != b"Do":
            return
        # pypdf gives the places in a form as the form counts them, from its own corner.
        place: _Matrix | None = None
        try:
            if not self.inside:
                form = self.page["/Resources"]["/XObject"][operands[0]]
                matrix = [float(value) for value in form.get("/Matrix", (1, 0, 0, 1, 0, 0))]
                place = _times(matrix, [float(value) for value in cm])
        except Exception:
            place = None
        self.inside.append(place)

    def _after(self, operator: Any, _operands: Any, _cm: Any, _tm: Any) -> None:
        if operator == b"Do" and self.inside:
            self.inside.pop()

    def __call__(self, text: str, cm: Any, tm: Any, _font: Any, size: Any) -> None:
        if not text.strip() or len(self.pieces) > _MOST_PIECES:
            return
        place = _times(tm, cm)
        if self.inside:
            if self.inside[-1] is None:  # A form in a form. Without places for all of the text, no line is moved.
                self.unsure = True
                return
            place = _times(place, self.inside[-1])
        self.pieces.append((float(place[5]), float(place[4]), float(abs(place[3]) * size) or abs(float(size)), text))

    def lines(self) -> list[EdgeLine]:
        """The lines at the top and the bottom that free space sets apart from the text, and how far down each stands."""
        if self.unsure or not self.upright:
            return []
        return self.from_pieces(self.pieces, self.height, self.bottom)

    @classmethod
    def from_pieces(
        cls, pieces: list[tuple[float, float, float, str]], height: float, bottom: float = 0.0,
    ) -> list[EdgeLine]:
        """Each piece gives its baseline measured up the page, left edge, type size and text."""
        if height <= 0 or len(pieces) > _MOST_PIECES:
            return []
        rows: list[list[Any]] = []  # depth in points, size, start, end, pieces
        for y, x, size, text in sorted(pieces, key=lambda piece: (-piece[0], piece[1])):
            depth = height - (y - bottom)
            if not -0.02 < depth / height < 1.02:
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
        found: list[EdgeLine] = []
        for ordered in (rows, rows[::-1]):
            imprint = cls._imprint(ordered, body, height)
            if imprint:
                found.extend(imprint)
                continue
            # Free space across the whole page ends the head or the foot. In a form each label has space around it.
            apart, heights = 0, 1
            for place, (row, following) in enumerate(zip(ordered[:_MOST_ROWS], ordered[1:], strict=False), 1):
                distance = abs(following[0] - row[0])
                if distance > _FREE_SPACE_ACROSS * _LINE_DISTANCE * body:
                    apart = place
                heights += distance > 0.5 * body
                if heights > _MOST_LINES:
                    break
            ends = [row for row in ordered[:apart] if min(row[0], height - row[0]) <= _ZONE * height]
            labels = [" ".join(piece.strip() for _, piece in row[4]) for row in ends]
            if any(_BODY_RE.search(label) for label in labels):
                continue
            if any(_lone_number(label) for label in labels) and any(
                _looks_like_label(label) and not _HEAD_OR_FOOT_RE.search(label) and len(label.split()) <= 2 for label in labels
            ):
                continue
            for row in ends:
                if row[1] > _LARGEST * body or cls._in_table(row, ordered):
                    continue
                # Walk from this line towards the text, as far as lines follow each other closely.
                block, here = 1, row
                while block <= _MOST_LINES and (following := cls._next(here, ordered)) is not None:
                    if abs(following[0] - here[0]) > _FREE_SPACE * _LINE_DISTANCE * max(body, here[1]):
                        break
                    block, here = block + 1, following
                if block <= _MOST_LINES:
                    text = " ".join(text.strip() for _, text in sorted(row[4]))
                    if len(text) <= _LONGEST_LINE:
                        isolated = (row is ordered[0] and min(row[0], height - row[0]) >= body
                                    and abs(ordered[1][0] - row[0]) > 2 * body)
                        found.append(EdgeLine(text, row[0] / height, row[1] <= _SMALL * body, isolated=isolated))
        return found

    @classmethod
    def _imprint(cls, ordered: list[list[Any]], body: float, page_height: float) -> list[EdgeLine]:
        """A publisher's notice can run to several lines of small print above or below a wide gap."""
        lines: list[EdgeLine] = []
        marks: list[float] = []
        publication = False
        for row, following in zip(ordered[:_IMPRINT_ROWS], ordered[1:_IMPRINT_ROWS + 1], strict=False):
            if row[1] > body or sum(len(piece) for _, piece in row[4]) > _LONGEST_LINE:
                break
            height = row[0] / page_height
            text = " ".join(piece.strip() for _, piece in sorted(row[4]))
            if min(height, 1 - height) > _ZONE or len(text) > _LONGEST_LINE:
                break
            if _BODY_RE.search(text) or _AMOUNT_RE.search(text) or "__" in text:
                break
            if _IMPRINT_RE.match(text):
                publication = True
                marks.append(row[0])
            elif _WEB_RE.fullmatch(text):
                marks.append(row[0])
            elif not _PUBLICATION_LINE_RE.match(text):
                break
            lines.append(EdgeLine(text, height, row[1] <= _SMALL * body, imprint=True))
            if abs(following[0] - row[0]) > 2 * body:
                if (
                    len(lines) > _MOST_LINES
                    and sum(line.small for line in lines) > len(lines) / 2
                    and publication and abs(marks[-1] - marks[0]) > 0.5 * body
                    and not any(cls._in_table(item, ordered) for item in ordered[:len(lines)])
                ):
                    return lines
                break
        return []

    @staticmethod
    def _in_table(row: list[Any], ordered: list[list[Any]]) -> bool:
        """Whether the pieces beside this one stand over or under those of the next line, as in rows of a table."""
        level = [other for other in ordered[: 4 * _MOST_ROWS] if abs(other[0] - row[0]) < max(2.0, 0.35 * row[1])]
        beyond = [other for other in ordered[: 6 * _MOST_ROWS] if other not in level
                  and abs(other[0] - ordered[0][0]) > abs(row[0] - ordered[0][0])]
        if len(level) < 2 or not beyond:
            return False
        depth = min((other[0] for other in beyond), key=lambda depth: abs(depth - row[0]))
        following = [other for other in beyond if abs(other[0] - depth) < max(2.0, 0.35 * row[1])]
        near = 0.6 * row[1]
        return len(following) > 1 and any(
            sum(any(abs(one[side] - other[side]) <= near for other in following) for one in level) > 1 for side in (2, 3)
        )

    @staticmethod
    def _next(row: list[Any], ordered: list[list[Any]]) -> list[Any] | None:
        """The closest line towards the text that stands in the same column."""
        towards = 1 if ordered[-1][0] > ordered[0][0] else -1
        beyond = [other for other in ordered if (other[0] - row[0]) * towards > 1.0
                  and min(other[3], row[3]) - max(other[2], row[2]) > 0]
        return min(beyond, key=lambda other: abs(other[0] - row[0]), default=None)


def set_edges_apart(pages: list[PdfPage]) -> str:
    """Take the edge lines out of each page's text, and return them as a list to stand after the text.

    Free space on the page decides, and with three pages or more the line must stand there on another page too.
    Headings, rows of tables and list items stay where they are.
    """
    with_text = sum(bool(page.text.strip()) for page in pages)
    many = with_text >= _MANY_PAGES
    seen_on: dict[tuple[str, int], set[int]] = defaultdict(set)
    for page in pages:
        for line in page.edge_lines:
            seen_on[_kind(line.text, page.number), round(line.height / _SAME_HEIGHT)].add(page.number)

    cut_out = {page.number for page in pages if not many and _from_a_longer_document(page, len(pages))}

    all_letters = "" if many else "\n".join(_letters(page.text) for page in pages)

    def is_head_or_foot(page: PdfPage, line: EdgeLine) -> bool:
        kind, about = _kind(line.text, page.number), round(line.height / _SAME_HEIGHT)
        others = set().union(*(seen_on.get((kind, about + step), ()) for step in (-1, 0, 1))) - {page.number}
        if _BODY_RE.search(line.text) or _CAPTION_RE.match(line.text) or _AMOUNT_RE.search(line.text):
            return False
        if len(others) >= (1 if with_text < _LONG_FILE else 2):
            return True
        if many:
            return False
        if _lone_number(line.text):
            if _is_page_mark(line.text, page.number):
                return line.isolated
            # The number of a longer document stays in the list, beside its publication information.
            return page.number in cut_out and (line.isolated or any(
                abs(other.height - line.height) <= _SAME_HEIGHT and _HEAD_OR_FOOT_RE.search(other.text)
                for other in page.edge_lines
            ))
        # OCR boxes measure ink rather than type size. Small letters alone are not a reliable signal.
        if "tesseract" in page.engine.split(","):
            return bool(_HEAD_OR_FOOT_RE.search(line.text)) or _is_page_mark(line.text, page.number)
        # The title that stands right under it, once more.
        again = len(_letters(line.text)) >= _TITLE_LETTERS and all_letters.count(_letters(line.text)) > 1
        looks = line.small or again or page.number in cut_out
        return looks or bool(_HEAD_OR_FOOT_RE.search(line.text)) or _is_page_mark(line.text, page.number)

    moved: list[tuple[int, list[str]]] = []
    for page in pages:
        # A word joined across scan lines can leave half a note looking like a footer.
        # Tesseract supplies the lines themselves, so require a complete match after joining.
        scan = set(page.text.splitlines()) if page.edge_lines and "tesseract" in page.engine.split(",") else None
        edges = [line.text for line in page.edge_lines if not line.imprint
                 and (scan is None or line.text in scan) and _bare(line.text) and is_head_or_foot(page, line)]
        notices = [line for line in page.edge_lines if line.imprint] if not many else []
        if not edges and not notices:
            continue
        lines = page.text.split("\n")
        filled = [place for place, line in enumerate(lines) if _bare(line)]
        top, bottom = filled[:_LINES_AT_TOP], filled[_LINES_AT_TOP:][-_LINES_AT_BOTTOM:]
        if scan is not None:
            found = [[i for i in end if lines[i] in edges and not _MARKED_RE.match(lines[i])] for end in (top, bottom)]
        else:
            found = [_edges_among([(place, lines[place]) for place in top], edges),
                     _edges_among([(place, lines[place]) for place in reversed(bottom)], edges, at_bottom=True)]
        if notices:
            for end, places in enumerate((filled[:_IMPRINT_ROWS], filled[-_IMPRINT_ROWS:][::-1])):
                notice = [line.text for line in notices if (line.height > 0.5) == bool(end)]
                if notice and (scan is None or all(line in scan for line in notice)):
                    extra = _imprint_among(lines, places, notice).difference(found[1 - end])
                    found[end] = sorted(set(found[end]) | extra)
        # A reader can split a heading into several lines. A digit in it does not identify
        # an answer elsewhere on the page as a page number.
        for at in found:
            at[:] = [i for i in at if not _lone_number(lines[i])
                     or (lines[i].strip() in edges and i in (filled[0], filled[-1])
                         and (i == filled[0] or not _looks_like_label(lines[filled[-2]]) or filled[-2] in at))]
        taken = {place for at in found for place in at}
        if taken and len(taken) < len(filled):  # A page that holds nothing else keeps its lines.
            moved += [(page.number, [lines[place].strip() for place in at]) for at in found if at]
            page.as_read = page.text
            rest = "\n".join(line for place, line in enumerate(lines) if place not in taken)
            page.text = re.sub(r"\n{3,}", "\n\n", rest).strip("\n")
    # darkline leaves a head out where it comes back, and gives it on the first page only. The list says where it stood.
    listed: dict[str, set[int]] = defaultdict(set)
    for number, lines in moved:
        for line in lines:
            listed[_letters(line)].add(number)
    for page in pages:
        left_out = [line.text for line in page.edge_lines if (on := listed.get(_letters(line.text))) and page.number not in on
                    and len(_letters(line.text)) >= _FEWEST_HEAD_LETTERS and is_head_or_foot(page, line)]
        if left_out:
            text = _bare(page.text)
            moved += [(page.number, [line]) for line in left_out if _bare(line) not in text]
    return _listed(sorted(moved, key=lambda entry: entry[0]), len(pages))


def _from_a_longer_document(page: PdfPage, count: int) -> bool:
    """A full page that calls itself page 81, or page 1 of 4, in a file of one page."""
    if len(_bare(page.text)) < _FULL_PAGE:
        return False
    for line in page.edge_lines:
        if found := _PAGE_MARK_RE.fullmatch(line.text):
            if found[2]:
                if count < int(found[2]) >= int(found[1]) > 0:
                    return True
            elif count < int(found[1]) < 1000:
                return True
        elif (found := _HEAD_AND_NUMBER_RE.fullmatch(line.text)) and int(found[1]) > count:
            return True
    return False


def _kind(line: str, number: int) -> str:
    """What makes two edge lines the same: their letters, or for a bare number how far it is from that of the page."""
    if _AMOUNT_RE.search(line):  # "Total 317.50" on one page and "Total 334.50" on the next are two values.
        return re.sub(rf"(?<!\d){number}(?!\d)", "", line)
    if letters := _letters(line):
        return letters
    found = _NUMBER_RE.findall(line)
    return f"#{int(found[0]) - number}" if len(found) == 1 else line.strip()


def _lone_number(text: str) -> bool:
    return bool(re.fullmatch(rf"{_AROUND_A_NUMBER}\d{{1,5}}{_AROUND_A_NUMBER}", text.replace("*", "")))


def _looks_like_label(text: str) -> bool:
    """A short label or field name immediately above a number can make it a value."""
    label = text.strip()
    if len(label) > 80 and label.endswith((".", "!", "?")):
        return False
    return bool(_BODY_RE.search(label)) or label.endswith(":") or (
        len(label) <= 60 and label[-1:].isalpha() and len(label.split()) <= 6
    )


def _is_page_mark(line: str, number: int, count: int | None = None) -> bool:
    """"7", "- 7 -", "Page 7" or "7 of 12" on page 7. With a count, "7 of 12" only in a file of 12 pages."""
    found = _PAGE_MARK_RE.fullmatch(line.replace("*", ""))
    return bool(found) and int(found[1]) == number and (count is None or not found[2] or int(found[2]) == count)


def _imprint_among(lines: list[str], places: list[int], notice: list[str]) -> set[int]:
    """The reader may join the lines of a notice or read its columns down instead of across."""
    def words(text: str) -> Counter[str]:
        return Counter(word for part in _LINK_TARGET_RE.sub("]", text).split() if (word := _bare(part)))

    available = words(" ".join(notice))
    found: set[int] = set()
    for place in places:
        line = lines[place]
        if (len(line) > _IMPRINT_ROWS * _LONGEST_LINE or _MARKED_RE.match(line)
                or _BODY_RE.search(line) or _AMOUNT_RE.search(line) or _lone_number(line)):
            break
        here = words(line)
        if not here or not here <= available:
            break
        found.add(place)
        available -= here
    return found if not available else set()


def _edges_among(lines: list[tuple[int, str]], edges: list[str], at_bottom: bool = False) -> list[int]:
    """The places of the lines that are edge lines as a whole. The line nearest to the end of the page comes first.

    The reader may give two edge lines as one or one as two, but a few digits that also stand in an edge line are none.
    Each edge line is found once: the title right under a head that says the same stays. At the bottom there is no
    title, and lines that a reader left out were added there, so a foot may be given twice.
    """
    plain = [(place, line, _bare(_LINK_TARGET_RE.sub("]", line))) for place, line in lines
             if len(line) <= _LONGEST_LINE and not _MARKED_RE.match(line)]
    left = {at: bare for at, edge in enumerate(edges) if (bare := _bare(edge))}
    taken: set[int] = set()

    def take(places: Iterable[int], found: Iterable[int]) -> None:
        taken.update(places)
        for at in list(found):
            del left[at]

    for place, _, bare in plain:
        if (at := next((at for at, edge in left.items() if bare == edge), None)) is not None:
            take([place], [at])
    for place, _, bare in plain:  # Several edge lines side by side, or one with a mark beside it.
        if place in taken:
            continue
        rest, found = bare, []
        for at, edge in sorted(left.items(), key=lambda item: -len(item[1])):
            if edge in rest:
                rest, found = rest.replace(edge, "", 1), [*found, at]
        if found and (not rest or (rest.isdigit() and len(bare) > 4 and len(rest) <= 0.13 * len(bare))):
            take([place], found)
    for start in range(len(plain)):  # One edge line over several lines of the reader.
        for end in range(start + 2, min(len(plain), start + 4) + 1):
            part = sorted(plain[start:end])
            joined = "".join(bare for _, _, bare in part)
            at = next((at for at, edge in left.items() if joined == edge), None)
            if at is not None and not taken.intersection(place for place, _, _ in part):
                take([place for place, _, _ in part], [at])
    for place, line, bare in plain:  # The same words in another order.
        words = Counter(word for part in line.split() if (word := _bare(part)))
        if place in taken or words.total() < 2 or not _letters(line):
            continue
        there = {at: Counter(word for part in edges[at].split() if (word := _bare(part))) for at in left}
        used = [at for at, other in there.items() if words & other]
        known = words & sum((there[at] for at in used), Counter())
        if sum(len(word) * times for word, times in known.items()) >= 0.95 * len(bare):
            take([place], used)
    if at_bottom:
        by_length = sorted({bare for edge in edges if (bare := _bare(edge))}, key=len, reverse=True)
        for place, _, rest in plain:
            for edge in by_length:
                rest = rest.replace(edge, "", 1)
            if not rest:
                taken.add(place)
    return sorted(taken)


def _listed(moved: list[tuple[int, list[str]]], count: int) -> str:
    """The moved lines, those of one end of a page together, and each group once with all of its pages."""
    from .pdf_pages import page_ranges

    kept = [(number, [line for line in lines if not _is_page_mark(line, number, count)]) for number, lines in moved]
    runs: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for number, lines in kept:
        for line in lines:
            for found in _NUMBER_RE.finditer(line):
                around = line[: found.start()] + "\0" + line[found.end():]
                runs[around, int(found[0]) - number].append((number, line))
    long_runs = [run for run in runs.values() if len({number for number, _ in run}) > _LONG_RUN]
    # The first page keeps the line, so that the lines around it can be read as they stood.
    in_run = {entry for run in long_runs for entry in sorted(run)[1:]}
    groups: dict[tuple[str, ...], list[int]] = {}
    for number, lines in kept:
        if group := tuple(line for line in lines if (number, line) not in in_run):
            groups.setdefault(group, []).append(number)
    listed = [f"{_pages(page_ranges(on), on)}\n" + "\n".join(group) for group, on in groups.items()]
    for run in long_runs:
        on, (first, last) = [number for number, _ in run], (min(run)[1], max(run)[1])
        listed.append(f"{_pages(page_ranges(on), on)}\n{_RUN_NOTE}\n{first}\n{last}")
    return "\n\n".join([EDGE_LIST_TITLE, *listed]) if listed else ""


def list_of_edges(text: str, count: int) -> tuple[int, str]:
    """Where the list starts in the stored text of a file with so many pages, and the running heads of the whole file.

    Those stand on more than half of all pages, or of the left or the right ones: the heads of chapters, or of two
    documents in one file, say nothing about the whole. In a file of one page there is one, and it has to look like a name.
    """
    at = text.rfind(EDGE_LIST_TITLE) if count else -1
    title, *groups = text[at:].split("\n\n") if at >= 0 else [""]
    if title != EDGE_LIST_TITLE or not groups or not _GROUP_RE.match(groups[0].split("\n", 1)[0]):
        return len(text), ""
    page_mark = re.compile(rf"{_AROUND_A_NUMBER}{_PAGE_WORD}\s*\d{{1,5}}(?:\s*{_OF}\s*\d{{1,5}})?{_AROUND_A_NUMBER}"
                           rf"|{_AROUND_A_NUMBER}(?<!\d)\d{{1,5}}\s*{_OF}\s*{count}(?!\d){_AROUND_A_NUMBER}", re.IGNORECASE)
    heads: dict[str, tuple[int, list[str]]] = {}
    for group in groups:
        pages, *lines = group.split("\n")
        if not _GROUP_RE.fullmatch(pages):
            continue
        on = _page_bits(pages.lstrip("Pages ").rstrip(":"), count)
        for line in lines:
            if line == _RUN_NOTE or len(line) > _LONGEST_LINE:
                continue
            line = page_mark.sub(" ", line).strip(" |*")
            if not _HEAD_OR_FOOT_RE.search(line) and len(kind := _letters(line)) >= _FEWEST_HEAD_LETTERS:
                seen, same = heads.get(kind, (0, []))
                heads[kind] = seen | on, [*same, line] if len(same) < 9 else same

    def name(same: list[str]) -> str:
        # A number that changes from page to page is that of the page. "Guide to Office 365" keeps its own.
        changes = len({tuple(_NUMBER_RE.findall(line)) for line in same}) > 1
        return re.sub(r"^\d{1,3}[\s|]+|[\s|]+\d{1,3}$", "", same[0]) if changes else same[0]

    left_and_right = [sum(1 << page for page in range(first, count + 1, 2)) for first in (1, 2)] if count > 2 else []
    of_the_file: list[str] = []
    letters = 0
    for seen, same in heads.values():
        side = next((side.bit_count() for side in left_and_right if seen.bit_count() > 1 and seen & side == seen), count)
        if 2 * seen.bit_count() > side and (count > 1 or not (of_the_file or re.search(r"\d|[.!?]$", same[0]))):
            line = name(same)
            letters += len(line)
            if of_the_file and letters > _LONGEST_LEAD:
                break
            of_the_file.append(line)
    return at, "\n".join(of_the_file)


def _page_bits(ranges: str, count: int) -> int:
    """The pages in "2-4, 9" as bits, none above the last page. Anyone can write such a line into a document."""
    bits = 0
    for first, last in re.findall(r"(\d{1,9})(?:-(\d{1,9}))?(?!\d)", ranges):
        start, end = int(first), min(int(last or first), count)
        if 0 < start <= end:
            bits |= (1 << (end + 1)) - (1 << start)
    return bits


def _pages(ranges: str, on: list[int]) -> str:
    return f"Page{'s' if len(set(on)) > 1 else ''} {ranges}:"
