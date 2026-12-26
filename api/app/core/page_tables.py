"""Tables on a PDF page, read from where its words stand.

darkline finds most tables, but joins columns that stand close together ("3.9k 217"), gives a cell that wraps over
three lines three rows, and misses tables without lines around them. The free space between the words says better
where the columns are. Only the order of the words and the table marks change: a page on which a letter would come or
go stays as it was.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, NamedTuple

# Sizes are shares of the letter height, so that small print and large print follow the same rules.
_WORD_SPACE = 0.38
_COLUMN_SPACE = 0.9
_NARROWEST_STRIP = 0.45
# So many of the rows beside a strip may write across it: a long first cell, or a heading over two columns.
_MAY_CROSS = 0.3
_ONE_COLUMN = 3.0
_FAR_APART = 2.2  # rows, against the usual distance on the page
_NEXT_ROW = 1.18  # a new row of the table, against the distance of two lines in one cell
_FARTHEST = 4.0
_MOST_SINGLE_ROWS = 5
_NARROWEST_TEXT = 7  # letters. Text that wraps stands in a column at least so wide.
_RUNNING_TEXT = 24  # letters in a cell
_MOSTLY_TEXT = 0.7  # of the letters stand in such cells: columns of a page and not of a table
# More than this on one page is a drawing or a trap.
_MOST_WORDS, _MOST_ROWS, _MOST_PARTS = 5_000, 400, 24

_LEADER_RE = re.compile(r"(?:[.\u2026_\u00b7\u2022] ?){8}")
_MARKDOWN_MARK_RE = re.compile(r"^ *(?:#{1,6} |[-*+] (?=\D)|\|(?: *:?-{3,}:? *\|)+ *$)|[\\*_`|\u2022]", re.MULTILINE)
_ONE_DASH = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
_LINK_TARGET_RE = re.compile(r"\]\([^)\s]*\)")

Cells = list[str]


class Word(NamedTuple):
    left: float
    top: float
    right: float
    bottom: float
    text: str


class TableArea(NamedTuple):
    """A table as darkline reports it. `ruled`: read from drawn lines, which know the cells better than we do."""

    left: float
    top: float
    right: float
    bottom: float
    ruled: bool


@dataclass(slots=True)
class _Row:
    words: list[Word]
    middle: float
    height: float
    pieces: list[tuple[float, float]] = field(default_factory=list)


def _bare(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


# What may stand beside the amount at the end of a row of totals.
_UNIT_RE = re.compile(r"[A-Z]{3}|[^\w\s]{1,3}|(?i:euros?|dollars?|pounds?|francs?|kr|z\u0142|per ?cent|hours?|hrs|days?|pcs|units?|points?"
                      r"|[mkcµ]?[mgl]|[mk]?wh|tons?|tonnes?)\.?")


def _is_number(cell: str) -> bool:
    """"1,250.00", "$ 5", "3.9k" or "12 (4)"."""
    cell = cell[:-1] if cell[-1:] in ("k", "K", "m", "M") else cell
    return any(ch.isdigit() for ch in cell) and not any(ch.isascii() and ch.isalpha() for ch in cell)


def _with_signs(text: str) -> Counter[str]:
    """The words as they are, without marks of Markdown. "-5", "5%" and "5" are three different words."""
    return Counter(_MARKDOWN_MARK_RE.sub("", unicodedata.normalize("NFKC", text)).translate(_ONE_DASH).split())


def _letters_and_signs(text: str) -> Counter[str]:
    return Counter("".join(_with_signs(text).elements()))


def _block_letters(lines: Sequence[str]) -> str:
    return _bare(_LINK_TARGET_RE.sub("]", "\n".join(lines)))


def _letter_height(words: Sequence[Word]) -> float:
    return max(0.1, statistics.median(w.bottom - w.top for w in words) * 0.8)


def _rows(words: Sequence[Word], size: float, space: float = _WORD_SPACE) -> list[_Row]:
    """Words at one height are a row, and words with only a word space between them one piece of it."""
    rows: list[_Row] = []
    for word in sorted(words, key=lambda w: w.top + w.bottom):
        middle, height = (word.top + word.bottom) / 2, word.bottom - word.top
        if rows and middle - rows[-1].middle <= 0.4 * min(height, rows[-1].height):
            row = rows[-1]
            row.words.append(word)
            row.middle += (middle - row.middle) / len(row.words)
        else:
            rows.append(_Row([word], middle, height))
    for row in rows:
        row.words.sort(key=lambda w: w.left)
    _set_pieces(rows, size, space)
    return rows


def _set_pieces(rows: Sequence[_Row], size: float, space: float) -> None:
    for row in rows:
        row.pieces = []
        for word in row.words:
            if row.pieces and word.left - row.pieces[-1][1] < space * size:
                row.pieces[-1] = (row.pieces[-1][0], max(row.pieces[-1][1], word.right))
            else:
                row.pieces.append((word.left, word.right))


def _strips(rows: Sequence[_Row], size: float) -> list[tuple[float, float]]:
    """The upright strips between the columns: hardly a row writes across, against the columns on both sides."""
    ends = sorted(end for row in rows for a, b in row.pieces for end in ((a, 1), (b, -1)))
    profile: list[tuple[float, float, int]] = []
    over, last = 0, None
    for x, step in ends:
        if last is not None and x > last:
            if profile and profile[-1][2] == over:
                profile[-1] = (profile[-1][0], x, over)
            else:
                profile.append((last, x, over))
        over += step
        last = x
    found: list[tuple[float, float]] = []
    for crossing in range(int(_MAY_CROSS * len(rows)) + 1):
        i = 0
        while i < len(profile):
            if profile[i][2] > crossing:
                i += 1
                continue
            j = i
            while j < len(profile) and profile[j][2] <= crossing:
                j += 1
            left, right = profile[i][0], profile[j - 1][1]
            if i and j < len(profile) and right - left >= _NARROWEST_STRIP * size and not any(
                a < right and b > left for a, b in found
            ):
                before = max((b for _, b in found if b <= left), default=float("-inf"))
                after = min((a for a, _ in found if a >= right), default=float("inf"))
                beside = min(
                    max(rows_there for _, end, rows_there in profile[:i] if end > before),
                    max(rows_there for start, _, rows_there in profile[j:] if start < after),
                )
                if beside * _MAY_CROSS >= crossing:
                    found.append((left, right))
            i = j
    return sorted(found)


def _crossing(rows: Sequence[_Row], strips: Sequence[tuple[float, float]], size: float) -> float:
    """The share of rows with a piece that writes across a whole strip."""
    slack = 0.1 * size
    return sum(
        any(a < left - slack and b > right + slack for a, b in row.pieces for left, right in strips) for row in rows
    ) / len(rows)


def _cut(piece: list[Word], strips: Sequence[tuple[float, float]], size: float) -> list[list[Word]]:
    """Two cells with only a word space between them: the second starts where its column does, or is a number.

    A sentence that runs on over several columns does neither, and stays whole. Column titles, one word each, are cut.
    """
    spans = 1 + sum(piece[0].right <= right and piece[-1].left >= left for left, right in strips)
    for k in range(1, len(piece)):
        word, following = piece[k - 1], piece[k]
        if following.left - word.right <= 0.12 * size:
            continue
        for left, right in strips:
            if word.right > right + 0.15 * size or following.left < left - 0.15 * size:
                continue
            starts_column = abs(following.left - right) <= 0.35 * size
            if starts_column or len(piece) == spans or _is_number(" ".join(w.text for w in piece[k:])):
                return [piece[:k], *_cut(piece[k:], strips, size)]
    return [piece]


def _cells(row: _Row, strips: Sequence[tuple[float, float]], size: float) -> Cells:
    middles = [(left + right) / 2 for left, right in strips]
    edges = [float("-inf"), *middles, float("inf")]
    pieces: list[list[Word]] = []
    for word in row.words:
        if pieces and word.left - pieces[-1][-1].right < _WORD_SPACE * size:
            pieces[-1].append(word)
        else:
            pieces.append([word])
    parts = [part for piece in pieces for part in _cut(piece, strips, size)]
    cells: list[list[str]] = [[] for _ in range(len(strips) + 1)]
    for part in parts:
        left, right = part[0].left, part[-1].right
        column = max(range(len(cells)), key=lambda k: min(right, edges[k + 1]) - max(left, edges[k]))
        cells[column].extend(word.text for word in part)
    return [" ".join(cell) for cell in cells]


def _table_cells(
    band: Sequence[_Row], strips: list[tuple[float, float]], size: float
) -> tuple[list[Cells], list[tuple[float, float]]]:
    """The cells row by row. Two columns close together of which each row fills only one are one column.

    The figures beside the bars of a chart stand like that.
    """
    table = [_cells(row, strips, size) for row in band]
    for k in reversed(range(len(strips))):
        near = strips[k][1] - strips[k][0] < _ONE_COLUMN * size
        # A column without a word is only a place where many cells of the next one happen to end.
        near = near or not any(cells[k] for cells in table) or not any(cells[k + 1] for cells in table)
        if len(strips) > 1 and near and not any(cells[k] and cells[k + 1] for cells in table):
            table = [[*cells[:k], cells[k] or cells[k + 1], *cells[k + 2 :]] for cells in table]
            strips = [*strips[:k], *strips[k + 1 :]]
    return table, strips


def _wraps(groups: Sequence[Sequence[Cells]], k: int) -> bool | None:
    """Whether the lower lines of the groups go on with the cell above in this column, and are no values of their own.

    Text that wraps stands in a column of some width, begins its lines in small letters, mostly, and does so because
    the next word had no room. A value such as "noon" also stands in the first line of other groups. None when the
    column has one line in each group: a short cell, perhaps in the middle of its row.
    """
    pairs: list[tuple[str, str]] = []
    tops = set()
    for group in groups:
        filled = [at for at, cells in enumerate(group) if cells[k]]
        if filled and filled[-1] - filled[0] >= len(filled):
            return False
        if filled:
            tops.add(group[filled[0]][k])
        pairs += [(group[at][k], group[at + 1][k]) for at in filled[:-1]]
    if not pairs:
        return None
    widest = max(len(cells[k]) for group in groups for cells in group)
    goes_on = [below[0].islower() or below[0] == "(" for _, below in pairs]
    no_room = [len(above) + 1 + len(below.split(" ", 1)[0]) > widest for above, below in pairs]
    return (
        widest >= _NARROWEST_TEXT
        and 2 * sum(goes_on) >= len(pairs)
        and 2 * sum(no_room) >= len(pairs)
        and 4 * sum(below in tops for _, below in pairs) <= len(pairs)
    )


def _join_wrapped(table: list[Cells], middles: Sequence[float]) -> list[Cells]:
    """One row for a cell that wraps: when the lines stand at two clear distances, the short one is within a cell."""
    gaps = [b - a for a, b in zip(middles, middles[1:], strict=False)]
    if len(gaps) < 3:
        return table
    near = _NEXT_ROW * statistics.median(sorted(gaps)[: max(1, len(gaps) // 3)])
    if sum(gap > near for gap in gaps) < 2 or sum(gap <= near for gap in gaps) < 2:
        return table
    groups = [[table[0]]]
    for gap, cells in zip(gaps, table[1:], strict=True):
        if gap > near:
            groups.append([cells])
        else:
            groups[-1].append(cells)
    columns = range(len(table[0]))
    # Numbers under each other are rows of their own, and so are lines of which none leaves a cell empty.
    if any(sum(_is_number(cells[k]) for cells in group) > 1 for group in groups for k in columns):
        return table
    # A line without a first cell that leaves most of the others empty too is the rest of the line above.
    if not all(group[0][0] and not cells[0] and 2 * sum(map(bool, cells)) <= len(cells) for group in groups for cells in group[1:]):
        wraps = {_wraps(groups, k) for k in columns}
        if False in wraps or True not in wraps:
            return table
    return [[" ".join(cells[k] for cells in group if cells[k]) for k in columns] for group in groups]


def _is_running_text(cells: Sequence[str]) -> bool:
    full = [cell for cell in cells if cell]
    return (
        len(full) >= 3
        and len(full) >= 0.6 * len(cells)
        and statistics.median(len(cell) for cell in full) >= _RUNNING_TEXT
        and sum(_is_number(cell) for cell in full) <= 0.1 * len(full)
    )


def _markdown(table: Sequence[Cells]) -> list[str]:
    lines = ["| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |" for cells in table]
    return [lines[0], "|" + " --- |" * len(table[0]), *lines[1:]]


def _bands(rows: list[_Row], size: float) -> list[list[_Row]]:
    """Rows that belong to one table. A wide space does not end it while the rows after it stand in the same columns."""
    if len(rows) < 3:
        return [rows]
    gaps = [b.middle - a.middle for a, b in zip(rows, rows[1:], strict=False)]
    wide = _FAR_APART * max(statistics.median(gaps), size)
    parts = [[rows[0]]]
    for gap, row in zip(gaps, rows[1:], strict=True):
        if gap > wide:
            parts.append([row])
        else:
            parts[-1].append(row)
    if len(parts) > _MOST_PARTS:
        return [rows]
    bands = [parts[0]]
    for part in parts[1:]:
        both = bands[-1] + part
        strips = _strips(both, size)
        alone = max(len(_strips(rows, size)) for rows in (bands[-1], part))
        if strips and len(strips) >= alone and max(_crossing(r, strips, size) for r in (bands[-1], part)) <= 0.5:
            bands[-1] = both
        else:
            bands.append(part)
    return bands


def _lines_of(words: Sequence[Word], size: float) -> list[str]:
    return [" ".join(word.text for word in row.words) for row in _rows(words, size)]


def _read_area(words: Sequence[Word], columns: int) -> list[str] | None:
    """The lines for an area in which darkline sees a table with so many columns, or None when its reading is as good."""
    size = _letter_height(words)
    lines: list[str] = []
    better = False
    bands = _bands(_rows(words, size), size)
    for band in bands:
        strips = _strips(band, size) if len(band) > 1 else []
        lines.append("")
        if not strips:
            lines += [" ".join(word.text for word in row.words) for row in band]
            continue
        table, strips = _table_cells(band, strips, size)
        running = sum(_is_running_text(column) for column in zip(*table, strict=True))
        if len(strips) == 1 and running == 2 and len(bands) > 1:
            # Two columns of a page, not of a table.
            better = True
            lines += [" ".join(cells[k] for cells in table if cells[k]) for k in range(2)]
        elif running > 1:
            return None
        else:
            joined = _join_wrapped(table, [row.middle for row in band])
            better = better or len(joined[0]) > columns or (len(joined) < len(table) and len(joined[0]) == columns)
            lines += _markdown(joined)
    return lines[1:] if better else None


def find_tables(words: Sequence[Word], size: float | None = None, depth: int = 0) -> list[tuple[list[Cells], list[Word]]]:
    """Tables in the words of a page, each with its words: three or more rows of short pieces that stand in columns."""
    if len(words) < 6 or depth > 4:
        return []
    size = size or _letter_height(words)
    rows = _rows(words, size, _COLUMN_SPACE)
    found: list[tuple[list[Cells], list[Word]]] = []
    i = 0
    while i < len(rows):
        if len(rows[i].pieces) < 2:
            i += 1
            continue
        left, right = rows[i].pieces[0][0], rows[i].pieces[-1][1]
        j, single = i + 1, 0
        while j < len(rows) and rows[j].middle - rows[j - 1].middle <= _FARTHEST * size:
            pieces = rows[j].pieces
            if len(pieces) < 2:
                # A short single piece may be the rest of a cell. A long one is a sentence between two tables.
                single += 1 if pieces[0][1] - pieces[0][0] < 0.45 * (right - left) else _MOST_SINGLE_ROWS + 1
                if single > _MOST_SINGLE_ROWS:
                    break
            else:
                single = 0
            left, right = min(left, pieces[0][0]), max(right, pieces[-1][1])
            j += 1
        band = rows[i:j]
        while len(band[-1].pieces) < 2:
            band.pop()
        if sum(len(row.pieces) >= 2 for row in band) >= 3:
            found += _table_in(band, rows[max(0, i - 1):i] + rows[j:j + 1], size, depth)
        i = j
    return found


def _column_goes_on(
    column: int, strips: Sequence[tuple[float, float]], band: list[_Row], around: list[_Row], size: float
) -> bool:
    """Whether the text of the first or last column goes on above or below the rows: a column of the page."""
    left = strips[-1][1] if column else min(row.pieces[0][0] for row in band)
    right = max(row.pieces[-1][1] for row in band) if column else strips[0][0]
    return any(
        a >= left - size and b <= right + size and b - a >= 0.7 * (right - left) for row in around for a, b in row.pieces
    )


def _is_sentence(row: _Row, pieces: Sequence[tuple[float, float]], strips: Sequence[tuple[float, float]]) -> bool:
    """Whether a row writes across half of the spaces between the columns, and across more than one.

    A row of totals may do that too. Half of its words are numbers, or one stands by itself at the end, maybe with "EUR".
    """
    across = sum(any(a < left and b > right for a, b in pieces) for left, right in strips)
    if across <= 1 or 2 * across < len(strips):
        return False
    numbers = [_is_number(word.text) for word in row.words]
    at_the_end = [(word.text, is_number) for word, is_number in zip(row.words, numbers, strict=True) if word.left >= pieces[-1][0]]
    amount = any(is_number for _, is_number in at_the_end) and all(is_number or _UNIT_RE.fullmatch(text) for text, is_number in at_the_end)
    return not (2 * sum(numbers) >= len(numbers) or (len(pieces) > 1 and amount))


def _table_in(band: list[_Row], around: list[_Row], size: float, depth: int) -> list[tuple[list[Cells], list[Word]]]:
    long_pieces = [row.pieces for row in band]
    _set_pieces(band, size, _WORD_SPACE)
    strips = _strips(band, size)
    if len(band) > 3 and _is_sentence(band[-1], long_pieces[-1], strips):
        # A note under the table, with a wide space somewhere in it. The table ends above it.
        for row, pieces in zip(band, long_pieces, strict=True):
            row.pieces = pieces
        while len(band) > 3 and (len(band[-1].pieces) < 2 or _is_sentence(band[-1], band[-1].pieces, strips)):
            around, band = [*around, band[-1]], band[:-1]
        return _table_in(band, around, size, depth)
    words = [word for row in band for word in row.words]
    if sum(bool(_LEADER_RE.search(" ".join(w.text for w in row.words))) for row in band) >= 3:
        return []  # A table of contents. Its lines are read well as lines.
    if not any(b - a >= _COLUMN_SPACE * size for a, b in strips) or _crossing(band, strips, size) > 0.35:
        return []
    table, strips = _table_cells(band, strips, size)
    columns = list(zip(*table, strict=True))
    text = [k for k, column in enumerate(columns) if _is_running_text(column)]
    beside = [k for k in {0, len(strips)} & set(text) if _column_goes_on(k, strips, band, around, size)]
    if text and (len(columns) == 2 or len(text) > 1 or beside):
        # Running text beside something else. Each side of the page is looked at by itself.
        middle = sum(strips[min((beside or text)[0], len(strips) - 1)]) / 2
        sides = [w for w in words if w.left < middle], [w for w in words if w.left >= middle]
        return [t for side in sides if len(side) < len(words) for t in find_tables(side, size, depth + 1)]
    numbers = sum(_is_number(cell) for cells in table for cell in cells)
    filled = sum(bool(cell) for cells in table for cell in cells) / (len(table) * len(columns))
    long_cells = [[len(cell) for cell in column if len(cell) >= _RUNNING_TEXT] for column in columns]
    letters = sum(len(cell) for cells in table for cell in cells)
    if sum(len(column) >= 3 for column in long_cells) > 1 and sum(map(sum, long_cells)) > _MOSTLY_TEXT * letters:
        return []
    marks = sum(len(cells[0]) <= 2 and not cells[0].isalnum() and bool(cells[0]) for cells in table)
    is_list = marks > 0.5 * len(table)
    if is_list or filled < 0.6 or (len(columns) == 2 and numbers < 0.3 * len(table)):
        return []
    return [(_join_wrapped(table, [row.middle for row in band]), words)]


def _blocks(markdown: str) -> list[list[str]]:
    blocks: list[list[str]] = [[]]
    fenced = False
    for line in markdown.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if line.strip() or fenced:
            blocks[-1].append(line)
        elif blocks[-1]:
            blocks.append([])
    return [block for block in blocks if block]


def _is_table(block: Sequence[str]) -> bool:
    return all(line.lstrip().startswith("|") for line in block)


def _columns(block: Sequence[str]) -> int:
    return len(re.findall(r"(?<!\\)\|", block[0])) - 1


def _is_whole(block: Sequence[str], table: Sequence[Cells]) -> bool:
    """Whether darkline has the same table: as many columns, no more rows, the same cells of a row in the same places,
    and no cell that holds two of ours."""
    if _columns(block) != len(table[0]) or len(block) - 1 > len(table):
        return False
    rows = [[_spaced(cell) for cell in re.split(r"(?<!\\)\|", line)[1:-1]] for line in block]
    ours = [[_spaced(cell) for cell in row] for row in table]
    places = {tuple(sorted(row)): row for row in ours}
    if any(places.get(tuple(sorted(row)), row) != row for row in rows):
        return False
    cells = "|".join(cell for row in rows for cell in row)
    return not any(a + b[1:] in cells for row in ours for a, b in zip(row, row[1:], strict=False) if a and b)


def _spaced(cell: str) -> str:
    """The bare words with a space around each, so that "1" and "2" are not found in "125"."""
    return "".join(f" {bare}" for word in cell.split() if (bare := _bare(word))) + " " if _bare(cell) else ""


class _Places:
    """Where a block's letters stand in the words of the page."""

    def __init__(self, words: Sequence[Word]) -> None:
        self.ends = [0]
        letters = []
        for word in words:
            letters.append(_bare(word.text))
            self.ends.append(self.ends[-1] + len(letters[-1]))
        self.letters = "".join(letters)
        self.at = {end: i for i, end in reversed(list(enumerate(self.ends)))}
        self.last = {end: i for i, end in enumerate(self.ends)}

    def of(self, text: str) -> range | None:
        """The one stretch of whole words that spells the text, if there is exactly one."""
        found = None
        start = self.letters.find(text) if text else -1
        while start >= 0:
            first, end = self.last.get(start), self.at.get(start + len(text))
            if first is not None and end is not None:
                if found is not None:
                    return None
                found = range(first, end)
            start = self.letters.find(text, start + 1)
        return found


_Within = Callable[[TableArea, int, int], tuple[set[int], Counter[str]]]


def _finder(words: Sequence[Word], size: float) -> _Within:
    """The words in an area made larger by so many lines above and below, and their letters. Worked out once for each."""

    @lru_cache(maxsize=None)
    def within(area: TableArea, above: int, below: int) -> tuple[set[int], Counter[str]]:
        top, bottom = area.top - 1 - above * size, area.bottom + 1 + below * size
        inside = {
            i for i, w in enumerate(words)
            if area.left - 1 <= (w.left + w.right) / 2 <= area.right + 1 and top <= (w.top + w.bottom) / 2 <= bottom
        }
        return inside, Counter(_bare("".join(words[i].text for i in inside)))

    return within


def _words_of(area: TableArea, letters: Counter[str], within: _Within) -> set[int] | None:
    """The words that spell the table. The area darkline names may leave out its first or last rows."""
    for above, below in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (3, 0), (4, 0)):
        inside, found = within(area, above, below)
        if found == letters:
            return inside
        if not found <= letters:
            return None
    return None


def repair_tables(
    markdown: str, words: Sequence[Word], areas: Sequence[TableArea], *, until: float = math.inf
) -> str:
    """The page with its tables read again from the places of the words, or as it was when anything does not add up.

    A page that is not done when the time is up stays as it was, too.
    """
    if not markdown or not 6 <= len(words) <= _MOST_WORDS or time.monotonic() > until:
        return markdown
    words = [word for word in words if word.right > word.left and word.bottom > word.top]
    if len({round(word.top) for word in words}) > _MOST_ROWS or len(words) < 6:
        return markdown
    size = _letter_height(words)
    tables = find_tables(words, size)
    if not tables and not areas:
        return markdown
    blocks = _blocks(markdown)
    letters = [_block_letters(block) for block in blocks]
    places = _Places(words) if tables else None
    known: list[set[int] | None] = []
    ruled: set[int] = set()
    waiting = list(areas)
    within = _finder(words, size)
    for k, block in enumerate(blocks):
        if time.monotonic() > until:
            return markdown
        there: set[int] | None = None
        if _is_table(block):
            counts = Counter(letters[k])
            for area in waiting:
                there = _words_of(area, counts, within)
                if there:
                    waiting.remove(area)
                    if area.ruled:
                        ruled.add(k)
                    break
            else:
                ruled.add(k)  # A table whose words we cannot place stays.
        elif places and not block[0].lstrip().startswith("```"):
            place = places.of(letters[k])
            there = set(place) if place else None
        known.append(there)

    done: set[int] = set()
    index = {id(word): i for i, word in enumerate(words)} if tables else {}
    for table, table_words in tables:
        if time.monotonic() > until:
            return markdown
        inside = {index[id(word)] for word in table_words}
        touched = [k for k, there in enumerate(known) if there and there & inside]
        if any(k in ruled or k in done for k in touched):
            continue
        here = set().union(*(known[k] or () for k in touched))
        missing = _with_signs(" ".join(words[i].text for i in inside - here))
        if missing:
            # Pieces that stand on the page more than once, such as "15". Which of them is which nobody can say, so
            # either the table has all of those that read the same, or the page is left alone.
            free = [k for k, there in enumerate(known) if there is None and k not in ruled and k not in done]
            texts = {k: _with_signs("\n".join(blocks[k])) for k in free if not blocks[k][0].lstrip().startswith("```")}
            fitting = [k for k, text in texts.items() if text and text <= missing]
            if sum((texts[k] for k in fitting), Counter()) != missing:
                continue
            touched += fitting
        if any("](" in line for k in touched for line in blocks[k]):
            continue  # The words on the page do not say where a link leads.
        if any(_is_table(blocks[k]) and _columns(blocks[k]) > len(table[0]) for k in touched):
            continue
        if len(touched) == 1 and _is_table(blocks[touched[0]]) and _is_whole(blocks[touched[0]], table):
            continue
        touched.sort()
        beside = [words[i] for i in sorted(here - inside)]
        if len(beside) > len(inside) + 8:
            continue
        top = min(word.top for word in table_words)
        above, below = [w for w in beside if w.top < top], [w for w in beside if w.top >= top]
        lines = _markdown(table)
        if above:
            lines = [*_lines_of(above, size), "", *lines]
        if below:
            lines += ["", *_lines_of(below, size)]
        # It goes where most of it stood. A lone number far above it may be one of its cells.
        place = max(touched, key=lambda k: len(letters[k]))
        for k in touched:
            blocks[k] = lines if k == place else []
        done.update(touched)
    for k, there in enumerate(known):
        if there and k not in done and k not in ruled and _is_table(blocks[k]):
            better = _read_area([words[i] for i in sorted(there)], _columns(blocks[k]))
            if better:
                blocks[k] = better
                done.add(k)
    if not done:
        return markdown
    repaired = "\n\n".join("\n".join(block) for block in blocks if block)
    if _letters_and_signs(repaired) != _letters_and_signs(markdown):
        return markdown
    return repaired


def repair_page_tables(
    pages: dict[int, str], words: dict[int, list[Word]], areas: dict[int, list[TableArea]], *, until: float
) -> dict[int, str]:
    """Repair page by page until the time is up. The page at work then and those after it stay as darkline gave them."""
    return {
        number: repair_tables(text, words.get(number, []), areas.get(number, []), until=until)
        for number, text in pages.items()
    }


def _numbers(value: Any) -> tuple[float, float, float, float] | None:
    """The four sides of a box, or None for anything that is not one."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(isinstance(side, int | float) and abs(side) < 1e6 for side in value):
        return None
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def parse_words(raw: bytes | dict[str, Any]) -> dict[int, list[Word]]:
    """The words of each page with their places, from one line of JSON a page. A page with anything odd is left out."""
    pages: dict[int, list[Word]] = {}
    for line in raw.splitlines() if isinstance(raw, bytes) else [raw]:
        try:
            page = json.loads(line) if isinstance(line, bytes) else line
            words = []
            for word in page["words"]:
                box, text = _numbers(word["bbox"]), word["text"]
                if box is None or not isinstance(text, str):
                    break
                words.append(Word(*box, text))
            else:
                pages[int(page["page"])] = words
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
    return pages


def parse_table_areas(raw: bytes | dict[str, Any]) -> dict[int, list[TableArea]]:
    """Where darkline found tables, and whether it read them from drawn lines."""
    areas: dict[int, list[TableArea]] = {}
    try:
        if not raw:
            return areas
        data = json.loads(raw) if isinstance(raw, bytes) else raw
        for block in data["blocks"]:
            if block.get("kind") != "table":
                continue
            box = _numbers(block["region"]["rect"])
            if box is not None:
                areas.setdefault(int(block["region"]["page"]), []).append(TableArea(*box, block.get("method") == "lattice"))
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {}
    return areas
