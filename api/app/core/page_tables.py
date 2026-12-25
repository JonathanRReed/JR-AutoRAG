"""Tables on a PDF page, read from where its words stand.

darkline finds most tables, but joins columns that stand close together ("3.9k 217"), gives a cell that wraps over
three lines three rows, and misses tables without lines around them. The free space between the words says better
where the columns are. Only the order of the words and the table marks change: a page on which a letter would come or
go stays as it was.
"""

from __future__ import annotations

import json
import re
import statistics
import time
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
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

# On a scan a wide gap between words is often only an old typewriter or a bent page. A table there has this many rows,
# this share of its cells filled, and this share of those are numbers.
_SCANNED_ROWS, _SCANNED_FILLED, _SCANNED_NUMBERS = 5, 0.55, 1 / 3
# OCR draws its boxes close around the letters, so that a space looks wider than in a typed page.
_SCANNED_SPACE = 1.7
_THOUSANDS_RE = re.compile(r"[^\w\s]{0,2}\d{1,3}"), re.compile(r"\d{3}(?:[.,]\d+)?\D{0,2}")
# Of the letter height, from one side of a table to the other.
_STILL_LEVEL, _QUITE_LEVEL = 0.25, 0.1

_LEADER_RE = re.compile(r"(?:[.\u2026_\u00b7\u2022] ?){8}")
_DRAWN_LINE_RE = re.compile(r"[|\[\]{}]|[|_]+")  # A line between two columns, as Tesseract reads it.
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


def _without_sentences(table: list[Cells], words: list[Word]) -> tuple[list[Cells], list[Word]]:
    """The table without the sentences just above or below it, whose wide spaces happen to look like columns."""
    numbered = [k for k, cells in enumerate(table) if any(map(_is_number, cells))]
    sentences = [k for k, cells in enumerate(table) if sum(len(cell) >= _RUNNING_TEXT for cell in cells) > 1]
    if not numbered:
        return [], []
    first = max((k + 1 for k in sentences if k < numbered[0]), default=0)
    last = min((k for k in sentences if k > numbered[-1]), default=len(table))
    # The words stand row by row, so the rows say how many of them go.
    counts = [sum(len(cell.split()) for cell in cells) for cells in table]
    return table[first:last], words[sum(counts[:first]) : sum(counts[:last])]


def _is_sure_on_a_scan(table: Sequence[Cells]) -> bool:
    full = [cell for cells in table for cell in cells if cell]
    if len(table) < _SCANNED_ROWS or len(full) < _SCANNED_FILLED * len(table) * len(table[0]):
        return False
    # A column of sentences that run on from row to row is text beside a table.
    for column in zip(*table, strict=True):
        below = [cell for cell in column[1:] if len(cell) >= _RUNNING_TEXT]
        if len(below) >= 3 and 2 * sum(cell[0].islower() for cell in below) >= len(below):
            return False
    return sum(map(_is_number, full)) >= _SCANNED_NUMBERS * len(full)


def _cuts_amounts(table: Sequence[Cells], words: list[Word], size: float) -> bool:
    """Whether two columns may be the halves of amounts such as "1 250": then every row that has both looks like that."""
    close = {
        (left.text, right.text)
        for row in _rows(words, size) for left, right in zip(row.words, row.words[1:], strict=False)
        if right.left - left.right <= 1.1 * size and _is_thousands(left.text, right.text)
    }
    for left, right in zip(columns := list(zip(*table, strict=True)), columns[1:], strict=False):
        pairs = [(a.split()[-1], b.split()[0]) for a, b in zip(left, right, strict=True) if a and b and _is_number(b)]
        if any(pair in close for pair in pairs) and all(_is_thousands(*pair) for pair in pairs if _is_number(pair[0])):
            return True
    return False


def _is_thousands(left: str, right: str) -> bool:
    return bool(_THOUSANDS_RE[0].fullmatch(left) and _THOUSANDS_RE[1].fullmatch(right))


def _sinks(table: Sequence[Cells], words: list[Word], alone: Sequence[Word], size: float) -> bool:
    """Whether a column begins or ends a row lower than the others, as on a page bent like an open book.

    Its last value then is a row of its own, or stands alone just beside the table (`alone`: lines of one word). So do
    the first word of the first column and the last value of the last one, when all rows are off by one.
    """
    rows = _rows(words, size)
    pitch = statistics.median(b.middle - a.middle for a, b in zip(rows, rows[1:], strict=False))
    near = {
        end: [w for w in alone if 0 < side * ((w.top + w.bottom) / 2 - rows[end].middle) < 1.6 * pitch] for end, side in ((0, -1), (-1, 1))
    }
    for end, across in ((0, -1), (-1, 0)):
        one, other = table[end], table[across]
        if 2 * sum(map(bool, other)) <= len(other) and any(b and not a for a, b in zip(one, other, strict=True)):
            return True
        for word in near[across]:
            in_column = [any(w.left < word.right + size and w.right > word.left - size for w in row.words) for row in rows]
            if _is_number(word.text) and not in_column[end] and 2 * sum(in_column) > len(rows):
                return True
    return any(a.right + size < b.left or b.right + size < a.left for a in near[0] for b in near[-1])


def _slope(words: Sequence[Word]) -> float:
    """How far a line of words goes down for each step to the right."""
    across, down = [(w.left + w.right) / 2 for w in words], [(w.top + w.bottom) / 2 for w in words]
    x, y = statistics.fmean(across), statistics.fmean(down)
    spread = sum((a - x) ** 2 for a in across)
    return sum((a - x) * (b - y) for a, b in zip(across, down, strict=True)) / spread if spread else 0.0


def _is_long(line: Sequence[Word], size: float) -> bool:
    return len(line) > 2 and line[-1].right - line[0].left > 10 * size


def _straightened(lines: Sequence[Sequence[Word]], size: float) -> list[list[Word]]:
    """The lines as they would stand on a page that was not laid askew. The long lines show how far it was."""
    known = sorted((_slope(line), line[-1].right - line[0].left) for line in lines if _is_long(line, size))
    half, slope = sum(width for _, width in known) / 2, 0.0
    for slope, width in known:
        half -= width
        if half <= 0:
            break
    return [[w._replace(top=w.top - slope * w.left, bottom=w.bottom - slope * w.left) for w in line] for line in lines]


def _rows_agree(words: list[Word], line_of: dict[int, int], kept: Sequence[Sequence[Word]], origin: dict[int, Word], size: float) -> bool:
    """Whether the rows are level and tear no line of the OCR in two. Otherwise they may mix two lines of the page.

    On a page that plainly is level, a few words may stand in another row than the OCR says: then it is the OCR that
    slipped into the next line.
    """
    rows = _rows(words, size)
    row_of: dict[int, int] = {}
    torn = [word for k, row in enumerate(rows) for word in row.words if row_of.setdefault(line_of[id(word)], k) != k]
    left, width = min(w.left for w in words), max(w.right for w in words) - min(w.left for w in words)
    level = statistics.median([abs(_slope(row.words)) * width / row.height for row in rows if len(row.words) > 2] or [0.0])
    # Without a long line in the table itself, nobody knows how far it is turned: a title may be drawn aslant. Then its
    # rows must be the same with and without the straightening, and the words of a row must stand at one height.
    known = any(_is_long(kept[k], size) for k in {line_of[id(word)] for word in words})
    if not known:
        before = _rows([origin[id(word)] for word in words], size)
        now = [{id(origin[id(word)]) for word in row.words} for row in rows]
        if [{id(word) for word in row.words} for row in before] != now:
            return False
        middles = [[(w.top + w.bottom) / 2 for w in row.words] for row in rows if len(row.words) > 1]
        level = max(level, statistics.median((max(row) - min(row)) / rows[0].height for row in middles))
    if known and not torn:
        return level <= _STILL_LEVEL
    # Words torn off in one place only are a column that sinks, and no slip of the OCR.
    places = [(word.left - left) / width for word in torn]
    in_one_place = len(torn) > 2 and max(places) - min(places) < 0.25
    return level <= _QUITE_LEVEL and len(torn) <= 0.1 * len(words) and not in_one_place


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
            found += _table_in(band, rows[:i][-1:] + rows[j:][:1], size, depth)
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


def _table_in(band: list[_Row], around: list[_Row], size: float, depth: int) -> list[tuple[list[Cells], list[Word]]]:
    words = [word for row in band for word in row.words]
    _set_pieces(band, size, _WORD_SPACE)
    strips = _strips(band, size)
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


def _words_of(area: TableArea, letters: Counter[str], words: Sequence[Word], size: float) -> set[int] | None:
    """The words that spell the table. The area darkline names may leave out its first or last rows."""
    for above, below in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (3, 0), (4, 0)):
        top, bottom = area.top - 1 - above * size, area.bottom + 1 + below * size
        inside = {
            i for i, w in enumerate(words)
            if area.left - 1 <= (w.left + w.right) / 2 <= area.right + 1 and top <= (w.top + w.bottom) / 2 <= bottom
        }
        found = Counter(_bare("".join(words[i].text for i in inside)))
        if found == letters:
            return inside
        if not found <= letters:
            return None
    return None


def repair_tables(markdown: str, words: Sequence[Word], areas: Sequence[TableArea]) -> str:
    """The page with its tables read again from the places of the words, or as it was when anything does not add up."""
    if not markdown or not 6 <= len(words) <= _MOST_WORDS:
        return markdown
    words = [word for word in words if word.right > word.left and word.bottom > word.top]
    if len({round(word.top) for word in words}) > _MOST_ROWS or len(words) < 6:
        return markdown
    blocks = _blocks(markdown)
    letters = [Counter(_block_letters(block)) for block in blocks]
    places = _Places(words)
    known: list[set[int] | None] = []
    ruled: set[int] = set()
    waiting = list(areas)
    size = _letter_height(words)
    for k, block in enumerate(blocks):
        there: set[int] | None = None
        if _is_table(block):
            for area in waiting:
                there = _words_of(area, letters[k], words, size)
                if there:
                    waiting.remove(area)
                    if area.ruled:
                        ruled.add(k)
                    break
            else:
                ruled.add(k)  # A table whose words we cannot place stays.
        elif not block[0].lstrip().startswith("```"):
            place = places.of(_block_letters(block))
            there = set(place) if place else None
        known.append(there)

    done: set[int] = set()
    index = {id(word): i for i, word in enumerate(words)}
    for table, table_words in find_tables(words, size):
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
        blocks[touched[0]] = lines
        for k in touched[1:]:
            blocks[k] = []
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


def lines_with_tables(lines: Sequence[Sequence[Word]]) -> str:
    """The lines of a scanned page as text, with its tables of numbers where the places of the words show any.

    A table stands where its first line stood. Words beside it stay in their own lines.
    """
    plain = "\n".join(" ".join(word.text for word in line) for line in lines)
    kept = [
        [w for w in line if w.right > w.left and w.bottom > w.top and len(w.text.split()) == 1 and not _DRAWN_LINE_RE.fullmatch(w.text)]
        for line in lines
    ]
    count = sum(map(len, kept))
    if not 6 <= count <= _MOST_WORDS or len({round(word.top) for line in kept for word in line}) > _MOST_ROWS:
        return plain
    size = _SCANNED_SPACE * _letter_height([word for line in kept for word in line])
    level = _straightened(kept, size)
    line_of = {id(word): k for k, line in enumerate(level) for word in line}
    origin = {id(moved): word for line, straight in zip(kept, level, strict=True) for word, moved in zip(line, straight, strict=True)}
    tables: list[list[Cells]] = []
    chosen: dict[int, int] = {}
    alone = [line[0] for line in level if len(line) == 1]
    for found in find_tables([word for line in level for word in line], size):
        table, table_words = _without_sentences(*found)
        if not _is_sure_on_a_scan(table) or _cuts_amounts(table, table_words, size):
            continue
        inside = {id(word) for word in table_words}
        if _sinks(table, table_words, [word for word in alone if id(word) not in inside], size):
            continue
        if _rows_agree(table_words, line_of, kept, origin, size):
            chosen.update((id(word), len(tables)) for word in table_words)
            tables.append(table)
    if not tables:
        return plain
    table_of = {id(origin[moved]): number for moved, number in chosen.items()}
    parts: list[str] = []
    placed: set[int] = set()
    for line in lines:
        here = {table_of[id(word)] for word in line if id(word) in table_of}
        rest = [word.text for word in line if id(word) not in table_of]
        for k in sorted(here - placed):
            parts += ["", *_markdown(tables[k]), ""]
        placed |= here
        if rest and not (here and all(map(_DRAWN_LINE_RE.fullmatch, rest))):
            parts.append(" ".join(rest))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(parts)).strip("\n")


def repair_page_tables(
    pages: dict[int, str], words: dict[int, list[Word]], areas: dict[int, list[TableArea]], *, until: float
) -> dict[int, str]:
    """Repair page by page until the time is up. The pages after that stay as darkline gave them."""
    return {
        number: repair_tables(text, words.get(number, []), areas.get(number, [])) if time.monotonic() < until else text
        for number, text in pages.items()
    }


def _numbers(value: Any) -> tuple[float, float, float, float] | None:
    """The four sides of a box, or None for anything that is not one."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    if not all(isinstance(side, int | float) and abs(side) < 1e6 for side in value):
        return None
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def parse_words(raw: bytes) -> dict[int, list[Word]]:
    """The words of each page with their places, from one line of JSON a page. A page with anything odd is left out."""
    pages: dict[int, list[Word]] = {}
    for line in raw.splitlines():
        try:
            page = json.loads(line)
            words = [(_numbers(word["bbox"]), word["text"]) for word in page["words"]]
            if all(box is not None and isinstance(text, str) for box, text in words):
                pages[int(page["page"])] = [Word(*box, text) for box, text in words if box is not None]
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
    return pages


def parse_table_areas(raw: bytes) -> dict[int, list[TableArea]]:
    """Where darkline found tables, and whether it read them from drawn lines."""
    areas: dict[int, list[TableArea]] = {}
    try:
        for block in json.loads(raw)["blocks"] if raw else []:
            if block.get("kind") != "table":
                continue
            box = _numbers(block["region"]["rect"])
            if box is not None:
                areas.setdefault(int(block["region"]["page"]), []).append(TableArea(*box, block.get("method") == "lattice"))
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {}
    return areas
