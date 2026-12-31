"""Read numeric columns from the positioned text runs pypdf already gave us."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from .page_edges import EdgeFinder

_VALUE = re.compile(r"(?:[+−$€£-]?\(?\d+(?:[.,]\d+)*\)?[%a-z*]?|NA|N/A|\(s\)|[-–—])")
_YEAR = re.compile(r"(?:19|20)\d\d(?:[-–/]\d{2,4}| ?\([A-Za-z]\))?")
_MAX_COLUMNS = 24
_MAX_LINES = 300


class _Run(NamedTuple):
    index: int
    y: float
    x: float
    size: float
    text: str

    @property
    def right(self) -> float:
        # The visitor gives the start only. Digits in tabular fonts are about half an em wide.
        return self.x + self.size * (0.55 * len(self.text) - 0.25 * sum(self.text.count(c) for c in " .,()"))

    @property
    def middle(self) -> float:
        return (self.x + self.right) / 2


_Line = list[_Run]


def _lines(finder: EdgeFinder) -> list[_Line]:
    runs = [_Run(i, y, x, size, text.strip()) for i, (y, x, size, text) in enumerate(finder.pieces)
            if i not in finder.sideways]
    if any(not (0 < r.size <= 100 and math.isfinite(r.x) and math.isfinite(r.y)) for r in runs):
        return []
    lines: list[_Line] = []
    for run in sorted(runs, key=lambda r: -r.y):
        if not lines or lines[-1][0].y - run.y > 0.46 * max(lines[-1][0].size, run.size):
            lines.append([])
        lines[-1].append(run)
    for line in lines:
        line.sort(key=lambda r: r.x)
    return lines


def _values(line: _Line) -> bool:
    return all(_VALUE.fullmatch(r.text) for r in line) and any(ch.isdigit() for r in line for ch in r.text)


def _body(lines: list[_Line], start: int) -> tuple[int, list[list[str]]]:
    first = lines[start]
    key, *columns = first
    size = key.size
    if (not any(c.isalpha() for c in key.text) or key.text.endswith((":", "="))
            or key.x + 4 * size > columns[0].x or any(b.x - a.right < size for a, b in zip(columns, columns[1:]))):
        return start, []
    body = []
    at = start
    while at < len(lines):
        line = lines[at]
        if at > start and lines[at - 1][0].y - line[0].y > 3 * size:
            break
        label, values, step = line[0].text, line[1:], 1
        if abs(line[0].x - key.x) > size or not any(c.isalpha() for c in label):
            break
        if not values and at + 2 < len(lines):
            # Two lines of the stub, with the figures halfway between their baselines.
            middle, last = lines[at + 1:at + 3]
            if (len(last) == 1 and abs(last[0].x - key.x) <= size and line[0].y - last[0].y <= 2 * size
                    and abs((line[0].y + last[0].y) / 2 - middle[0].y) < 0.25 * size):
                label += " " + last[0].text
                values, step = middle, 3
        if not values or not _values(values):
            break
        cells = [""] * len(columns)
        for value in values:
            matches = [i for i, col in enumerate(columns)
                       if min(abs(col.x - value.x), abs(col.right - value.right)) < 0.8 * size]
            if len(matches) != 1 or cells[matches[0]] or abs(value.size - size) > 0.25 * size:
                return start, []
            cells[matches[0]] = value.text
        body.append([label, *cells])
        at += step
    return at, body


def _groups(line: _Line, centres: list[float], size: float) -> list[str]:
    """A group has to be centred over its children. Together they must cover the entire row."""
    labels = []
    for run in line:
        left = len(labels)
        if left >= len(centres):
            return []
        ends = [end for end in range(left + 1, len(centres))
                if abs(run.middle - (centres[left] + centres[end]) / 2) <= 1.4 * size]
        if len(ends) != 1:
            return []
        labels.extend([run.text] * (ends[0] + 1 - left))
    return labels if len(labels) == len(centres) else []


def _head(lines: list[_Line], start: int) -> tuple[int, list[str]]:
    """A separate name over every column. Join lines only where their positions agree."""
    key, *columns = lines[start]
    size = key.size
    centres = [r.middle for r in columns]
    below = columns.copy()
    names = [""] * len(columns)
    stub = ""
    top = start
    for i in range(start - 1, max(-1, start - 9), -1):
        line = lines[i]
        if (line[0].y - lines[i + 1][0].y > 2.6 * size or any(abs(r.size - size) > size * 0.2 for r in line)
                or any(len(r.text) > 60 or "\n" in r.text for r in line)):
            break
        label = ""
        if line[0].middle < centres[0] - 0.75 * (centres[1] - centres[0]):
            if len(line) == 1 or line[0].right > columns[0].x or stub:
                break
            label, line = line[0].text, line[1:]
        if (len(line) > 1 and line[-1].size < 0.9 * size and line[-1].text.isdecimal()
                and abs(line[-1].x - line[-2].right) < size):
            line = [*line[:-2], line[-2]._replace(text=line[-2].text + " " + line[-1].text)]
        if any(_VALUE.fullmatch(r.text) and not _YEAR.fullmatch(r.text) for r in line):
            break
        stub = label or stub
        sparse = all(names) and len(line) < len(names)
        if sparse:
            groups = _groups(line, centres, size)
            if groups and not label:
                if len(line) > 1:
                    names = [f"{group} {name}" for group, name in zip(groups, names, strict=True)]
                    top = i
                break
            if line[0].y - lines[i + 1][0].y > 1.9 * size:
                return start, []
        indices = []
        for run in line:
            j = min(range(len(centres)), key=lambda k: abs(centres[k] - run.middle))
            neighbour = j + 1 if run.middle > centres[j] else j - 1
            if not 0 <= neighbour < len(centres):
                neighbour = 1 if j == 0 else j - 1
            if abs(centres[j] - run.middle) > 0.48 * abs(centres[j] - centres[neighbour]) or j in indices:
                return start, []
            if sparse and min(abs(run.middle - centres[j]), abs(run.x - below[j].x), abs(run.right - below[j].right)) > size:
                return start, []
            indices.append(j)
        for j, run in zip(indices, line, strict=True):
            names[j] = (run.text + " " + names[j]).strip()
            centres[j] = run.middle
            below[j] = run
        top = i
    if len(set(names)) != len(names) or not all(any(c.isalpha() for c in n) or _YEAR.fullmatch(n) or n == "%" for n in names):
        return start, []
    return top, [stub, *names]


def _complete(lines: list[_Line], top: int, start: int, end: int, body: list[list[str]]) -> bool:
    """Reject a partial table without retrying any of its rows as another heading."""
    key, first = lines[start][:2]
    size = key.size
    if all(_VALUE.fullmatch(row[0].split()[-1]) for row in body):
        return False
    for _, *cells in body:
        # A blank next to the stub can be an amount pypdf joined to the name.
        if not cells[0] or (re.fullmatch(r"[$€£]0+", cells[0]) and len(set(cells)) == 1):
            return False
    for line in lines[top:start]:
        # A single heading centred over three columns also lines up with
        # the middle one. Only a complete set of groups resolves that.
        if (len(line) == 1 and len(lines[start]) >= 4
                and (first.middle + lines[start][2].middle) / 2 < line[0].middle
                < (lines[start][-2].middle + lines[start][-1].middle) / 2):
            return False
        for a, b in zip(line, line[1:]):
            if a.x >= first.x - 3 * size and a.right + 0.4 * a.size * sum(a.text.count(c) for c in "WM") > b.x:
                return False
        if any(_VALUE.fullmatch("".join(r.text.split())) and not _YEAR.fullmatch(r.text)
               for r in line if " " in r.text):
            return False
        if (len(line) < len(lines[start]) and line[0].x < first.x - 3 * size
                and any(line[0].text.endswith(" " + r.text) for r in line[1:])):
            return False
    # A split heading can sit just above a stub on its own line.
    for line in lines[max(0, top - 2):top]:
        if (line[0].y - lines[top][0].y <= 2 * size and len(line) > 1
                and any(r.x >= first.x - size and r.size >= 0.8 * size for r in line)):
            return False
    if end < len(lines) and len(lines[end]) == 1:
        tail = lines[end][0]
        if abs(tail.x - key.x) <= size and lines[end - 1][0].y - tail.y <= 1.6 * size:
            return False
    return True


def _original(text: str, runs: list[_Run]) -> str:
    """Find the original whole lines, even when the PDF wrote one column at a time."""
    target = "".join("".join(r.text.split()) for r in sorted(runs))
    source = "".join(text.split())
    pos = source.find(target)
    if pos < 0 or pos != source.rfind(target):
        return ""
    places = [i for i, c in enumerate(text) if not c.isspace()]
    a, b = places[pos], places[pos + len(target) - 1] + 1
    begin = text.rfind("\n", 0, a) + 1
    if text[begin:a].strip() or text[b:].split("\n", 1)[0].strip():
        return ""
    # Some writers put a line of spaces between a caption and its heading.
    previous = text.rfind("\n", 0, max(0, begin - 1)) + 1
    if previous < begin and text[previous:begin - 1] and not text[previous:begin - 1].strip():
        a = previous
    return text[a:b]


def column_edits(finder: EdgeFinder, text: str) -> list[tuple[str, str]]:
    """Only replace complete, uniquely identifiable lines, in the order the reader actually returned them."""
    if (finder.unsure or finder.uncertain_ink or not finder.upright or not 0 < finder.height <= 4000 or len(text) > 24000
            or not 5 <= len(finder.pieces) <= 2000 or "|" in text or "\t" in text
            or not 0 < float(finder.page.cropbox.width) <= 4000):
        return []
    if "/Annots" in finder.page:
        annotations = finder.page["/Annots"]
        if len(annotations) > 256 or any(a.get_object().get("/Subtype") == "/Widget" for a in annotations):
            return []
    lines = _lines(finder)
    if len(lines) > _MAX_LINES:
        return []
    edits = []
    at = 1
    while at < len(lines) and len(edits) < 8:
        # A stub followed by years can look just like a row of numbers.
        if not 3 <= len(lines[at]) <= _MAX_COLUMNS + 1 or not _values(lines[at][1:]):
            at += 1
            continue
        top, names = _head(lines, at)
        if not names:
            at += 1
            continue
        end, body = _body(lines, at)
        if len(body) >= 2 and _complete(lines, top, at, end, body):
            original = _original(text, [r for line in lines[top:end] for r in line])
            if original:
                table = "\n".join("| " + " | ".join(row) + " |" for row in (names, *body))
                edits.append((original, table))
        at = max(end, at + 1)
    return edits
