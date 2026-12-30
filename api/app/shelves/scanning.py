"""The words of a page that is a picture. Tesseract reads it quickly, darkline carefully.

On 100 scanned pages of public files, Tesseract gave as many right words in an hour of a processor as the fastest other reader, and got fewer
wrong. darkline took four times as long, found more of the words and most of the numbers.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from contextlib import suppress
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple

from ..core.darkline import _clean_env, resolve_darkline_binary, scan_models_folder, scan_reader_installed
from ..core.pdf_pages import RELIABLE_OCR_CONFIDENCE, USABLE_WITHOUT_A_SCORE, is_garbled, readable_characters

MOST_PAGES = 10_000  # Of one file.
PAGE_SECONDS = 60  # For one page, with drawing it.
CAREFUL, QUICK = "careful", "quick"  # The ways to read a shelf.
DARKLINE, TESSERACT = "darkline", "tesseract"
# Of a line. Below it 59 of 100 words of Tesseract were right, from it on 96 of 100, on the 50 pages that it was chosen on.
# darkline is surer of itself: from 0.9 on 97 of 100 were right, and none of the few below.
LOW_CERTAINTY = {TESSERACT: 0.8, DARKLINE: 0.9}
UNSURE = 0.85  # Of a page that Tesseract read. darkline reads these first.
_DOTS = 200  # To the inch.
_MOST_DOTS = 8_000_000  # On one page. A letter at 200 dots to the inch has half of that.
_LEAST_DOTS = 50  # On one side of a page.
_CAREFUL_SECONDS = 40  # Then Tesseract still has time for the page.
_TURNED = 0.5  # When the reader is less sure than this, the page may lie on its side or upside down.
_TURNED_WORDS = 20


class Line(NamedTuple):
    start: int  # In characters of the page.
    left: int  # The place on the page, in thousandths of its width and height, from the top left.
    top: int
    right: int
    bottom: int
    certainty: int  # In hundredths.


class Seen(NamedTuple):
    """What was read from the picture of one page. Without a text, there were no words on it."""

    text: str = ""
    certainty: float = 0.0
    lines: list[Line] = []
    phrases: int = 0  # That were taken out.
    held: bool = False  # Whether screening holds it back.
    reader: str = ""  # The program that read these words.
    careful: bool = False  # Whether the page was read in the careful way, whichever program had the better result.
    failed: bool = False  # Whether no program could read it.


def tool() -> str | None:
    return shutil.which("tesseract")


def _language() -> str:
    return os.environ.get("JR_SCAN_LANGUAGES") or "eng"


def best_way() -> str:
    return CAREFUL if scan_reader_installed() else QUICK


def careful_tools() -> list[str]:
    """darkline and the folder of its models. Both are checked here once, and not again for each page."""
    return [str(resolve_darkline_binary()), str(scan_models_folder().resolve())]


def problem(way: str) -> str:
    """Why pictures can't be read in this way on this computer, or nothing."""
    if way == CAREFUL:
        return "" if scan_reader_installed() else "Darkline or its models for scanned pages are not installed."
    if (program := tool()) is None:
        return "Tesseract is not installed."
    done = subprocess.run([program, "--list-langs"], capture_output=True, text=True, timeout=10, check=False)
    missing = set(_language().split("+")) - set(done.stdout.split("\n"))
    return f"Tesseract has no data for {', '.join(sorted(missing))}." if missing else ""


def read_page(path: Path, number: int, careful: list[str] | None = None) -> Seen:
    """Page ``number``, counted from 1. Raises when it can't be read.

    ``careful``: what ``careful_tools`` gave. Tesseract still reads the pages that darkline can't, or isn't sure of. A page that is
    upside down is one of them.
    """
    until = time.monotonic() + PAGE_SECONDS
    if not careful:
        return _quickly(path, number, until)
    try:
        seen = _carefully(careful, path, number)
    except (OSError, ValueError, LookupError, TypeError, subprocess.SubprocessError):
        if not tool():
            raise
        return _quickly(path, number, until)
    if seen.certainty < LOW_CERTAINTY[DARKLINE] and tool():
        with suppress(OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            seen = max(seen, _quickly(path, number, until), key=lambda one: one.certainty)
    return seen


def _carefully(tools: list[str], path: Path, number: int) -> Seen:
    """What darkline sees. It draws the page itself, and gives the lines in the order in which they are read."""
    program, models = tools
    done = subprocess.run(
        [program, "ocr", "--json", "--force", "--no-cache", "--engine", "paddle", "--fast", "--threads", "1", "--models", models,
         "--pages", str(number), str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        timeout=_CAREFUL_SECONDS, env=_clean_env(os.devnull))
    page = json.loads(done.stdout.split(b"\n", 1)[0])
    size = (page["width"], page["height"]) * 2
    parts: list[str] = []
    lines: list[Line] = []
    at = letters = 0
    sure = 0.0
    for line in page["lines"]:
        found = [(" ".join(word["text"].split()), float(word["confidence"])) for word in line["words"]]
        count = sum(len(word) for word, _ in found)
        if not count:
            continue
        of_line = sum(len(word) * certainty for word, certainty in found)
        text = " ".join(word for word, _ in found if word)
        left, top, right, bottom = (min(1000, max(0, round(1000 * side / whole))) for side, whole in zip(line["bbox"], size, strict=True))
        lines.append(Line(at, left, top, right, bottom, int(100 * of_line / count)))
        parts.append(text)
        at += len(text) + 1
        letters, sure = letters + count, sure + of_line
    seen = Seen("\n".join(parts), sure / letters if letters else 0.0, lines, reader=DARKLINE)
    return seen if _usable(seen) else Seen()


def _quickly(path: Path, number: int, until: float) -> Seen:
    picture = _draw(path, number)
    best = _look(picture, until)
    if best.certainty < _TURNED and len(best.text.split()) >= _TURNED_WORDS:
        for quarters in (1, 3, 2):
            turned = _look(_turn(picture, quarters), until)
            if turned.certainty > best.certainty:
                best = turned._replace(lines=[_back(line, quarters) for line in turned.lines])
            if best.certainty >= RELIABLE_OCR_CONFIDENCE:
                break
    return best if _usable(best) else Seen()


def _usable(seen: Seen) -> bool:
    letters = 0 if is_garbled(seen.text) else readable_characters(seen.text)
    return letters > 0 and (seen.certainty >= 0.4 or letters >= USABLE_WITHOUT_A_SCORE)


def _draw(path: Path, number: int) -> Any:
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(path) as file:
        page = file[number - 1]
        width, height = page.get_size()
        scale = min(_DOTS / 72, (_MOST_DOTS / max(1.0, width * height)) ** 0.5)
        if min(width, height) * scale < _LEAST_DOTS:
            raise ValueError("a page without room for words")
        picture = page.render(scale=scale, grayscale=True).to_numpy()
        return picture.reshape(picture.shape[:2]).copy()


def _turn(picture: Any, quarters: int) -> Any:
    import numpy as np

    return np.ascontiguousarray(np.rot90(picture, quarters))


def _back(line: Line, quarters: int) -> Line:
    """The place on the page as it was before it was turned."""
    left, top, right, bottom = line[1:5]
    for _ in range(quarters):
        left, top, right, bottom = 1000 - bottom, left, 1000 - top, right
    return line._replace(left=left, top=top, right=right, bottom=bottom)


def _look(picture: Any, until: float) -> Seen:
    height, width = picture.shape
    done = subprocess.run(
        [tool() or "tesseract", "-", "-", "-l", _language(), "--dpi", str(_DOTS), "tsv"], capture_output=True, check=True,
        input=b"P5 %d %d 255\n" % (width, height) + picture.tobytes(), timeout=max(0.1, until - time.monotonic()),
        env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    parts: list[str] = []
    lines: list[Line] = []
    at = letters = 0
    sure, before = 0.0, None
    for row in done.stdout.decode("utf-8", "replace").split("\n")[1:]:
        cells = row.split("\t")
        if len(cells) != 12 or cells[0] != "5" or not (word := cells[11].strip()):
            continue
        x, y, w, h = map(int, cells[6:10])
        certainty = min(max(float(cells[10]), 0.0), 100.0)
        box = [1000 * x // width, 1000 * y // height, min(1000, 1000 * (x + w) // width + 1), min(1000, 1000 * (y + h) // height + 1)]
        if (place := cells[2:5]) != before:
            at += len(lines) > 0
            parts.append("\n" if lines else "")
            lines.append(Line(at, *box, 0))
            before, in_line, sure_of_line = place, 0, 0.0
        else:
            at += 1
            parts.append(" ")
            last = lines[-1]
            box = [min(last.left, box[0]), min(last.top, box[1]), max(last.right, box[2]), max(last.bottom, box[3])]
        parts.append(word)
        at += len(word)
        in_line, sure_of_line = in_line + len(word), sure_of_line + len(word) * certainty
        letters, sure = letters + len(word), sure + len(word) * certainty
        lines[-1] = Line(lines[-1].start, *box, int(sure_of_line / in_line))
    return Seen("".join(parts), sure / letters / 100 if letters else 0.0, lines, reader=TESSERACT)


# What was read of a file whose other pages are still to be read. One line for each page.


def seen_of(found: list[Any]) -> Seen:
    """What a reader gave. A page can have taken it over, so everything is checked before it is used."""
    text, certainty, lines, phrases, held, reader, careful, failed = found
    if reader not in ("", DARKLINE, TESSERACT):
        raise ValueError("a reader that isn't one")
    return Seen(str(text), float(certainty), [Line(*map(int, line)) for line in lines], int(phrases), bool(held), reader, bool(careful), bool(failed))


def pages_in(ranges: str) -> list[int]:
    """ "2-4, 9" as [2, 3, 4, 9]."""
    spans = (span.partition("-") for span in ranges.split(", ") if span)
    return list(islice((number for first, _, last in spans for number in range(int(first), int(last or first) + 1)), MOST_PAGES))


def kept(path: Path) -> dict[int, Seen]:
    """The pages that were read so far. The last reading of a page counts."""
    found: dict[int, Seen] = {}
    try:
        rows = path.read_bytes().split(b"\n")[:-1]  # The last one may have been cut off.
    except FileNotFoundError:
        return found
    for row in rows:
        number, seen = json.loads(row)
        found[number] = seen_of(seen)
    return found
