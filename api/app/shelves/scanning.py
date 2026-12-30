"""The words of a page that is a picture. Tesseract reads it quickly, darkline carefully.

On 100 scanned pages of public files, Tesseract gave as many right words in an hour of a processor as the fastest other reader, and got fewer
wrong. darkline took four times as long, found more of the words and most of the numbers.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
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
VERY_UNSURE = {TESSERACT: 0.6, DARKLINE: 0.95}  # Of a word.
UNSURE = 0.85  # Of a page that Tesseract read. darkline reads these first.
TRIES = 3  # Runs in a row in which a page could not be read. Then it is given up.
_DOTS = 200  # To the inch.
_MOST_DOTS = 8_000_000  # On one page. A letter at 200 dots to the inch has half of that.
_LEAST_DOTS = 50  # On one side of a page.
_CAREFUL_SECONDS = 40  # Then Tesseract still has time for the page.
_TURNED = 0.5  # When the reader is less sure than this, the page may lie on its side or upside down.
_TURNED_WORDS = 20
_LARGEST_PICTURE = 100_000_000  # In dots. A larger one isn't unpacked only to see whether it is empty.
_SMALL_PICTURE = 500_000  # In dots. That is enough to see whether a page is empty.
_INK = 0.002  # Of a page. With less than that it is empty.
_FAX, _MOST_FOR_NOTHING = {"JBIG2Decode", "CCITTFaxDecode"}, 5000  # In bytes. These ways of packing need less than that for an empty picture.

# Why nothing was read from a picture. Counted by these words, so nothing about the file is in them.
NO_WORDS = "no words were found"
SLOW, FULL, DAMAGED, GONE, STOPPED = (
    "it took too long", "it needed too much memory", "the picture is damaged or too large", "the file could not be opened",
    "the reading program stopped with an error")
_REASONS = ("", NO_WORDS, SLOW, FULL, DAMAGED, GONE, STOPPED)

# Frequent words, by the names that Tesseract gives the languages.
_FREQUENT = {name: frozenset(some.split()) for name, some in {
    "eng": "the of and to in is that for with was be by this are not which or from have it",
    "deu": "der die und den das ist nicht mit von des auf für fur dem ein eine sich auch als werden wird zu im",
    "fra": "le les des est dans pour que une par sur pas qui du au avec sont la et ne ce",
    "spa": "el los las del que una por con para es se como su al la en de no lo",
    "ita": "il di che della per un una non con sono del alla gli nel la dei le si da",
    "nld": "de het een van en dat niet met voor zijn op te aan er ook wordt bij door is",
    "por": "os as do da em que uma para com não nao por dos das ao na no se mais",
    "pol": "w na z do się sie nie jest że ze oraz od przez dla jak po o i",
}.items()}
_ENOUGH_WORDS, _FREQUENT_SHARE = 40, 0.15


class Line(NamedTuple):
    start: int  # In characters of the page.
    left: int  # The place on the page, in thousandths of its width and height, from the top left.
    top: int
    right: int
    bottom: int
    certainty: int  # In hundredths.


class Seen(NamedTuple):
    """What is known of the picture of one page."""

    text: str = ""
    certainty: float = 0.0
    lines: list[Line] = []
    phrases: int = 0  # That were taken out.
    held: bool = False  # Whether screening holds it back.
    reader: str = ""  # The program that read these words.
    language: str = ""  # That Tesseract read it in.
    looks_like: str = ""  # The language that its words seem to be in, if it's another one.
    reason: str = ""  # Why nothing was read the last time. Without a text and a reason, the page is empty.
    tries: int = 0  # Runs in a row in which it could not be read.
    asked: str = ""  # The setting in which it was read or tried the last time.
    doubtful: list[tuple[int, int]] = []  # The places of words that the program was very unsure of. They are only needed for masking.

    @property
    def failed(self) -> bool:
        return self.reason not in ("", NO_WORDS)

    @property
    def waits(self) -> bool:
        return 0 < self.tries < TRIES

    @property
    def kind(self) -> str:
        return kind_of(self.asked, self.tries)


def setting(way: str, languages: str) -> str:
    return f"{way} {languages}"


def kind_of(asked: str, tries: int) -> str:
    """How a page was settled. A shelf counts its pages by this."""
    return f"failed {asked}" if tries else asked


def fits(kind: str, wanted: str) -> bool:
    """Whether a page that was settled like this need not be read again in the setting ``wanted``."""
    if kind.startswith("failed "):
        return kind == f"failed {wanted}"
    (way, _, language), (asked, _, languages) = kind.partition(" "), wanted.partition(" ")
    return way in (CAREFUL, asked) and language in ("", languages)


def joined(before: Seen | None, now: Seen) -> Seen:
    """A page after it was read once more. Its text is only given up for another one."""
    if now.failed and not now.tries:
        # A file that nobody may open now says nothing about its pages, so that is no other try.
        now = now._replace(tries=before.tries + (now.reason != GONE) if before and before.failed and before.asked == now.asked else 1)
    if before and before.text and (now.failed or not now.text):
        return before._replace(asked=now.asked, tries=now.tries, reason=now.reason if now.failed else "")
    return now


def tool() -> str | None:
    return shutil.which("tesseract")


def chosen_languages() -> str:
    return os.environ.get("JR_SCAN_LANGUAGES") or "eng"


def best_way() -> str:
    return CAREFUL if scan_reader_installed() else QUICK


def careful_tools() -> list[str]:
    """darkline and the folder of its models. Both are checked here once, and not again for each page."""
    return [str(resolve_darkline_binary()), str(scan_models_folder().resolve())]


def problem(way: str, languages: str) -> str:
    """Why pictures can't be read in this way on this computer, or nothing."""
    if way == CAREFUL:
        return "" if scan_reader_installed() else "Darkline or its models for scanned pages are not installed."
    if (program := tool()) is None:
        return "Tesseract is not installed."
    done = subprocess.run([program, "--list-langs"], capture_output=True, text=True, timeout=10, check=False)
    missing = set(languages.split("+")) - set(done.stdout.split("\n"))
    return f"Tesseract has no data for {', '.join(sorted(missing))}." if missing else ""


def works(careful: list[str] | None, languages: str) -> bool:
    """Whether the program can look at an empty page. When it can't, the pages are not at fault."""
    try:
        if careful:
            import pypdfium2 as pdfium

            with tempfile.TemporaryDirectory() as folder, pdfium.PdfDocument.new() as file:
                file.new_page(200, 200).close()
                file.save(path := Path(folder) / "empty.pdf")
                _carefully(careful, path, 1)
        else:
            import numpy as np

            _look(np.full((200, 200), 255, "uint8"), time.monotonic() + _CAREFUL_SECONDS, languages)
    except _NOT_READ:
        return False
    return True


_NOT_READ = (OSError, ValueError, LookupError, TypeError, RuntimeError, subprocess.SubprocessError)


def why(error: BaseException) -> str:
    if isinstance(error, subprocess.TimeoutExpired):
        return SLOW
    if isinstance(error, MemoryError):
        return FULL
    if isinstance(error, FileNotFoundError | PermissionError):
        return GONE
    return DAMAGED if isinstance(error, RuntimeError | ValueError) else STOPPED  # The first is what PDFium gives.


def read_page(path: Path, number: int, careful: list[str] | None = None, languages: str | None = None) -> Seen:
    """Page ``number``, counted from 1. Raises when it can't be read.

    ``careful``: what ``careful_tools`` gave. Tesseract still reads the pages that darkline can't, or isn't sure of. A page that is
    upside down is one of them.
    """
    until, languages = time.monotonic() + PAGE_SECONDS, languages or chosen_languages()
    failed = ""
    if not careful:
        seen = _quickly(path, number, until, languages)
    else:
        try:
            seen = _carefully(careful, path, number)
        except _NOT_READ as error:
            if not tool():
                raise
            seen, failed = _quickly(path, number, until, languages), why(error)
        if not failed and seen.certainty < LOW_CERTAINTY[DARKLINE] and tool():
            with suppress(*_NOT_READ):
                seen = max(seen, _quickly(path, number, until, languages), key=lambda one: one.certainty)
    if seen.reader == TESSERACT:
        seen = seen._replace(language=languages, looks_like=_looks_like(seen.text, languages))
    return seen._replace(reason=failed or ("" if seen.text else _without_words(path, number)))


def _looks_like(text: str, languages: str) -> str:
    """Another language than those that the page was read in, when its frequent words say so."""
    found = re.findall(r"[^\W\d_]+", text.casefold())
    counts = Counter({name: sum(word in frequent for word in found) for name, frequent in _FREQUENT.items()})
    known = [counts[name] for name in languages.split("+") if name in _FREQUENT]
    (best, count), = counts.most_common(1)
    if not known or len(found) < _ENOUGH_WORDS or count < _FREQUENT_SHARE * len(found) or count < 2 * max(known):
        return ""
    return best


def _without_words(path: Path, number: int) -> str:
    """Why there is no text: nothing for an empty page. Raises when the page only seems empty, because its picture can't be drawn."""
    import pypdfium2 as pdfium

    with pdfium.PdfDocument(path) as file:
        page = file[number - 1]
        width, height = page.get_size()
        if _has_ink(page.render(scale=(_SMALL_PICTURE / (width * height)) ** 0.5, grayscale=True).to_numpy()):
            return NO_WORDS
        for picture in page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE], max_depth=3):
            width, height = picture.get_px_size()
            if width * height > _LARGEST_PICTURE or _has_ink(dots := picture.get_bitmap().to_numpy()):
                raise ValueError("a picture that is not drawn")
            if dots.min() == dots.max() and _FAX.intersection(picture.get_filters()) and len(picture.get_data()) > _MOST_FOR_NOTHING:
                raise ValueError("a picture that is not drawn")
    return ""


def _has_ink(picture: Any) -> bool:
    import numpy as np

    step = max(1, int((picture.shape[0] * picture.shape[1] / _SMALL_PICTURE) ** 0.5))
    picture = picture[::step, ::step].astype("float32")
    grey = picture if picture.ndim == 2 else picture[:, :, :3].mean(axis=2)
    return bool((np.abs(grey - np.median(grey)) > 50).mean() > _INK)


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
    doubtful: list[tuple[int, int]] = []
    at = letters = 0
    sure = 0.0
    for line in page["lines"]:
        found = [(" ".join(word["text"].split()), float(word["confidence"])) for word in line["words"]]
        count = sum(len(word) for word, _ in found)
        if not count:
            continue
        of_line = sum(len(word) * certainty for word, certainty in found)
        text = " ".join(word for word, _ in found if word)
        place = at
        for word, certainty in found:
            if word and certainty < VERY_UNSURE[DARKLINE]:
                doubtful.append((place, place + len(word)))
            place += len(word) + bool(word)
        left, top, right, bottom = (min(1000, max(0, round(1000 * side / whole))) for side, whole in zip(line["bbox"], size, strict=True))
        lines.append(Line(at, left, top, right, bottom, int(100 * of_line / count)))
        parts.append(text)
        at += len(text) + 1
        letters, sure = letters + count, sure + of_line
    seen = Seen("\n".join(parts), sure / letters if letters else 0.0, lines, reader=DARKLINE, doubtful=doubtful)
    return seen if _usable(seen) else Seen()


def _quickly(path: Path, number: int, until: float, languages: str) -> Seen:
    picture = _draw(path, number)
    best = _look(picture, until, languages)
    if best.certainty < _TURNED and len(best.text.split()) >= _TURNED_WORDS:
        for quarters in (1, 3, 2):
            turned = _look(_turn(picture, quarters), until, languages)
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


def _look(picture: Any, until: float, languages: str) -> Seen:
    height, width = picture.shape
    done = subprocess.run(
        [tool() or "tesseract", "-", "-", "-l", languages, "--dpi", str(_DOTS), "tsv"], capture_output=True, check=True,
        input=b"P5 %d %d 255\n" % (width, height) + picture.tobytes(), timeout=max(0.1, until - time.monotonic()),
        env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    parts: list[str] = []
    lines: list[Line] = []
    doubtful: list[tuple[int, int]] = []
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
        if certainty < 100 * VERY_UNSURE[TESSERACT]:
            doubtful.append((at, at + len(word)))
        at += len(word)
        in_line, sure_of_line = in_line + len(word), sure_of_line + len(word) * certainty
        letters, sure = letters + len(word), sure + len(word) * certainty
        lines[-1] = Line(lines[-1].start, *box, int(sure_of_line / in_line))
    return Seen("".join(parts), sure / letters / 100 if letters else 0.0, lines, reader=TESSERACT, doubtful=doubtful)


# What was read of a file whose other pages are still to be read. One line for each page.


def seen_of(found: list[Any]) -> Seen:
    """What a reader gave. A page can have taken it over, so everything is checked before it is used."""
    text, certainty, lines, phrases, held, reader, language, looks_like, reason, tries, asked, _ = found
    if reader not in ("", DARKLINE, TESSERACT) or reason not in _REASONS or looks_like not in ("", *_FREQUENT):
        raise ValueError("an answer that can't be")
    return Seen(str(text), float(certainty), [Line(*map(int, line)) for line in lines], int(phrases), bool(held), reader, str(language), looks_like,
                reason, int(tries), str(asked))


def pages_in(ranges: str) -> list[int]:
    """ "2-4, 9" as [2, 3, 4, 9]."""
    spans = (span.partition("-") for span in ranges.split(", ") if span)
    return list(islice((number for first, _, last in spans for number in range(int(first), int(last or first) + 1)), MOST_PAGES))


def kept(path: Path) -> dict[int, Seen]:
    """The pages that were read so far."""
    found: dict[int, Seen] = {}
    try:
        rows = path.read_bytes().split(b"\n")[:-1]  # The last one may have been cut off.
    except FileNotFoundError:
        return found
    for row in rows:
        number, seen = json.loads(row)
        found[number] = joined(found.get(number), seen_of(seen))
    return found
