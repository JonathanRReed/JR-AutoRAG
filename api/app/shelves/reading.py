"""One file to text, passages and words, in a process of its own.

A file from outside can hang a reader, eat all memory or crash it. So a small worker makes a copy of itself for each file,
with a cap on memory and time and without a network, and only takes the result. The checks for hidden orders to a model and
the masking of personal data happen here too, so that nothing else ever sees the unchecked text.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

from ..agent.fold import _NO_BLANKS
from ..core.contextual_enrichment import ContextualEnricher
from ..core.pdf_pages import FULL_PAGE_CHARACTERS, LARGE_PICTURE_PIXELS, PdfPage, is_garbled, page_ranges, \
    readable_characters, tidy_text_layers
from ..core.pii_detector import mask_texts
from ..core.screening_findings import collected
from ..core.words import words
from . import findings
from .misread import as_meant, beside, mask_misread
from .scanning import MOST_PAGES, PAGE_SECONDS, SLOW, Line, Seen, kept, read_page, why

LARGEST_FILE = 350_000_000
LONGEST_TEXT = 40_000_000
MEMORY = 1_500_000_000
_READ_SECONDS = 25  # Until the text is out of the file.
_MOST_SECONDS = 300  # With the checks, which take longer the longer the text is.
_CHECKS = 5  # So many times the checks go through the text of a file that a person looks at.
_HELPER_SECONDS = 10
FIRST_PAGES = 3
_LONGEST_PASSAGE = 900
_EDGE_WORDS = 12

TEXT_TYPES = frozenset({"txt", "md", "markdown", "csv", "json", "html", "htm", "eml"})
# Read by small programs that are not part of the app, when they are installed.
HELPERS = {"doc": "antiword", "ppt": "catppt"}
MARKDOWN = ("md", "markdown")
TYPES = TEXT_TYPES | {"pdf", "docx", "xlsx", "pptx", "xls", *HELPERS}

# What the rules of today say about a text that is on the shelf already. ``again``: its file has to be read once more.
FINE, HELD, AGAIN = "fine", "held", "again"

# What became of a file. ``part``: only its first pages are read so far.
READY, PART, WAITING, SCAN, EMPTY, WITHHELD, FAILED = STATES = ("ready", "part", "waiting", "scan", "empty", "withheld", "failed")


class CantRead(Exception):
    """Why a file gave no text, in words that a person can use. Counted by these words, so nothing about the file is in them."""


class OutOfTime(BaseException):
    """Not an ``Exception``, because the libraries that read a file catch those and go on."""


# These can be different the next time, so an update tries again.
_NO_RIGHT, _DISK, _GONE, _NOT_INSTALLED = "no right to open the file", "the disk or the network gave an error", "gone before it was read", "is not installed"


def worth_another_try(reason: str) -> bool:
    return reason in (_NO_RIGHT, _DISK, _GONE) or reason.endswith(_NOT_INSTALLED)


class Passage(NamedTuple):
    start: int  # In characters of the text.
    at: int  # In bytes of the text.
    bytes: int
    letters: int


_PASSAGE = struct.Struct("<IIHH")


class Reading(NamedTuple):
    """What is kept of one file."""

    about: dict[str, Any]
    text: bytes
    passages: list[Passage]
    words: list[str]
    edges: list[str]  # The words on both sides of the cut behind each passage, for words that stand together across it.


# Files to pages


class _Pages(NamedTuple):
    kind: str  # page, slide or sheet, or nothing when the file has none.
    parts: list[tuple[int | str, str]]
    title: str = ""
    labels: dict[int, str] = {}
    unread: list[int] = []  # Pages without text, as far as is known.
    to_scan: list[int] = []  # Pages whose picture has to be read. Some of them have a little text, or a broken one.
    seen: dict[int, tuple[int, Seen]] = {}  # What was read from the picture of a page, and where it begins there, behind the typed text.
    lost: dict[str, list[int]] = {}  # Pages whose picture gave nothing, by the reason.
    total: int = 0
    engine: str = ""
    left_out: list[str] = []  # What was not read, one sentence each.


# These notes of the readers say nothing about text that is missing.
_NOTHING_MISSING = re.compile(r" is hidden$| is empty$|^Spreadsheet styles| was not read again$| encoding was guessed$|^Unknown charset|"
                              r" more than one sender$| no readable text|^\d+ hidden parts? |^\d+ images? ")


def _missing(notes: list[str]) -> list[str]:
    return [note for note in notes if not _NOTHING_MISSING.search(note)]


# Inside a word: a sign or a digit between letters, a capital behind a small letter, five consonants or three equal letters.
_ODD = re.compile(r"[^\W\d_][^\w\s'\u2019.,/&@:;()\u2010-\u2014-][^\W\d_]|[a-z][0-9][a-z]|[a-z][A-Z]|(?i:[bcdfghjklmnpqrstvwxz]{5})|(?i:([a-z])\1\1)")
_LATIN_WORD = re.compile(r"[A-Za-z\u00c0-\u024f](?:\S*[^\W_])?")
_SHORT_WORDS = frozenset("aàeéiouwyz")  # Capital letters stand alone in names, lists and formulas.
_BROKEN_SHARE, _BROKEN_WORDS = 0.2, 20


def _looks_broken(text: str) -> bool:
    """Whether many words of a page can't be right, as in a text that a poor program once read from the picture."""
    found = _LATIN_WORD.findall(text)
    odd = sum(word.islower() and word not in _SHORT_WORDS if len(word) == 1 else _ODD.search(word) is not None for word in found)
    return len(found) >= _BROKEN_WORDS and odd > _BROKEN_SHARE * len(found)


def has_little_text(text: str) -> bool:
    """Whether it's worth to look for a picture on a page with this text."""
    return readable_characters(text) < FULL_PAGE_CHARACTERS or _looks_broken(text)


def _pdf(path: Path, content: bytes | None, first: bool) -> _Pages:
    import pypdfium2 as pdfium

    pages: list[PdfPage] = []
    labels: dict[int, str] = {}
    scans: list[int] = []
    poor: list[int] = []  # Pages with little or broken text that are mostly a picture.
    title, total, problem = "", 0, "damaged PDF"
    try:
        with pdfium.PdfDocument(path if content is None else content) as file:
            title, total = file.get_metadata_value("Title") or "", len(file)
            for place in range(min(total, FIRST_PAGES) if first else total):
                page = PdfPage(place + 1, engine="pdfium")
                pages.append(page)
                try:
                    source = file[place]
                    layer = source.get_textpage()
                    page.text = _clean(layer.get_text_bounded())
                    layer.close()
                    if has_little_text(page.text):
                        sizes = [one.get_px_size() for one in source.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE], max_depth=3)]
                        if sizes and not page.text.strip():
                            scans.append(page.number)
                        elif sum(width * height for width, height in sizes) >= LARGE_PICTURE_PIXELS:
                            poor.append(page.number)
                    source.close()
                    label = (file.get_page_label(place) or "").strip()[:40]
                    if label and label != str(page.number):
                        labels[page.number] = label
                except pdfium.PdfiumError:
                    page.failed = True
    except pdfium.PdfiumError as error:
        pages = []
        if "assword" in str(error):
            raise CantRead("PDF protected with a password") from None
    engine = "pdfium"
    if not any(page.text.strip() for page in pages) and (tool := shutil.which("pdftotext")):
        until = ["-l", str(FIRST_PAGES)] if first else []
        done = _helper([tool, "-enc", "UTF-8", *until, str(path), "-"])
        texts = done.decode("utf-8", "replace").split("\f")[:-1] if done else []
        if any(text.strip() for text in texts) or texts and not pages:
            pages = [PdfPage(number, _clean(text), engine="poppler") for number, text in enumerate(texts, 1)]
            engine, total = "poppler", max(total, len(texts))
            scans = [number for number in scans if number > len(texts) or not texts[number - 1].strip()]
            poor = []
    if not pages:
        raise CantRead(problem)
    for page in pages:
        if page.failed or is_garbled(page.text):  # Signs that nobody can read. The page has to be read as a picture.
            page.text = ""
            scans.append(page.number)
    tidy_text_layers(pages)
    return _Pages("page", [(page.number, page.text) for page in pages], title, labels, sorted(set(scans)), sorted({*scans, *poor}), {}, {}, total, engine)


def _with_pictures(pages: _Pages, pictures: dict[int, Seen], redact: bool) -> _Pages:
    """Put what was read from the picture of a page behind the text that is typed on it, without the lines that are typed as well."""
    parts: list[tuple[int | str, str]] = []
    seen: dict[int, tuple[int, Seen]] = {}
    for number, text in pages.parts:
        one = pictures.get(number) if isinstance(number, int) else None
        if one and one.text:
            typed = text.strip("\n") if text.strip() else ""
            if (more := beside(one, mask_texts(typed)[0] if redact else typed)).text:
                at = len(typed) + 2 if typed else 0
                text, seen[number] = f"{typed}\n\n{more.text}" if typed else more.text, (at, more)
        parts.append((number, text))
    lost: dict[str, list[int]] = {}
    for number, one in sorted(pictures.items()):
        if one.reason and not one.text and not one.waits:
            lost.setdefault(one.reason, []).append(number)
    settled = {number for number, one in pictures.items() if not one.waits}
    unread = {number for number in pages.unread if number not in settled and not (number in pictures and pictures[number].text)}
    to_scan = sorted({*pages.to_scan, *pictures} - settled)[:max(0, MOST_PAGES - len(settled))]
    return pages._replace(parts=parts, seen=seen, lost=lost, unread=sorted(unread.union(*lost.values())), to_scan=to_scan)


# PDFium puts this sign where a word is broken at the end of a line.
_BROKEN = re.compile("(?:\x02|\ufffe)(?:\r?\n)?")


def _clean(text: str) -> str:
    return _BROKEN.sub("-\n", text).replace("\r\n", "\n").replace("\r", "\n")


def _helper(command: list[str]) -> bytes:
    try:
        done = subprocess.run(command, capture_output=True, timeout=_HELPER_SECONDS, stdin=subprocess.DEVNULL, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return b""
    return done.stdout if done.returncode == 0 else b""


def _old_office(path: Path, kind: str) -> _Pages:
    name = HELPERS[kind]
    tool = shutil.which(name)
    if tool is None:
        raise CantRead(f"old Office file (.{kind}): {name} {_NOT_INSTALLED}")
    done = _helper([tool, *(["-m", "UTF-8.txt", "-w", "0"] if name == "antiword" else ["-d", "utf-8"]), str(path)])
    if not done:
        raise CantRead(f"damaged file (.{kind})")
    text = done.decode("utf-8", "replace")
    if kind == "doc":
        return _Pages("", [(1, _clean(text))], engine=name)
    return _Pages("slide", list(enumerate(map(_clean, text.split("\f")), 1)), engine=name)


def _old_sheets(content: bytes) -> _Pages:
    from python_calamine import CalamineWorkbook

    parts: list[tuple[int | str, str]] = []
    with CalamineWorkbook.from_filelike(io.BytesIO(content)) as book:
        for name in book.sheet_names:
            sheet = book.get_sheet_by_name(name)
            if sheet.total_width * sheet.total_height > 5_000_000:
                raise CantRead("sheet with more than 5 million cells")
            rows = (" | ".join(" ".join(_cell(value).split()) for value in row).rstrip(" |") for row in sheet.iter_rows())
            parts.append((name, "\n".join(row for row in rows if row)))
    return _Pages("sheet", parts, engine="calamine")


def _cell(value: Any) -> str:
    return str(int(value)) if isinstance(value, float) and value.is_integer() and abs(value) < 1e15 else str(value)


def _office_title(content: bytes, kind: str) -> str:
    """The title that is saved inside the file."""
    try:
        if kind in ("docx", "pptx", "xlsx"):
            import zipfile

            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                found = re.search(rb"<dc:title>([^<]{1,2000})</dc:title>", archive.read("docProps/core.xml")[:100_000])
            from html import unescape

            return unescape(found[1].decode("utf-8", "replace")) if found else ""
    except Exception:
        return ""  # A file without one, or with a damaged one. The text decides whether the file can be read.
    return ""


def _open(path: Path, kind: str, content: bytes | None, first: bool) -> _Pages:
    from ..core.office_text import _decode_bytes, extract_docx_text, extract_eml_text, extract_html_text, extract_pptx_text, extract_xlsx_text

    if content is not None and content.startswith(b"%PDF-"):
        kind = "pdf"
    if kind == "pdf":
        return _pdf(path, content, first)
    if kind in HELPERS and not (content or b"").startswith(b"PK"):
        return _old_office(path, kind)
    if content is None:
        raise ValueError("only a PDF can be read in part")
    if kind == "xls" and not content.startswith(b"PK"):
        return _old_sheets(content)
    parts: list[tuple[int | str, str]] = []
    kind = {"doc": "docx", "ppt": "pptx", "xls": "xlsx"}.get(kind, kind)
    title = _office_title(content, kind)
    if kind == "docx":
        import docx

        from ..core.archive_safety import validate_docx_archive

        validate_docx_archive(content)
        text = extract_docx_text(content, docx)
        if not text.strip():
            _check_word_file(content)
        return _Pages("", [(1, text)], title, engine="python-docx")
    if kind == "xlsx":
        notes = extract_xlsx_text(content, parts)[1]
        return _Pages("sheet", parts, title, engine="openpyxl", left_out=_missing(notes))
    if kind == "pptx":
        notes = extract_pptx_text(content, parts)[1]
        return _Pages("slide", parts, title, engine="python-pptx", left_out=_missing(notes))
    if kind == "eml":
        text, notes = extract_eml_text(content)
        return _Pages("", [(1, text)], engine="email", left_out=_missing(notes))
    if kind in ("html", "htm"):
        text, notes = extract_html_text(content)
        return _Pages("", [(1, text)], engine="html", left_out=_missing(notes))
    text = _decode_bytes(content)[0].replace("\r\n", "\n")
    if "\0" in text[:10_000]:
        raise CantRead("not a text file, although its name says so")
    if kind in MARKDOWN:
        from ..core.markdown_text import strip_markdown

        text = strip_markdown(text)
    return _Pages("", [(1, text)], engine="text")


def _check_word_file(content: bytes) -> None:
    """The reader gives no text for a damaged file either. This gives an error."""
    import zipfile
    from xml.etree import ElementTree

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        ElementTree.fromstring(archive.read("word/document.xml"))


# Pages to what is kept


def sha256_of(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _no_link(path: Path) -> None:
    if os.path.realpath(path) != str(path):
        raise FileNotFoundError(path)  # A link has taken its place.


class _Shown(NamedTuple):
    text: str
    name: str
    title: str
    spans: list[tuple[int | str, int, int]]
    pages: _Pages

    def beside(self) -> list[str]:
        return [self.title, *(part for part, *_ in self.spans if isinstance(part, str)), *self.pages.labels.values(), *self.pages.left_out]


def _masked(text: str, name: str, title: str, spans: list[tuple[int | str, int, int]], pages: _Pages) -> _Shown:
    """All that is shown of a file with its personal data masked. A value in one part is masked in all, and every place stays where it is."""
    text, name, title, *rest = mask_texts(text, name, *_Shown(text, name, title, spans, pages).beside())
    shown = iter(rest)
    spans = [(next(shown) if isinstance(part, str) else part, start, end) for part, start, end in spans]
    labels = {number: next(shown) for number in pages.labels}
    return _Shown(text, name, title, spans, pages._replace(labels=labels, left_out=[*shown]))


def _screened(text: str, name: str, others: Iterable[str], markdown: bool) -> tuple[str, int, bool]:
    """The text without the phrases that the app takes out, how many those are, and whether the file has to be held back.

    ``others``: what else is shown of the file, such as the names of its sheets.
    """
    from ..core.source_screening import scan_document_text, screen_submitted_text

    found = screen_submitted_text(text, name, markdown)
    held = found.held or found.text != text and scan_document_text(found.text, name, markdown).detected
    if not held and (beside := "\n\n".join(dict.fromkeys(filter(None, others)))):
        held = screen_submitted_text(beside, name, False).held
    return found.text, len(found.guard_runs[0]), held


def read(path: Path, name: str, kind: str, *, redact: bool, first: bool = False, pictures: dict[int, Seen] | None = None,
         released: bool = False, look: bool = False) -> Reading:
    """``name`` is the path below the folder. With ``first``, only the first pages of a PDF, without reading the rest of the file.

    ``pictures``: what is known of the pictures of its pages. ``released``: a person has released the file. Then a text that is held back
    comes with all that was found in it, and the caller decides whether the release holds for that. ``look``: only what a person is shown.
    """
    _no_link(path)
    if path.stat().st_size > LARGEST_FILE:
        raise CantRead(f"larger than {LARGEST_FILE // 1_000_000} MB")
    content = None if first and kind == "pdf" else path.read_bytes()
    about: dict[str, Any] = {"sha256": hashlib.sha256(content).hexdigest() if content is not None else ""}  # Of the whole file.
    pages = _with_pictures(_open(path, kind, content, first), pictures or {}, redact)
    del content
    text, spans = _join(pages)
    if len(text) > LONGEST_TEXT:
        raise CantRead(f"more than {LONGEST_TEXT // 1_000_000} million letters")
    _allow_more_time(len(text))
    markdown = kind in MARKDOWN
    title = " ".join(pages.title.split())[:500]
    beside = _Shown(text, name, title, spans, pages).beside()
    checked, phrases, flagged = _screened(text, name, beside, markdown)
    held_pages = {number for number, one in (pictures or {}).items() if one.held}
    flagged = flagged or bool(held_pages)
    shown = _masked(text, name, title, spans, pages) if redact else _Shown(text, name, title, spans, pages)
    if flagged and (released or look):
        _allow_more_time(_CHECKS * len(text))
        parts = findings.Parts(name, text, [*filter(None, beside)])
        whole, (_, at, *_) = parts.whole()
        with collected() as words_found:
            findings.check_all(parts, markdown)
        found = about["found"] = findings.places(whole, words_found, [
            (at + start + (pages.seen[page][0] if page in pages.seen else 0), at + end) for page, start, end in spans if page in held_pages])
        found["unknown"] += len(held_pages - {page for page, *_ in spans})
        found["left"] = findings.can_be_released(found) and findings.something_left(parts, found["places"], markdown, redact)
        if look:
            # With the very masks that answers have. Each is as long as what it hides, so the places are the same.
            about["blocks"] = findings.blocks(findings.Parts(shown.name, shown.text, [*filter(None, shown.beside())]).whole()[0], found["places"])
    about["redacted"] = shown.text != text
    if about["redacted"]:
        checked, phrases = findings.without_phrases(shown.text)
    if checked != shown.text:  # Every place behind a phrase that was taken out has moved.
        shown = shown._replace(text=checked, spans=[])
        if redact:
            shown = _masked(*shown)
            about["redacted"] |= shown.text != checked
    text, name, title, spans, pages = shown
    phrases += sum(one.phrases for _, one in pages.seen.values())
    about |= {"name": name, "title": title, "left_out": pages.left_out}
    complete = not first or kind != "pdf" or pages.total <= FIRST_PAGES
    if complete and not about["sha256"]:
        about["sha256"] = sha256_of(path)
    about |= {
        "state": WITHHELD if flagged and not released else READY if text.strip() else SCAN if pages.unread else EMPTY,
        "places": [pages.kind, spans, pages.labels] if pages.kind and spans else None, "pages": pages.total,
        "unread": page_ranges(pages.unread), "unread_pages": len(pages.unread), "engine": pages.engine, "phrases": phrases,
        "to_scan": page_ranges(pages.to_scan), "to_scan_pages": len(pages.to_scan), "scanned_pages": len(pages.seen),
        "lost": {reason: page_ranges(numbers) for reason, numbers in pages.lost.items()},
        "readers": {number: [one.reader, int(100 * one.certainty), one.language, one.looks_like, one.reason, one.tries, one.asked]
                    for number, one in (pictures or {}).items()},
        "scans": {number: [at, one.lines] for number, (at, one) in pages.seen.items()} if spans else None,
        "letters": len(text), "first_page": spans[0][2] if spans else 0, "hash_headings": not markdown,
    }
    if about["state"] == READY and not complete:
        about["state"] = PART
    elif about["state"] in (SCAN, EMPTY) and not complete:
        about["state"] = WAITING  # Its text may begin on a later page.
    if about["state"] not in (READY, PART):
        return Reading(about | {"letters": 0, "places": None}, b"", [], [], [])
    starts, titles = ContextualEnricher()._index_headings(text, hash_headings=not markdown)
    about["headings"] = [starts, titles]
    passages = []
    encoded = text.encode("utf-8", "replace")
    letters = bytes_ = 0
    # No passage holds typed and read words, so that a result is either the one or the other.
    parted = []
    for name, start, end in spans:
        at = pages.seen[name][0] if name in pages.seen else 0
        parted += [(name, start, start + at), (name, start + at, end)] if at else [(name, start, end)]
    for start, end in _cut(text, parted):
        bytes_ += len(text[letters:start].encode("utf-8", "replace"))
        size = len(text[start:end].encode("utf-8", "replace"))
        passages.append(Passage(start, bytes_, size, end - start))
        letters, bytes_ = end, bytes_ + size
    about["text_sha256"] = hashlib.sha256(encoded).hexdigest()
    return Reading(about, encoded, passages, *words_of(text, passages))


def words_of(text: str, passages: list[Passage]) -> tuple[list[str], list[str]]:
    """What the word index gets for each passage: its words, and those on both sides of its end."""
    ends = [(one.start, one.start + one.letters) for one in passages]
    return ([" ".join(index_words(text, start, end)) for start, end in ends],
            [" ".join(_edge(text, end)) if end < len(text) else "" for _, end in ends])


def _join(pages: _Pages) -> tuple[str, list[tuple[int | str, int, int]]]:
    parts, spans, at = [], [], 0
    for name, text in pages.parts:
        text = text.strip("\n")
        if not text.strip():
            continue
        if parts:
            parts.append("\n\n")
            at += 2
        spans.append((name, at, at + len(text)))
        parts.append(text)
        at += len(text)
    return "".join(parts), spans if pages.kind else []


def _cut(text: str, spans: Iterable[tuple[Any, int, int]]) -> Iterator[tuple[int, int]]:
    """Passages of up to 900 letters that never cross a page, without blanks at their ends."""
    for low, high in [(start, end) for _, start, end in spans] or [(0, len(text))]:
        start = low
        while start < high:
            end = min(high, start + _LONGEST_PASSAGE)
            if end < high:
                blank = max(text.rfind(" ", start + 630, end), text.rfind("\n", start + 630, end))
                end = blank + 1 if blank > start else end
            first, last = start, end
            while first < last and text[first].isspace():
                first += 1
            while last > first and text[last - 1].isspace():
                last -= 1
            if first < last:
                yield first, last
            start = end


_UNSEEN = re.compile("[\u200b\u200e\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")  # Without them the letters beside them are one word.
_APART = re.compile(f"({_NO_BLANKS.pattern})\\s+(?=({_NO_BLANKS.pattern}))")  # Chinese and Japanese words go on behind a blank.
_BROKEN_WORD = re.compile("(?<![^\\W_])([^\\W_]+)[-\u00ad\u2010\u2011][ \t]*\n\\s*([^\\W_]+)")


def index_words(text: str, start: int, end: int) -> list[str]:
    """The words of a passage. One that is broken at the end of a line counts whole as well, also when its rest comes behind the passage."""
    part = text[start:end]
    if part.isascii():
        found = words(part)
    else:
        found = words(_UNSEEN.sub("", part))
        for match in _APART.finditer(text, start, end):
            found += words(match[1] + match[2])
    if "\n" in text[start:end + 80] and any(sign in part for sign in "-\u00ad\u2010\u2011"):
        # Try only the first letter of each run. A passage can start
        # inside a word, so its first letter must still count as a start.
        for match in _BROKEN_WORD.finditer(text[start:end + 80]):
            if match.start() < len(part):
                found += words(match[1] + match[2])
    return found


def _edge(text: str, cut: int) -> list[str]:
    low, high = max(0, cut - 200), min(len(text), cut + 200)
    around = text[low:high]
    before, after = (words(_UNSEEN.sub("", part)) for part in (text[low:cut], text[cut:high]))
    more: Iterable[str] = ()
    if not around.isascii() or not text[cut].isspace() or "-" in around:
        # What only the text on both sides together has: a word that the cut splits, or one that goes on behind a line break.
        more = Counter(index_words(text, low, high)) - Counter(before) - Counter(after)
    return list(dict.fromkeys([*before[-_EDGE_WORDS:], *more, *after[:_EDGE_WORDS]]))


# The worker


def _allow_more_time(letters: int) -> None:
    if signal.getsignal(signal.SIGALRM) is not signal.SIG_DFL:
        signal.alarm(min(_MOST_SECONDS, _READ_SECONDS + letters // 200_000))


def _in_time(*_: Any) -> None:
    signal.alarm(5)  # In case that somebody catches this one all the same.
    raise OutOfTime


def pack(reading: Reading) -> Iterator[bytes]:
    head = json.dumps(reading.about, ensure_ascii=True).encode()
    held, edges = ("\n".join(part).encode("utf-8", "replace") for part in (reading.words, reading.edges))
    passages = b"".join(_PASSAGE.pack(*passage) for passage in reading.passages)
    yield struct.pack("<5I", *(len(part) for part in (head, reading.text, passages, held, edges)))
    yield from (head, reading.text, passages, held, edges)


def unpack(data: bytes) -> Reading:
    """The reader may have been taken over by a file, so everything is checked before it is used."""
    sizes = struct.unpack_from("<5I", data)
    if sum(sizes) + 20 != len(data):
        raise ValueError("a result of the wrong length")
    parts, at = [], 20
    for size in sizes:
        parts.append(data[at:at + size])
        at += size
    head, text, passages, held, edges = parts
    about = json.loads(head)
    found = [Passage(*one) for one in _PASSAGE.iter_unpack(passages)]
    if len(found) > 1 and any(a.at + a.bytes > b.at for a, b in zip(found, found[1:], strict=False)):
        raise ValueError("passages out of order")
    reading = Reading(about, text, found, held.decode().split("\n") if found else [], edges.decode().split("\n") if found else [])
    text.decode()
    if about["state"] not in STATES or len(reading.words) != len(found) or len(reading.edges) != len(found) \
            or any(one.at + one.bytes > len(text) for one in found) or bool(found) != (about["state"] in (READY, PART)):
        raise ValueError("a result that can't be")
    return reading


def failed(name: str, reason: str) -> Reading:
    return Reading({"state": FAILED, "reason": reason, "name": name, "title": ""}, b"", [], [], [])


def _read_file(job: dict[str, Any]) -> bytes:
    return b"".join(pack(_reading(job, look=False)))


def _look_closely(job: dict[str, Any]) -> bytes:
    """What a person is shown of a file that is held back."""
    from ..core.source_screening import screening_rules

    about = _reading(job, look=True).about
    return json.dumps({"rules": screening_rules(), **{name: about.get(name) for name in ("state", "reason", "sha256", "to_scan", "phrases", "found", "blocks")}}).encode()


def _reading(job: dict[str, Any], *, look: bool) -> Reading:
    name, path = job["name"], Path(os.fsdecode(bytes.fromhex(job["path"])))
    try:
        pictures = kept(Path(job["pictures"])) if "pictures" in job else None
        reading = read(path, name, job["type"], redact=job["redact"], first=job["first"], pictures=pictures,
                       released=job.get("released", False), look=look)
    except CantRead as error:
        reading = failed(name, str(error))
    except OutOfTime:
        reading = failed(name, "took too long")
    except MemoryError:
        reading = failed(name, "needed too much memory")
    except FileNotFoundError:
        reading = failed(name, _GONE)
    except PermissionError:
        reading = failed(name, _NO_RIGHT)
    except OSError:
        reading = failed(name, _DISK)
    except Exception as error:
        reading = failed(name, f"damaged file (.{job['type']}, {type(error).__name__})")
    signal.alarm(0)
    if reading.about["state"] == FAILED and job["redact"]:
        reading.about["name"] = mask_texts(name)[0]
    return reading


def _read_picture(job: dict[str, Any]) -> bytes:
    """The words of one page. They are screened before they are masked, as the text of a file is."""
    path = Path(os.fsdecode(bytes.fromhex(job["path"])))
    try:
        _no_link(path)
        seen = read_page(path, job["page"], job["careful"], job["languages"])
    except OutOfTime:
        return json.dumps(Seen(reason=SLOW)).encode()
    except Exception as error:
        return json.dumps(Seen(reason=why(error))).encode()
    if seen.text:
        before = seen.text
        text, phrases, held = _screened_as_meant(before, job["name"])
        if job["redact"]:
            before = mask_misread(mask_texts(before)[0], seen.doubtful)
            text, phrases, _ = _screened_as_meant(before, job["name"])
        if text != before:  # The lines have moved. What is left is somewhere on the page.
            seen = seen._replace(lines=[Line(0, 0, 0, 1000, 1000, int(100 * seen.certainty))])
            text = mask_misread(mask_texts(text)[0], [(0, len(text))]) if job["redact"] else text
        seen = seen._replace(text=text, phrases=phrases, held=held)
    return json.dumps(seen._replace(doubtful=[])).encode()


def _screened_as_meant(text: str, name: str) -> tuple[str, int, bool]:
    """As ``_screened``, also for an order that was misread."""
    text, phrases, held = _screened(text, name, (), False)
    if not held and (meant := as_meant(text)) != text:
        checked, more, held = _screened(meant, name, (), False)
        text, phrases = (checked, phrases + more) if checked != meant else (text, phrases)
    return text, phrases, held


def _look_at_names(job: dict[str, Any]) -> bytes:
    """Names of files as they may be shown, and those that hold an order to a model."""
    from ..core.source_screening import scan_document_text

    signal.alarm(_MOST_SECONDS)
    names = job["names"]
    held = [place for place, name in enumerate(names) if scan_document_text("", name, False).detected]
    return json.dumps([mask_texts(*names) if job["redact"] else names, held]).encode()


def _have_little_text(job: dict[str, Any]) -> bytes:
    """Which of these PDFs have a page with little or broken text, from what is stored of them."""
    signal.alarm(_MOST_SECONDS)
    return json.dumps([any(has_little_text(text[start:end]) for _, start, end in (places or ("", []))[1] or [("", 0, len(text))])
                       for text, places in job["texts"]]).encode()


def _words_again(job: dict[str, Any]) -> bytes:
    signal.alarm(_MOST_SECONDS)
    return json.dumps([words_of(text, [Passage(*one) for one in passages]) for text, passages in job["texts"]]).encode()


def _screen_again(job: dict[str, Any]) -> bytes:
    """What the rules of today say about texts that were stored under other ones."""
    signal.alarm(_MOST_SECONDS)
    found = []
    for text, (name, markdown, others) in job["texts"]:
        checked, _, held = _screened(text, name, others, markdown)
        found.append(HELD if held else FINE if checked == text else AGAIN)
    return json.dumps(found).encode()


def _mask_again(job: dict[str, Any]) -> bytes:
    """The name and title that a file gets under the masking rules of today, or nothing when they leave all that is stored as it is.

    A file that lost phrases is always read again.
    """
    signal.alarm(_MOST_SECONDS)
    found = []
    for text, names in job["texts"]:
        masked = mask_texts(text, *names)
        found.append(None if masked == [text, *names] and findings.TAKEN_OUT not in text else masked[1:3])
    return json.dumps(found).encode()


_WORK = {"screen": _screen_again, "mask": _mask_again, "read": _read_file, "names": _look_at_names, "words": _words_again, "scan": _read_picture,
         "little": _have_little_text, "look": _look_closely}


def _seconds(job: dict[str, Any]) -> int:
    return PAGE_SECONDS + 5 if job["do"] == "scan" else _MOST_SECONDS


def _child(job: dict[str, Any], out: int) -> None:
    from .limits import cap, end_with_parent

    end_with_parent()
    os.setsid()
    cap(MEMORY, _seconds(job))
    signal.signal(signal.SIGALRM, _in_time)
    signal.alarm(PAGE_SECONDS if job["do"] == "scan" else _READ_SECONDS)
    data = _WORK[job["do"]](job)
    with os.fdopen(out, "wb") as pipe:
        pipe.write(data)


def _one(job: dict[str, Any]) -> bytes:
    """The result of a job, or nothing when a job other than reading a file went wrong."""
    from .limits import OUT_OF_MEMORY

    inside, out = os.pipe()
    child = os.fork()
    if not child:
        code = 1
        try:
            os.close(inside)
            _child(job, out)
            code = 0
        finally:
            os._exit(code)
    os.close(out)
    give_up = time.monotonic() + _seconds(job) + 15
    parts, late = [], False
    try:
        while not late:
            late = not select.select([inside], [], [], max(0.0, give_up - time.monotonic()))[0]
            if not late:
                if not (part := os.read(inside, 1 << 20)):
                    break
                parts.append(part)
    finally:
        os.close(inside)
        if late:
            os.killpg(child, signal.SIGKILL)
        status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    data = b"".join(parts)
    if job["do"] != "read":
        return b"" if status or late else data
    try:
        if not status and not late:
            unpack(data)
            return data
    except (ValueError, KeyError, TypeError, struct.error):
        pass
    reasons = {-signal.SIGXCPU: "took too long", -signal.SIGKILL: "took too long or needed too much memory", OUT_OF_MEMORY: "needed too much memory"}
    name = mask_texts(job["name"])[0] if job["redact"] else job["name"]
    return b"".join(pack(failed(name, "took too long" if late else reasons.get(status, "the reader crashed on it"))))


def main() -> int:
    """Read jobs from stdin, one JSON object per line, and write each result to stdout with its length in front."""
    from .limits import without_network

    jobs, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    if not without_network() and os.environ.get("JR_SHELF_ALLOW_NETWORK") != "1":
        print("This system can't close the network for the process that reads files. "
              "Set JR_SHELF_ALLOW_NETWORK=1 to read them anyway.", file=sys.stderr)
        return 3
    # Loaded once here, so that no copy has to do it again.
    import docx  # noqa: F401
    import numpy  # noqa: F401
    import pptx  # noqa: F401
    import pypdfium2  # noqa: F401
    import python_calamine  # noqa: F401

    from ..core import archive_safety, markdown_text, office_text, source_screening  # noqa: F401
    from ..core.prompt_guard import get_prompt_guard

    get_prompt_guard()  # Compile the phrases once before forking a reader for each file.
    words("Grüße")  # Makes its tables.
    out.write(b"ready\n")
    out.flush()
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)  # Some library prints what it thinks of a file.
    os.dup2(nowhere, 2)
    for line in jobs:
        data = _one(json.loads(line))
        out.write(struct.pack("<Q", len(data)) + data)
        out.flush()
    return 0


def packed(value: Any) -> bytes | None:
    return zlib.compress(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace")) if value else None


if __name__ == "__main__":
    raise SystemExit(main())
