"""Read a PDF one page at a time, and know which pages were not read.

A file can hold typed pages, scanned pages and blank pages. Each page is judged by
itself, so a typed cover cannot hide the scans behind it.
"""

from __future__ import annotations

import io
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

logger = logging.getLogger(__name__)

# About 630 x 630 pixels. Logos and icons are smaller; a scanned page is far larger.
LARGE_PICTURE_PIXELS = 400_000
# Letters drawn as shapes leave a long page program and no text. Rules and boxes are short.
DRAWN_PAGE_BYTES = 4_000
FULL_PAGE_CHARACTERS = 400
# The text layer holds the author's own characters, so what it gives is exact.
TEXT_LAYER_CONFIDENCE = 0.95

PageState = Literal["text", "ocr", "blank", "picture", "unread"]


@dataclass
class PdfPage:
    number: int
    text: str = ""
    picture_pixels: int = 0
    drawn: bool = False
    failed: bool = False
    state: PageState = "text"
    confidence: float = TEXT_LAYER_CONFIDENCE
    engine: str = "pypdf"


def readable_characters(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def is_garbled(text: str) -> bool:
    """A font without a character map gives symbols that nobody can read."""
    visible = sum(1 for ch in text if not ch.isspace())
    if not visible:
        return False
    lost = sum(1 for ch in text if ch == "\ufffd" or "\ue000" <= ch <= "\uf8ff")
    lost += sum(len(match) for match in re.findall(r"\(cid:\d+\)", text))
    return lost / visible > 0.2


def text_score(text: str) -> float:
    """0 to 1: how much a page's text looks like a page of text."""
    readable = readable_characters(text)
    if not readable or is_garbled(text):
        return 0.0
    visible = sum(1 for ch in text if not ch.isspace())
    return 0.5 * min(readable / FULL_PAGE_CHARACTERS, 1.0) + 0.5 * readable / visible


def needs_ocr(page: PdfPage, *, threshold: float, min_characters: int) -> bool:
    if page.failed or is_garbled(page.text):
        return True
    if not page.picture_pixels and not page.drawn:
        return False
    readable = readable_characters(page.text)
    score = text_score(page.text) * (0.5 if readable < min_characters else 1.0)
    return score < threshold or (page.picture_pixels >= LARGE_PICTURE_PIXELS and readable < FULL_PAGE_CHARACTERS)


def look_at_pages(reader: Any) -> list[PdfPage]:
    pages: list[PdfPage] = []
    for number, source in enumerate(reader.pages, 1):
        page = PdfPage(number)
        try:
            page.text = source.extract_text() or ""
        except Exception:
            logger.info("The text layer of PDF page %d could not be read", number, exc_info=True)
            page.failed = True
        if readable_characters(page.text) < FULL_PAGE_CHARACTERS:
            page.picture_pixels, page.drawn = _what_is_drawn(source)
        pages.append(page)
    return pages


def _what_is_drawn(source: Any) -> tuple[int, bool]:
    try:
        contents = source.get_contents()
        program = contents.get_data() if contents is not None else b""
        pixels, size = _picture_pixels(program, source.get("/Resources"))
        return pixels, size >= DRAWN_PAGE_BYTES
    except Exception:
        # Not knowing is a reason to look at the page, not to call it blank.
        logger.info("The drawing commands of a PDF page could not be read", exc_info=True)
        return LARGE_PICTURE_PIXELS, True


def _picture_pixels(program: bytes, resources: Any, depth: int = 0) -> tuple[int, int]:
    """Pixels of the pictures a page draws, and the length of its drawing commands.

    Only pictures the page draws count: many files list every picture of the
    document in the resources of each page.
    """
    pixels, size = 0, len(program)
    objects = resources.get_object().get("/XObject") if resources is not None else None
    if objects is None or depth > 3:
        return pixels, size
    objects = objects.get_object()
    for name in set(re.findall(rb"/([^\s/<>\[\]()]+)\s+Do\b", program)):
        item = objects.get("/" + name.decode("latin-1"))
        if item is None:
            continue
        item = item.get_object()
        if item.get("/Subtype") == "/Image":
            pixels += int(item.get("/Width", 0)) * int(item.get("/Height", 0))
        elif item.get("/Subtype") == "/Form":
            inner = _picture_pixels(item.get_data(), item.get("/Resources", resources), depth + 1)
            pixels, size = pixels + inner[0], size + inner[1]
    return pixels, size


def read_pdf_pages(reader_cls: Any, content: bytes) -> list[PdfPage]:
    """The pages of a PDF, or none if the file cannot be opened."""
    if reader_cls is None:
        return []
    try:
        reader = reader_cls(io.BytesIO(content), strict=False)
        if getattr(reader, "is_encrypted", False):
            reader.decrypt("")
        return look_at_pages(reader)
    except Exception as exc:
        logger.warning("PDF could not be opened by pypdf: %s", type(exc).__name__)
        return []


def page_ranges(numbers: Iterable[int]) -> str:
    """[2, 3, 4, 9] as "2-4, 9"."""
    spans: list[list[int]] = []
    for number in sorted(set(numbers)):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in spans)


def reading_report(pages: list[PdfPage]) -> dict[str, str]:
    """What was read and what was not, for the document's metadata."""
    report = {"pages_total": str(len(pages))}
    for state, key in (("ocr", "pages_ocr"), ("unread", "pages_unread"), ("picture", "pages_without_words"), ("blank", "pages_blank")):
        numbers = [page.number for page in pages if page.state == state]
        if numbers:
            report[key] = page_ranges(numbers)
    return report


def reading_warnings(metadata: dict[str, str]) -> list[str]:
    unread = metadata.get("pages_unread")
    if not unread:
        return []
    one = unread.isdigit()
    return [
        f"{'Page' if one else 'Pages'} {unread} of {metadata.get('pages_total', '?')} "
        f"{'holds' if one else 'hold'} text that was not read. Answers cannot use {'it' if one else 'them'}."
    ]


def reading_confidence(pages: list[PdfPage]) -> float:
    """The mean over pages that hold something. An unread page counts as zero."""
    scores = [0.0 if page.state == "unread" else page.confidence for page in pages if page.state not in ("blank", "picture")]
    return sum(scores) / len(scores) if scores else 0.0
