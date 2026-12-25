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
# A rule, a frame or a box round the page takes a few strokes. More than this may be words drawn as shapes.
DECORATIVE_STROKES = 8
FULL_PAGE_CHARACTERS = 400
# Fewer letters than this may be a page number or specks, unless the reader was sure of them.
USABLE_WITHOUT_A_SCORE = 40
# Stop walking nested Form XObjects after this many unique forms per page.
MAX_FORM_VISITS = 64
# The text layer holds the author's own characters, so what it gives is exact.
TEXT_LAYER_CONFIDENCE = 0.95
UNREADABLE_PDF_WARNING = (
    "This PDF could not be read. It may be damaged or protected with a password."
)

PageState = Literal["text", "ocr", "blank", "picture", "unread"]
_PDF_WHITESPACE = frozenset(b" \t\r\n\f\x00")
_PDF_DELIMITERS = frozenset(b" \t\r\n\f\x00()<>[]{}/%")
_INLINE_ID_RE = re.compile(rb"[\s()<>[\]{}/%]ID(?=[ \t\r\n\f])")
# Encoded picture data may end in ">" with "EI" right behind it.
_INLINE_EI_RE = re.compile(rb"[ \t\r\n\f>]EI(?=$|[ \t\r\n\f()<>[\]{}/%])")
_PATH_RE = re.compile(rb"(?<![^\s\])>])(re|[lcvynsSF]|[fbB]\*?)(?![^\s\[(<%/])")
_INLINE_WIDTH_RE = re.compile(rb"/(?:Width|W)\s+(\d+)\b")
_INLINE_HEIGHT_RE = re.compile(rb"/(?:Height|H)\s+(\d+)\b")


@dataclass
class PdfPage:
    number: int
    text: str = ""
    picture_pixels: int = 0
    drawn: bool = False
    painted: bool = False  # Something more than a line or a frame is drawn, however little.
    failed: bool = False
    not_sent: bool = False  # Only a model on another computer could have read it, and that is not allowed.
    state: PageState = "text"
    confidence: float = TEXT_LAYER_CONFIDENCE
    engine: str = "pypdf"


def readable_characters(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r", "\f"):
        return False
    code = ord(ch)
    return code < 0x20 or 0x7F <= code <= 0x9F


def is_garbled(text: str) -> bool:
    """A font without a character map gives symbols that nobody can read."""
    visible = sum(1 for ch in text if not ch.isspace() or _is_control(ch))
    if not visible:
        return False
    lost = sum(1 for ch in text if ch == "\ufffd" or "\ue000" <= ch <= "\uf8ff" or _is_control(ch))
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
    readable = readable_characters(page.text)
    if not readable:
        return bool(page.picture_pixels or page.drawn or page.painted)
    if page.picture_pixels < LARGE_PICTURE_PIXELS and not page.drawn:
        return False
    score = text_score(page.text) * (0.5 if readable < min_characters else 1.0)
    return score < threshold or (page.picture_pixels >= LARGE_PICTURE_PIXELS and readable < FULL_PAGE_CHARACTERS)


def page_without_a_look(number: int, text: str = "", engine: str = "pypdf") -> PdfPage:
    """A page of a file that pypdf cannot open. Nobody knows what is drawn on it, so it may be a scan."""
    text = text if text.strip() else ""
    return PdfPage(number, text, picture_pixels=LARGE_PICTURE_PIXELS, failed=not text or is_garbled(text), engine=engine)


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
            page.picture_pixels, page.drawn, page.painted = _what_is_drawn(source)
        pages.append(page)
    return pages


def _page_resources(source: Any) -> Any:
    """A page may take its resources from the page tree above it."""
    node = source
    for _ in range(MAX_FORM_VISITS):  # a damaged tree can point back at itself
        if node.get("/Resources") is not None or node.get("/Parent") is None:
            return node.get("/Resources")
        node = node["/Parent"].get_object()
    raise ValueError("the page tree does not end")


def _what_is_drawn(source: Any) -> tuple[int, bool, bool]:
    try:
        contents = source.get_contents()
        program = contents.get_data() if contents is not None else b""
        pixels, size, strokes = _picture_pixels(program, _page_resources(source))
        return pixels, size >= DRAWN_PAGE_BYTES, strokes > DECORATIVE_STROKES
    except Exception:
        # Not knowing is a reason to look at the page, not to call it blank.
        logger.info("The drawing commands of a PDF page could not be read", exc_info=True)
        return LARGE_PICTURE_PIXELS, True, True


def _painted_strokes(program: bytes) -> int:
    """How many path segments a page paints. A path that only clips paints nothing."""
    painted = waiting = 0
    for match in _PATH_RE.finditer(program):
        operator = match[1]
        if operator in (b"re", b"l", b"c", b"v", b"y"):
            waiting += 1
            continue
        if operator != b"n":
            painted += waiting
        waiting = 0
    return painted


def _form_key(raw_item: Any, item: Any) -> tuple[Any, ...]:
    ref = raw_item if hasattr(raw_item, "idnum") else getattr(item, "indirect_reference", None)
    if ref is not None and hasattr(ref, "idnum"):
        return ("ref", ref.idnum, getattr(ref, "generation", 0))
    return ("id", id(item))


def _inline_pictures(program: bytes) -> tuple[int, int]:
    """Pixels and binary payload size of inline images (BI ... ID ... EI)."""
    if b"BI" not in program or b"ID" not in program or b"EI" not in program:
        return 0, 0
    pixels = 0
    payload_bytes = 0
    pos = 0
    length = len(program)
    while pos < length:
        byte = program[pos]
        if byte == 0x28:  # '(' PDF literal string
            depth = 1
            pos += 1
            while pos < length and depth > 0:
                ch = program[pos]
                if ch == 0x5C:  # '\\'
                    pos += 2
                    continue
                if ch == 0x28:
                    depth += 1
                elif ch == 0x29:
                    depth -= 1
                pos += 1
            continue
        if byte == 0x25:  # '%' PDF comment
            end = program.find(b"\n", pos)
            pos = length if end == -1 else end + 1
            continue
        if (
            byte == 0x42  # 'B'
            and pos + 2 < length
            and program[pos + 1] == 0x49  # 'I'
            and (pos == 0 or program[pos - 1] in _PDF_DELIMITERS)
            and (program[pos + 2] in _PDF_WHITESPACE or program[pos + 2] == 0x2F)
        ):
            id_match = _INLINE_ID_RE.search(program, pos + 2, min(length, pos + 4096))
            if id_match is not None:
                header = program[pos + 2 : id_match.start() + 1]
                if b"/" in header:
                    id_end = id_match.end() + 1
                    ei_match = _INLINE_EI_RE.search(program, id_end)
                    if ei_match is not None:
                        width_m = _INLINE_WIDTH_RE.search(header)
                        height_m = _INLINE_HEIGHT_RE.search(header)
                        if width_m and height_m:
                            w, h = int(width_m.group(1)), int(height_m.group(1))
                            pixels += w * h if w > 0 and h > 0 else LARGE_PICTURE_PIXELS
                        else:
                            pixels += LARGE_PICTURE_PIXELS
                        payload_bytes += max(0, ei_match.start() - id_end)
                        pos = ei_match.end()
                        continue
        pos += 1
    return pixels, payload_bytes


def _picture_pixels(
    program: bytes,
    resources: Any,
    depth: int = 0,
    *,
    seen: set[tuple[Any, ...]] | None = None,
    visits: list[int] | None = None,
) -> tuple[int, int, int]:
    """Pixels of the pictures a page draws, the length of its drawing commands, and its painted strokes.

    Only pictures the page draws count: many files list every picture of the
    document in the resources of each page.
    """
    if seen is None:
        seen = set()
    if visits is None:
        visits = [0]
    inline_pixels, inline_payload = _inline_pictures(program)
    pixels, size = inline_pixels, max(0, len(program) - inline_payload)
    # A long program counts as drawn by its length alone.
    strokes = _painted_strokes(program) if size < DRAWN_PAGE_BYTES else 0
    objects = resources.get_object().get("/XObject") if resources is not None else None
    names = sorted(set(re.findall(rb"/([^\s/<>\[\]()]+)\s+Do\b", program)))
    if objects is None or not names:
        return pixels, size, strokes
    if depth > 3:
        return max(pixels, LARGE_PICTURE_PIXELS), size, strokes  # too deep to follow, so not known to be blank
    objects = objects.get_object()
    for name in names:
        if visits[0] > MAX_FORM_VISITS:
            return max(pixels, LARGE_PICTURE_PIXELS), size, strokes
        raw_item = objects.get("/" + name.decode("latin-1"))
        if raw_item is None:
            continue
        item = raw_item.get_object()
        if item.get("/Subtype") == "/Image":
            pixels += int(item.get("/Width", 0)) * int(item.get("/Height", 0))
        elif item.get("/Subtype") == "/Form":
            key = _form_key(raw_item, item)
            if key in seen:
                continue
            if visits[0] >= MAX_FORM_VISITS:
                visits[0] = MAX_FORM_VISITS + 1
                return max(pixels, LARGE_PICTURE_PIXELS), size, strokes
            seen.add(key)
            visits[0] += 1
            inner = _picture_pixels(
                item.get_data(),
                item.get("/Resources", resources),
                depth + 1,
                seen=seen,
                visits=visits,
            )
            pixels, size, strokes = pixels + inner[0], size + inner[1], strokes + inner[2]
            if visits[0] > MAX_FORM_VISITS:
                return max(pixels, LARGE_PICTURE_PIXELS), size, strokes
    return pixels, size, strokes


def read_pdf_pages(reader_cls: Any, content: bytes) -> list[PdfPage]:
    """The pages of a PDF, or none if the file cannot be opened."""
    if reader_cls is None:
        return []
    try:
        reader = reader_cls(io.BytesIO(content), strict=False)
        if getattr(reader, "is_encrypted", False) and not reader.decrypt(""):
            return []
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


def parse_page_ranges(spec: str) -> set[int]:
    """Parse "2-4, 9" back into {2, 3, 4, 9}."""
    numbers: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            if start_str.strip().isdigit() and end_str.strip().isdigit():
                start, end = int(start_str.strip()), int(end_str.strip())
                if start <= end:
                    numbers.update(range(start, end + 1))
        elif token.isdigit():
            numbers.add(int(token))
    return numbers


def reading_report(pages: list[PdfPage]) -> dict[str, str]:
    """What was read and what was not, for the document's metadata."""
    report = {"pages_total": str(len(pages))}
    for state, key in (("ocr", "pages_ocr"), ("unread", "pages_unread"), ("picture", "pages_without_words"), ("blank", "pages_blank")):
        numbers = [page.number for page in pages if page.state == state]
        if numbers:
            report[key] = page_ranges(numbers)
    if any(page.state == "unread" and page.not_sent for page in pages):
        report["cloud_reading"] = "off"
    return report


def reading_warnings(metadata: dict[str, str]) -> list[str]:
    if metadata.get("extraction_method") == "pdf_failed" and metadata.get("pages_total") == "0":
        return [UNREADABLE_PDF_WARNING]
    unread = metadata.get("pages_unread")
    if not unread:
        return []
    one = unread.isdigit()
    warning = (
        f"{'Page' if one else 'Pages'} {unread} of {metadata.get('pages_total', '?')} "
        f"{'holds' if one else 'hold'} text that was not read. Answers cannot use {'it' if one else 'them'}."
    )
    if metadata.get("cloud_reading") == "off":
        warning += " Cloud reading is off, so no page was sent to a model on another computer."
    return [warning]


def reading_confidence(pages: list[PdfPage]) -> float:
    """The mean over pages that hold something. An unread page counts as zero."""
    scores = [0.0 if page.state == "unread" else page.confidence for page in pages if page.state not in ("blank", "picture")]
    return sum(scores) / len(scores) if scores else 0.0
