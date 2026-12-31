"""Local-only text extractors for DOCX, XLSX, PPTX, EML, and HTML files.

Each extractor accepts raw file bytes and returns ``(text, notes)``, where
``notes`` is a bounded list of short plain-language notes describing anything
that was not read.

Hidden-text filtering for HTML pages and HTML emails inspects only the HTML
``hidden`` attribute and inline ``style`` attributes; ``<style>`` blocks and
external style sheets are not evaluated.

No extractor performs network access or resolves external XML entities.
"""

from __future__ import annotations

import binascii
import codecs
import datetime
import io
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterator
from email import errors as email_errors
from email import policy as email_policy
from email.feedparser import BytesFeedParser
from email.message import Message
from email.utils import getaddresses
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser
from typing import Any, NamedTuple

from . import xlsx_formats
from .archive_safety import XLSX_NOT_KEPT, UnsafeArchiveError, normalize_archive_member_name, validate_docx_archive, validate_pptx_archive, validate_xlsx_archive

MAX_CELL_CHARS = 32_767
MAX_DOCUMENT_CHARS = 5_000_000
BUDGET_EXCEEDED_NOTE = "The file is longer than the reader's limit; the rest was not read"
MAX_READ_NOTES, MAX_NOTE_CHARS, MAX_NOTE_NAME_CHARS = 50, 200, 80
MAX_XLSX_ROWS_PER_SHEET, MAX_XLSX_COLS_PER_ROW, MAX_XLSX_TOTAL_CELLS = 10_000, 200, 100_000
MAX_XLSX_MERGE_BYTES, MAX_XLSX_MERGES, MAX_XLSX_MERGED_CELLS = 256 * 1024, 4096, 20_000
# Empty cells cost time too. A full row of 16,384 cells has about 50,000 elements.
MAX_XLSX_ELEMENTS, MAX_XLSX_ROW_ELEMENTS = 4_000_000, 200_000
MAX_XLSX_NAMES = 10_000  # Different elements and attributes in one sheet. 32 real sheets had at most 68 attributes.
MAX_PPTX_SLIDES, MAX_PPTX_GROUP_DEPTH = 500, 128
MAX_EML_NESTING_DEPTH, MAX_EML_BYTES, MAX_EML_PARTS = 32, 20 * 1024 * 1024, 2000
# Python's header reader takes time with the square of the length, and much memory. The more work
# the headers of a file have taken, the shorter the next ones are cut: (work so far, length).
MAX_EML_HEADER_CHARS, MAX_EML_HEADER_WORK = 8_000, 500_000
# These are read without it when they are longer, for example a list of hundreds of receivers.
_EML_PLAIN_HEADERS, MAX_EML_PLAIN_HEADER_CHARS = {"to", "cc", "subject"}, 100_000
_CODED_WORD_RE = re.compile(r"=\?([^?\s]{1,80})\?([bq])\?", re.IGNORECASE)
_UNCODED_LETTERS_RE = re.compile("[\udc80-\udcff]")
_EML_HEADER_STEPS = ((300_000, 200), (150_000, 1_000), (0, MAX_EML_HEADER_CHARS))
MAX_EML_LINES, MAX_EML_HEADERS, MAX_EML_OPEN_PARTS = 1_000_000, 100_000, 64
MAX_HTML_BYTES = 25 * 1024 * 1024
# A longer tag is read without the attributes that this reader does not use, and with this many at most.
MAX_HTML_TAG_CHARS, MAX_HTML_TAG_PARTS, MAX_HTML_OPEN_TAGS = 16_384, 10_000, 200_000
MAX_HTML_TAGS = 3_000_000
HTML_CHARSET_SNIFF_BYTES = 65_536
_HTML_FEED_CHUNK_CHARS = 65_536
_SAFE_INTEGER_FLOAT_LIMIT = 1 << 53

# Rows of tables nested deeper than this stand on their own line, not inside the outer cell.
_MAX_NESTED_ROWS = 32
_ALTERNATE_CONTENT = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"

# WHATWG Encoding: treat ISO-8859-1 / Latin-1 labels as Windows-1252.
_CHARSET_ALIASES: dict[str, str] = {
    "x-mac-roman": "mac_roman", "macroman": "mac_roman", "win-1252": "cp1252",
    "win1252": "cp1252", "windows-1252": "cp1252", "ks_c_5601-1987": "cp949",
    "unicode-1-1-utf-7": "utf-7", "utf8": "utf-8", "latin1": "cp1252", "latin-1": "cp1252",
    "iso-8859-1": "cp1252", "iso8859-1": "cp1252", "iso_8859-1": "cp1252", "l1": "cp1252",
    "ansi_x3.4-1968": "ascii",
    "ucs-2": "utf-16", "ucs2": "utf-16", "iso-10646-ucs-2": "utf-16", "ucs-4": "utf-32", "ucs4": "utf-32", "iso-10646-ucs-4": "utf-32",
    "ucs-2le": "utf-16-le", "ucs-2be": "utf-16-be", "ucs-4le": "utf-32-le", "ucs-4be": "utf-32-be",
}
# Encodings of internet names, not of pages. Reading them takes time with the square of the length.
_SLOW_CODECS = frozenset({"punycode", "idna"})
# Markup in UTF-16, in either byte order: every plain letter comes with a zero byte.
_UTF16_TAG = re.compile(rb"<\x00[!-~]\x00|\x00<\x00[!-~]")

_META_CHARSET_RE = re.compile(r"""<meta\b[^<>]{0,1024}\bcharset\s{0,16}=\s{0,16}["']?\s{0,16}([A-Za-z0-9._-]+)""", re.IGNORECASE)
_META_CONTENT_TYPE_RE = re.compile(r"""<meta\b[^<>]{0,1024}\bhttp-equiv\s{0,16}=\s{0,16}["']?content-type["']?[^<>]{0,1024}>""", re.IGNORECASE)
_CONTENT_CHARSET_RE = re.compile(r"""\bcharset\s{0,16}=\s{0,16}["']?\s{0,16}([A-Za-z0-9._-]+)""", re.IGNORECASE)
_XML_ENCODING_RE = re.compile(r"""<\?xml\b[^<>]{0,1024}\bencoding\s{0,16}=\s{0,16}["']([A-Za-z0-9._-]+)["']""", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
# Leaves a space that stands alone, so text that is clean already costs no memory when it is cleaned again.
_UNTIDY_SPACE_RE = re.compile(r"[ \xa0\r\n\t\x0b\x0c\x85\u2028\u2029]{2,}|[\xa0\r\n\t\x0b\x0c\x85\u2028\u2029]")
_LINE_END_CHARS_RE = re.compile(r"[\r\n\t\x0b\x0c\x85\u2028\u2029]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_CSS_COMMENT_RE = re.compile(r"/\*.*?(?:\*/|\Z)", re.DOTALL)
_CSS_ZERO_LENGTH_RE = re.compile(r"^[+-]?(?:0+(?:\.0+)?|\.0+)(?:[a-z%]+)?$")

_DRAWN_TEXT_RE = re.compile(rb"<(?:\w+:)?t(?:\s[^<>]*)?>\s*[^<\s]")

_RECOGNIZED_EMAIL_HEADERS = frozenset({
    "from", "to", "cc", "bcc", "date", "subject", "message-id", "mime-version",
    "content-type", "received", "return-path", "delivered-to", "reply-to", "sender",
})
_EMAIL_HEADER_ORDER = ("From", "To", "Cc", "Date", "Subject")
_FORWARDED_HEADER_ORDER = ("From", "To", "Date", "Subject")
_HEADER_BREAK_DEFECTS = (
    email_errors.MissingHeaderBodySeparatorDefect,
    email_errors.FirstHeaderLineIsContinuationDefect,
    email_errors.MisplacedEnvelopeHeaderDefect,
)


class _ShortenedText(str):
    """A shared string that was longer than one cell may be."""


class TextBudget:
    """Shared character budget used by all four office/web/email readers."""

    def __init__(self, max_chars: int | None = None, max_cell_chars: int | None = None) -> None:
        self.max_chars = MAX_DOCUMENT_CHARS if max_chars is None else max_chars
        self.max_cell_chars = MAX_CELL_CHARS if max_cell_chars is None else max_cell_chars
        self.used = self.tags = 0
        self.exhausted = False
        self.cell_truncated = False

    @property
    def remaining(self) -> int:
        return max(0, self.max_chars - self.used)

    def cap_cell(self, text: str) -> str:
        if len(text) > self.max_cell_chars:
            self.cell_truncated = True
            return text[: self.max_cell_chars]
        return text

    def take(self, piece: str, *, sep_len: int = 0) -> str | None:
        if self.exhausted:
            return None
        if not piece:
            return ""
        if self.used + len(piece) + sep_len <= self.max_chars:
            self.used += len(piece) + sep_len
            return piece
        avail = self.max_chars - self.used - sep_len
        self.exhausted = True
        if avail > 0:
            self.used = self.max_chars
            return piece[:avail]
        return None

    def add_notes(self, notes: list[str]) -> None:
        if self.cell_truncated:
            cell_note = f"Some cells were longer than {self.max_cell_chars} characters and were shortened"
            if cell_note not in notes:
                notes.append(cell_note)
        if self.exhausted and BUDGET_EXCEEDED_NOTE not in notes:
            notes.append(BUDGET_EXCEEDED_NOTE)


def _clean_inline(text: str) -> str:
    if not text:
        return ""
    return _UNTIDY_SPACE_RE.sub(" ", text).strip()


def _sanitize_note_text(text: str, max_len: int = MAX_NOTE_CHARS) -> str:
    if not text:
        return ""
    cleaned = _WHITESPACE_RE.sub(" ", _CONTROL_CHARS_RE.sub("", _LINE_END_CHARS_RE.sub(" ", text))).strip()
    return cleaned[:max_len].rstrip() if len(cleaned) > max_len else cleaned


def _finalize_notes(notes: list[str]) -> list[str]:
    """Sanitize and cap read_notes to at most 50 notes of 200 characters each."""
    cleaned = [item for raw in notes if (item := _sanitize_note_text(raw, MAX_NOTE_CHARS))]
    if len(cleaned) <= MAX_READ_NOTES:
        return cleaned
    keep = MAX_READ_NOTES - 1
    kept = cleaned[:keep]
    if BUDGET_EXCEEDED_NOTE in cleaned and BUDGET_EXCEEDED_NOTE not in kept and kept:
        kept[-1] = BUDGET_EXCEEDED_NOTE
    kept.append(f"and {len(cleaned) - keep} more")
    return kept


def _has_text_in_newer_shapes(slide_root: Any) -> bool:
    """Whether any words stand inside a shape that python-pptx skips. One walk, however deep they are nested."""
    from lxml import etree

    if next(slide_root.iter(_ALTERNATE_CONTENT), None) is None:
        return False
    inside = 0
    for event, element in etree.iterwalk(slide_root, events=("start", "end")):
        if element.tag == _ALTERNATE_CONTENT:
            inside += 1 if event == "start" else -1
        elif inside and event == "start" and element.text and _xml_local_name(element.tag) == "t" and element.text.strip():
            return True
    return False


def _decode_bytes(raw: bytes, declared_charset: str | None = None) -> tuple[str, str | None]:
    """Decode bytes using BOM or declared charset, with safe fallbacks for odd charsets."""
    for bom, enc in (
        (codecs.BOM_UTF8, "utf-8-sig"), (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if raw.startswith(bom):
            return raw.decode(enc, errors="replace"), None
    if declared_charset:
        safe_cs = _sanitize_note_text(declared_charset, MAX_NOTE_NAME_CHARS) or "unknown"
        norm = _CHARSET_ALIASES.get(cs := declared_charset.strip().strip("\"'").lower(), cs)
        codec: str | None = None
        if norm:
            try:
                info = codecs.lookup(norm)
                if getattr(info, "_is_text_encoding", True) and info.name not in _SLOW_CODECS:
                    b"".decode(info.name)
                    codec = info.name
            except LookupError:
                pass
        if codec in {"utf-16", "utf-32"} and raw[::2].count(0) > raw[1::2].count(0):
            codec += "-be"  # Without a mark in front, the zero bytes show the byte order.
        if codec is not None:
            try:
                return raw.decode(codec), None
            except UnicodeDecodeError:
                for fb in (("utf-8", "cp1252") if codec in {"ascii", "iso8859-1"} else ("gb18030",) if codec in {"gb2312", "gbk"} else ()):
                    try:
                        return raw.decode(fb), None
                    except UnicodeDecodeError:
                        continue
                return raw.decode(codec, errors="replace"), f"Some bytes could not be decoded using charset {safe_cs}"
        for fb in ("utf-8", "cp1252", "latin-1"):
            try:
                return raw.decode(fb, errors="replace" if fb == "latin-1" else "strict"), f"Unknown charset {safe_cs}; decoded as {fb}"
            except UnicodeDecodeError:
                continue
    for enc, note in (("utf-8", None), ("cp1252", "The text encoding was guessed"), ("latin-1", "The text encoding was guessed")):
        try:
            return raw.decode(enc, errors="replace" if enc == "latin-1" else "strict"), note
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "The text encoding was guessed"


# ---------------------------------------------------------------------------
# OOXML zip helpers
# ---------------------------------------------------------------------------


def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _zip_lookup(zf: zipfile.ZipFile) -> tuple[dict[str, zipfile.ZipInfo], dict[str, zipfile.ZipInfo]]:
    by_norm = {normalize_archive_member_name(i.filename): i for i in zf.infolist()}
    return by_norm, {k.lower(): v for k, v in by_norm.items()}


def _zip_info(lookup: tuple[dict[str, zipfile.ZipInfo], dict[str, zipfile.ZipInfo]], path: str) -> zipfile.ZipInfo | None:
    norm = normalize_archive_member_name(path)
    return lookup[0].get(norm) or lookup[1].get(norm.lower())


def _tree_info(lookup: tuple[dict[str, zipfile.ZipInfo], dict[str, zipfile.ZipInfo]], path: str) -> zipfile.ZipInfo | None:
    """A part that will be read as a whole. Only parts whose elements the archive check has counted are taken."""
    info = _zip_info(lookup, path)
    name = normalize_archive_member_name(info.filename).lower() if info else ""
    return info if name.endswith(".xml") and not name.startswith(XLSX_NOT_KEPT) else None


def _parse_ooxml_rels(
    zf: zipfile.ZipFile,
    lookup: tuple[dict[str, zipfile.ZipInfo], dict[str, zipfile.ZipInfo]],
    part_path: str,
) -> list[tuple[str, str, str]]:
    norm = normalize_archive_member_name(part_path)
    parent = posixpath.dirname(norm)
    rels_path = posixpath.join(parent, "_rels", f"{posixpath.basename(norm)}.rels") if parent else f"_rels/{posixpath.basename(norm)}.rels"
    info = _zip_info(lookup, rels_path)
    if info is None or not (raw := zf.read(info)):
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []
    rels: list[tuple[str, str, str]] = []
    for elem in root:
        if _xml_local_name(elem.tag) != "Relationship":
            continue
        if (elem.attrib.get("TargetMode") or "").strip().lower() == "external" or not (target := elem.attrib.get("Target")):
            continue
        cleaned = target.replace("\\", "/")
        resolved = posixpath.normpath(
            cleaned.lstrip("/") if cleaned.startswith("/") else (posixpath.join(parent, cleaned) if parent else cleaned)
        )
        rels.append((elem.attrib.get("Id") or "", elem.attrib.get("Type") or "", resolved))
    return rels


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------


def _format_xlsx_cell(value: Any, budget: TextBudget) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, datetime.datetime):
        return value.date().isoformat() if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0) else value.isoformat()
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and abs(value) < _SAFE_INTEGER_FLOAT_LIMIT:
            return str(int(value))
        return str(value)
    if isinstance(value, _ShortenedText):
        budget.cell_truncated = True
        return value
    raw_str = value if isinstance(value, str) else str(value)
    if len(raw_str) > budget.max_cell_chars:
        cleaned = _clean_inline(raw_str[: budget.max_cell_chars + 1024])
        if len(cleaned) > budget.max_cell_chars:
            return budget.cap_cell(cleaned)
        if raw_str[budget.max_cell_chars + 1024 :].strip():
            budget.cell_truncated = True
        return cleaned
    return budget.cap_cell(_clean_inline(raw_str))


def _xlsx_text(element: Any) -> str:
    """The words of a shared or inline string: its own text, then that of its runs. Reading aids are left out."""
    texts: list[str] = []
    for child in element:
        local = _xml_local_name(child.tag)
        if local == "t":
            texts.append(child.text or "")
        elif local == "r":
            texts.extend(part.text or "" for part in child if _xml_local_name(part.tag) == "t")
    return "".join(texts)


def _xlsx_shared_strings(stream: Any, budget: TextBudget) -> list[str]:
    """Every shared string, cleaned once: a sheet can name the same long string a hundred thousand times."""
    strings: list[str] = []
    for _, elem in ET.iterparse(stream):
        if _xml_local_name(elem.tag) == "si":
            own = TextBudget(max_cell_chars=budget.max_cell_chars)
            text = _format_xlsx_cell(_xlsx_text(elem).replace("x005F_", ""), own)
            strings.append(_ShortenedText(text) if own.cell_truncated else text)
            elem.clear()
    return strings


class _SheetStream:
    """Read all the rows, then just the start of the sheet settings."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.left: int | None = None

    def read(self, size: int) -> bytes:
        if self.left is None:
            return self.stream.read(size)
        chunk = self.stream.read(min(size, self.left))
        self.left -= len(chunk)
        return chunk


class _XlsxSheets:
    """Reads the rows of all sheets, with one limit on the work for the whole workbook.

    Cells are taken as they stand in the file. Nothing is made for the empty places
    between them, so one cell far to the right costs no more than one next to it.
    """

    def __init__(self, strings: list[str], styles: xlsx_formats.Styles, epoch: datetime.datetime) -> None:
        self.strings, self.styles, self.epoch = strings, styles, epoch
        self.elements = 0
        self.hidden: set[str] = set()
        self.merges: list[str] = []
        self.merge_left = MAX_XLSX_MERGED_CELLS
        self.incomplete = False

    @property
    def spent(self) -> bool:
        return self.elements > MAX_XLSX_ELEMENTS

    def rows(self, stream: Any) -> Iterator[tuple[int, Any]]:
        """Yield each row's number and element. A row is gone once the next one is asked for."""
        self.hidden.clear()
        self.merges.clear()
        self.incomplete = False
        data = None
        number = held = depth = 0
        names: set[str] = set()
        source = _SheetStream(stream)
        events = ET.iterparse(source, events=("start", "end"))
        for event, elem in events:
            if event == "start":
                # Every different name is kept until the sheet is read, so a long one counts for more.
                names.add(elem.tag)
                names.update(elem.attrib)
                # A cell has up to four attributes. Many more on one element take far more memory than the element.
                size = 1 + len(elem.tag) // 64 + max(0, len(elem.attrib) - 4)
                self.elements += size
                held += size
                if held > MAX_XLSX_ROW_ELEMENTS or len(names) > MAX_XLSX_NAMES:
                    raise UnsafeArchiveError("XLSX file has too much content to read safely. Split it and add the parts.")
                if data is not None:
                    depth += 1
                elif _xml_local_name(elem.tag) == "sheetData":
                    data = elem
                elif _xml_local_name(elem.tag) == "col" and elem.get("hidden", "").lower() in {"1", "true", "on"}:
                    self.hidden.add("columns")
            elif elem is data:
                source.left = MAX_XLSX_MERGE_BYTES
                self._merge_ranges(events)
                return
            elif data is not None:
                depth -= 1
                if depth:
                    continue  # Only what stands directly in the sheet can be let go of.
                if _xml_local_name(elem.tag) == "row":
                    if elem.get("hidden", "").lower() in {"1", "true", "on"}:
                        self.hidden.add("rows")
                    stated = elem.get("r")
                    number = int(float(stated)) if stated else number + 1
                    yield number, elem
                data.clear()
                held = 0
                if self.spent:
                    return

    def _merge_ranges(self, events: Iterator[tuple[str, Any]]) -> None:
        """The optional list of merged ranges follows sheetData in the same stream."""
        inside = False
        try:
            for index, (event, elem) in enumerate(events):
                if index >= 2 * MAX_XLSX_NAMES:
                    break
                tag = _xml_local_name(elem.tag)
                if tag == "mergeCells":
                    if event == "end":
                        return
                    inside = True
                elif inside and event == "start" and tag == "mergeCell":
                    if len(self.merges) >= MAX_XLSX_MERGES:
                        break
                    self.merges.append(elem.get("ref", ""))
        except ET.ParseError:
            pass  # The sheet settings can end before the XML does.
        self.incomplete = inside

    def fill(self, rows: list[tuple[int, list[str]]], total: int, room: int) -> int:
        """Repeat labels in empty cells, reserving space for every value already read."""
        from openpyxl.utils.cell import range_boundaries

        by_row = dict(rows)
        extra: dict[int, list[str]] = {}
        ranges = []
        # A label coming down from another row counts as a neighbour, whichever range is listed first.
        down: dict[int, set[int]] = {}
        remaining = self.merge_left
        for ref in self.merges:
            if len(ref) > 32:
                continue
            try:
                left, top, right, bottom = range_boundaries(ref)
            except ValueError:
                continue
            if not (left and top and right and bottom and top <= bottom and left <= right):
                continue
            anchor = by_row.get(top)
            if not anchor or left > len(anchor) or not (label := anchor[left - 1]):
                continue
            right, bottom = min(right, MAX_XLSX_COLS_PER_ROW), min(bottom, MAX_XLSX_ROWS_PER_SHEET)
            if bottom - top > remaining:
                self.incomplete = True
                continue
            remaining -= bottom - top
            for n in range(top + 1, bottom + 1):
                down.setdefault(n, set()).add(left)
            ranges.append((left, top, right, bottom, label))

        for left, top, right, bottom, label in ranges:
            beside = set()
            for n in range(top, bottom + 1):
                row = by_row.get(n, [])
                if any(row[:left - 1]) or any(row[right:]) or any(c < left or c > right for c in down.get(n, ())):
                    beside.add(n)
            if not beside:
                continue  # One title or section name, even if it spans several rows.
            positions = ((n, col) for n in range(top, bottom + 1) for col in range(left - 1, right if n in beside else left))
            next(positions, None)  # Skip the label itself.
            for n, col in positions:
                if self.merge_left <= 0:
                    self.incomplete = True
                    break
                self.merge_left -= 1
                cells = by_row.get(n, [])
                if col < len(cells) and cells[col]:
                    continue
                # A new row starts with a newline instead of a column separator.
                cost = len(label) + 3 * max(0, col + 1 - len(cells)) - (0 if cells else 2)
                if total >= MAX_XLSX_TOTAL_CELLS or cost > room:
                    self.incomplete = True
                    break
                if not cells:
                    extra[n] = by_row[n] = cells
                if col >= len(cells):
                    cells.extend([""] * (col + 1 - len(cells)))
                cells[col] = label
                room -= cost
                total += 1
        if extra:
            rows.extend(extra.items())
            rows.sort(key=lambda row: row[0])
        return total

    def cells(self, row: Any) -> Iterator[tuple[int, Any, bool]]:
        """Yield each cell's column, value, and whether it is a formula whose value was not saved."""
        from openpyxl.utils.cell import column_index_from_string

        column = -1
        for cell in row:
            if _xml_local_name(cell.tag) != "c":
                continue
            try:
                column = column_index_from_string((cell.get("r") or "").rstrip("0123456789")) - 1
            except ValueError:
                column += 1
            kind, raw, inline, formula = cell.get("t", "n"), None, None, False
            for child in cell:
                local = _xml_local_name(child.tag)
                if local == "v":
                    raw = raw or child.text or None
                elif local == "is":
                    inline = child
                elif local == "f":
                    formula = True
            value = self._value(cell, kind, raw) if kind != "inlineStr" else _xlsx_text(inline) if inline is not None else None
            if kind != "n" and value is not None and (parts := self.styles.get(int(cell.get("s") or 0))):
                if kind in ("inlineStr", "s", "str") and len(parts) == 4:
                    if parts[3].hidden:
                        self.hidden.add("cells")
                    elif parts[3].prefix or parts[3].suffix:
                        value = parts[3].prefix + value + parts[3].suffix
                elif all(part.hidden for part in parts[:3]):
                    self.hidden.add("cells")
            yield column, value, formula and raw is None

    def _value(self, cell: Any, kind: str, raw: str | None) -> Any:
        if raw is None:
            return None
        if kind == "s":
            return self.strings[int(raw)]
        if kind == "b":
            return bool(int(raw))
        if kind == "d":
            from openpyxl.utils.datetime import from_ISO8601

            return from_ISO8601(raw)
        if kind != "n":
            return raw
        number = float(raw) if "." in raw or "e" in raw or "E" in raw else int(raw)
        if parts := self.styles.get(int(cell.get("s") or 0)):
            part = xlsx_formats.section(parts, number)
            if part.hidden:
                self.hidden.add("cells")
            return xlsx_formats.display(part, number, self.epoch)
        return number


# ---------------------------------------------------------------------------
# DOCX

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_PAGE_NUMBER = re.compile(r"(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?", re.I)
_WORD_WRAPPERS = {_W + tag for tag in ("sdt", "sdtContent", "ins", "moveTo", "customXml")}
_NOTE_MARKS = {_W + "footnoteReference": "footnote", _W + "endnoteReference": "endnote"}


def _word_children(parent: Any) -> Iterator[Any]:
    """Read content controls and insertions at every level, including rows."""
    stack = [iter(parent)]
    while stack:
        for child in stack[-1]:
            if child.tag in _WORD_WRAPPERS:
                stack.append(iter(child))
                break
            yield child
        else:
            stack.pop()


def _grid_columns(node: Any, least: int) -> int:
    """The number of table columns a Word setting gives, or ``least`` if it is missing or makes no sense."""
    value = node.get(_W + "val", "") if node is not None else ""
    count = int(value) if value.isdecimal() and len(value) <= 5 else least
    return count if least <= count <= 32_767 else least


class _WordText:
    def __init__(self, *, previous: bool = False) -> None:
        self.previous = previous
        self.notes: dict[str, dict[str, Any]] = {}
        self.numbers: dict[str, dict[str, int]] = {"footnote": {}, "endnote": {}}
        self.remaining = MAX_DOCUMENT_CHARS

    def _count(self, length: int) -> None:
        self.remaining -= length
        if self.remaining < 0:
            raise UnsafeArchiveError("Word file has too much text to read. Split it and add the parts.")

    def _paragraph(self, paragraph: Any, depth: int) -> str:
        if depth >= _MAX_NESTED_ROWS:
            raise UnsafeArchiveError("Word text boxes are nested too deeply to read.")
        pieces = []
        boxes = []
        stack = [iter(paragraph)]
        while stack:
            for node in stack[-1]:
                tag = node.tag
                if tag == _W + "t":
                    pieces.append(node.text or "")
                elif tag in (_W + "tab", _W + "ptab"):
                    pieces.append("\t")
                elif tag == _W + "cr" or tag == _W + "br" and node.get(_W + "type", "textWrapping") == "textWrapping":
                    pieces.append("\n")
                elif tag == _W + "noBreakHyphen":
                    pieces.append("-")
                elif self.previous and tag not in (_W + "r", _W + "hyperlink"):
                    continue
                elif tag in _NOTE_MARKS:
                    kind = _NOTE_MARKS[tag]
                    key = node.get(_W + "id")
                    if not key or key not in self.notes.get(kind, {}):
                        continue
                    numbers = self.numbers[kind]
                    number = numbers.setdefault(key, len(numbers) + 1)
                    pieces.append(f"[{kind} {number}]")  # A number alone would look like a citation in an answer.
                elif tag in (_W + "del", _W + "moveFrom", _W + "pPr", _W + "rPr"):
                    continue
                elif tag == _W + "txbxContent":
                    boxes.append(node)
                elif len(node):
                    # A drawing can have both a current and a compatibility copy.
                    stack.append(iter(node[0] if str(tag).endswith("}AlternateContent") else node))
                    break
            else:
                stack.pop()
        # A text box can stand in the middle of a sentence. Its text follows the paragraph.
        texts = ["".join(pieces), *(self.blocks(box, depth + 1) for box in boxes)]
        return "\n".join(text for text in texts if text)

    def _rows(self, table: Any, depth: int) -> Iterator[str]:
        if depth >= _MAX_NESTED_ROWS:
            raise UnsafeArchiveError("Word tables are nested too deeply to read.")
        previous: list[str] = []
        previous_start = 0
        for row in table if self.previous else _word_children(table):
            if row.tag != _W + "tr" or row.find(_W + "trPr/" + _W + "del") is not None:
                continue
            cells: list[str] = []
            # A row can start further to the right. Merged cells still belong to the column above them.
            start = _grid_columns(row.find(_W + "trPr/" + _W + "gridBefore"), 0)
            for cell in row if self.previous else _word_children(row):
                if cell.tag != _W + "tc":
                    continue
                width = _grid_columns(cell.find(_W + "tcPr/" + _W + "gridSpan"), 1)
                above = start + len(cells) - previous_start
                merge = cell.find(_W + "tcPr/" + _W + "vMerge")
                if merge is not None and merge.get(_W + "val", "continue") == "continue" and 0 <= above < len(previous):
                    text = previous[above]
                    self._count(len(text))
                else:
                    text = self.blocks(cell, depth + 1).strip()
                if len(text) > MAX_CELL_CHARS:
                    raise UnsafeArchiveError("Word table cell has too much text to read.")
                self._count((width - 1) * len(text) + 3 * (width if cells else width - 1))
                cells.extend([text] * width)
            previous, previous_start = cells, start
            if (line := " | ".join(cells)).strip(" |"):
                yield line

    def blocks(self, parent: Any, depth: int = 0) -> str:
        lines: list[str] = []
        for child in parent if self.previous else _word_children(parent):
            if child.tag == _W + "p":
                text = self._paragraph(child, depth)
                if text.strip() or self.previous and depth:
                    self._count(len(text) + bool(lines))
                    lines.append(text)
            elif child.tag == _W + "tbl" and not (self.previous and depth):
                for row in self._rows(child, depth):
                    self._count(bool(lines))
                    lines.append(row)
        return "\n".join(lines)


def extract_docx_text(content: bytes, docx_mod: Any, also_screen: list[str] | None = None) -> str:
    """Read the same Word parts in both the native reader and the XML fallback."""
    main = validate_docx_archive(content)
    parse = docx_mod.oxml.parse_xml if docx_mod else ET.fromstring
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        lookup = _zip_lookup(zf)
        rels = _parse_ooxml_rels(zf, lookup, main)
        margins_by_id = {key: path for key, kind, path in rels if kind.endswith(("/header", "/footer"))}
        note_paths = {kind.rsplit("/", 1)[-1]: path for _, kind, path in rels if kind.endswith(("/footnotes", "/endnotes"))}
        reader = _WordText()
        lines: list[str] = []

        def append(text: str, label: str = "") -> None:
            if text:
                reader._count(len(label) + bool(lines))
                lines.append(label + text)

        def optional_part(path: str, seen: set[str]) -> Any:
            if not path or ".." in path.split("/"):
                return None
            info = _tree_info(lookup, path)
            if info is None or info.filename in seen:
                return None
            seen.add(info.filename)
            try:
                return parse(zf.read(info))
            except (SyntaxError, ValueError, LookupError):
                return None

        def margins(kind: str) -> None:
            seen: set[str] = set()
            texts: set[str] = set()
            for ref in body.iterfind(".//" + _W + "sectPr/" + _W + kind + "Reference"):
                root = optional_part(margins_by_id.get(ref.get(_REL_ID, ""), ""), seen)
                if root is None:
                    continue
                raw = reader.blocks(root)
                parts = (line.strip(" |\t") for line in raw.splitlines())
                text = "\n".join(line for line in parts if line and not _PAGE_NUMBER.fullmatch(line))
                if text and (key := _clean_inline(text)) not in texts:
                    texts.add(key)
                    append(text, f"{kind.title()}: ")

        try:
            body = parse(zf.read(main)).find(_W + "body")
            if body is None:
                return ""
            for kind in reader.numbers:
                if next(body.iter(_W + kind + "Reference"), None) is None:
                    continue
                root = optional_part(note_paths.get(kind + "s", f"word/{kind}s.xml"), set())
                if root is not None:
                    reader.notes[kind] = {node.get(_W + "id"): node for node in root.iterfind(_W + kind)
                                          if node.get(_W + "type", "normal") == "normal"}
            margins("header")
            append(reader.blocks(body))
            for kind, numbers in reader.numbers.items():
                for key, number in list(numbers.items()):
                    append(reader.blocks(reader.notes[kind][key]).strip(), f"{kind.title()} {number}: ")
            margins("footer")
            text = re.sub(r"\n(?:[^\S\n]*\n)+", "\n", "\n".join(lines))
            if also_screen is not None and docx_mod:
                previous = _WordText(previous=True).blocks(body)
                if previous and previous != text:
                    also_screen.append(previous)
            return text
        except UnsafeArchiveError:
            raise
        except (SyntaxError, ValueError, KeyError) as exc:
            raise UnsafeArchiveError("Word file is malformed or unreadable.") from exc


def extract_xlsx_text(content: bytes, places: list[tuple[int | str, str]] | None = None) -> tuple[str, list[str]]:
    """Extract sheet names and cell rows from an XLSX workbook, sheet by sheet as a stream.

    ``places`` gets the name and the text of each sheet.
    """
    validate_xlsx_archive(content)
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        try:
            return _read_xlsx(zf, places)
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from exc


def _read_xlsx(zf: zipfile.ZipFile, places: list[tuple[int | str, str]] | None = None) -> tuple[str, list[str]]:
    from openpyxl.utils.datetime import CALENDAR_MAC_1904, WINDOWS_EPOCH

    lookup = _zip_lookup(zf)
    book = ET.fromstring(zf.read(_zip_info(lookup, "xl/workbook.xml")))
    rels = _parse_ooxml_rels(zf, lookup, "xl/workbook.xml")
    rel_map = {rid: (kind.lower(), target) for rid, kind, target in rels}

    def _book_part(kind: str, usual: str) -> zipfile.ZipInfo | None:
        return _tree_info(lookup, next((target for _, rel, target in rels if rel.lower().endswith(kind)), usual))

    @lru_cache(maxsize=None)
    def _drawing(path: str) -> tuple[bool, int]:
        """Whether a drawing has text boxes, and its charts. Read once, however many sheets name it."""
        charts = sum(
            kind.lower().endswith(("/chart", "/chartex")) or "/charts/chart" in target.lower()
            for _, kind, target in _parse_ooxml_rels(zf, lookup, path)
        )
        return bool(_DRAWN_TEXT_RE.search(zf.read(path).replace(b"\x00", b""))), charts

    def _beside(path: str) -> tuple[bool, bool, int]:
        """Whether a sheet has comments and text boxes, and how many charts."""
        has_comments, has_boxes, charts = False, False, 0
        for kind, target in dict.fromkeys((kind.lower(), target) for _, kind, target in _parse_ooxml_rels(zf, lookup, path)):
            if kind.endswith(("/comments", "/threadedcomment")) or "comments" in posixpath.basename(target.lower()):
                has_comments = True
            elif kind.endswith("/drawing"):
                boxes, drawn = _drawing(info.filename) if (info := _tree_info(lookup, target)) else (False, 0)
                has_boxes, charts = has_boxes or boxes, charts + drawn
            elif kind.endswith(("/chart", "/chartex")):
                charts += 1
        return has_comments, has_boxes, charts

    budget = TextBudget()
    sections: list[str] = []
    notes: list[str] = []
    strings: list[str] = []
    styles: xlsx_formats.Styles = {}
    if (info := _book_part("/sharedstrings", "xl/sharedStrings.xml")) is not None:
        with zf.open(info) as stream:
            strings = _xlsx_shared_strings(stream, budget)
    if (info := _book_part("/styles", "xl/styles.xml")) is not None:
        try:
            styles = xlsx_formats.styles(zf.read(info))
        except (ET.ParseError, ValueError):
            notes.append("Spreadsheet styles could not be read; dates and percentages may appear as plain numbers")
    in_1904 = any((elem.get("date1904") or "").lower() in {"1", "true", "on"} for elem in book.iterfind("{*}workbookPr"))
    reader = _XlsxSheets(strings, styles, CALENDAR_MAC_1904 if in_1904 else WINDOWS_EPOCH)

    seen: set[str] = set()
    total_cells, stopped_at = 0, ""
    for idx, elem in enumerate(book.iterfind("{*}sheets/{*}sheet"), start=1):
        name = elem.get("name") or f"Sheet{idx}"
        safe_sheet = _sanitize_note_text(name, MAX_NOTE_NAME_CHARS) or "Sheet"
        rel_type, target = rel_map.get(next((v for k, v in elem.attrib.items() if _xml_local_name(k) == "id"), ""), ("", ""))
        if (elem.get("state") or "visible") != "visible":
            notes.append(f"Sheet {safe_sheet} is hidden")
        if rel_type.endswith("/chartsheet") or "chartsheets/" in target.lower():
            notes.append(f"Sheet {safe_sheet} is a chart sheet and was not read")
            continue
        info = _zip_info(lookup, target) if target else None
        if info is None or info.filename in seen or not info.filename.lower().endswith(".xml"):
            notes.append(f"Sheet {safe_sheet} could not be found in the file")
            continue
        seen.add(info.filename)
        has_comments, has_boxes, charts = _beside(target)
        if has_comments:
            notes.append(f"Sheet {safe_sheet} has comments that were not read")
        if has_boxes:
            notes.append(f"Sheet {safe_sheet} has text boxes that were not read")
        if charts:
            notes.append(f"Sheet {safe_sheet} has {charts} chart{'s' if charts != 1 else ''} that {'was' if charts == 1 else 'were'} not read")
        if budget.exhausted:
            break
        if stopped_at:
            notes.append(f"Sheet {safe_sheet} was not read because the workbook exceeded {stopped_at}")
            continue
        if (header_line := budget.take(f"Sheet: {_clean_inline(name) or 'Sheet'}", sep_len=2 if sections else 0)) is None:
            break

        sheet_lines = [header_line]
        rows: list[tuple[int, list[str]]] = []
        room = budget.remaining
        missing_formulas, cols_capped, rows_capped = 0, False, False
        with zf.open(info) as stream:
            for number, row in reader.rows(stream):
                if number > MAX_XLSX_ROWS_PER_SHEET:
                    rows_capped = True
                    notes.append(f"Sheet {safe_sheet} exceeded {MAX_XLSX_ROWS_PER_SHEET} rows; remaining rows were not read")
                    break
                values: dict[int, Any] = {}
                last_formula = -1
                for column, value, unsaved in reader.cells(row):
                    if column >= MAX_XLSX_COLS_PER_ROW:
                        cols_capped = cols_capped or unsaved or value is not None
                        continue
                    if unsaved:
                        missing_formulas += 1
                        last_formula = max(column, last_formula)
                    if value is not None:
                        values[column] = value

                cells: list[str] = []
                row_chars = 0
                for column, value in sorted(values.items()):
                    total_cells += 1
                    if total_cells > MAX_XLSX_TOTAL_CELLS:
                        stopped_at = f"{MAX_XLSX_TOTAL_CELLS} cells"
                        break
                    if cell_str := _format_xlsx_cell(value, budget):
                        cells.extend([""] * (column - len(cells)))
                        cells.append(cell_str)
                        row_chars += len(cell_str)
                        if row_chars + 3 * column + 1 > room:
                            break
                if cells and last_formula >= len(cells):
                    cells.extend([""] * (last_formula + 1 - len(cells)))
                if cells:
                    rows.append((number, cells))
                    room -= row_chars + 3 * (len(cells) - 1) + 1
                if stopped_at or room < 0:
                    break
        if reader.merges:
            total_cells = reader.fill(rows, total_cells, room)
        if reader.incomplete:
            notes.append(f"Sheet {safe_sheet} has merged cells whose labels could not all be repeated")
        for _, cells in rows:
            if taken := budget.take(" | ".join(cells), sep_len=1):
                sheet_lines.append(taken)
        if stopped_at:
            notes.append(f"Workbook exceeded {stopped_at}; remaining cells were not read")
        elif reader.spent:
            stopped_at = "the reader's limit"
            notes.append("Workbook has more cells, with the empty ones, than the reader's limit; remaining cells were not read")

        notes.extend(f"Read hidden {kind} on sheet {safe_sheet}" for kind in sorted(reader.hidden))
        if cols_capped:
            notes.append(f"Sheet {safe_sheet} had rows wider than {MAX_XLSX_COLS_PER_ROW} columns; extra cells were not read")
        if missing_formulas:
            notes.append(f"Sheet {safe_sheet} has {missing_formulas} formula{'s' if missing_formulas != 1 else ''} with no saved value")
        if not (len(sheet_lines) > 1 or missing_formulas or stopped_at or rows_capped or budget.exhausted or has_comments or has_boxes or charts):
            notes.append(f"Sheet {safe_sheet} is empty")
        sections.append("\n".join(sheet_lines))
        if places is not None:
            places.append((name, sections[-1]))
        if budget.exhausted:
            break

    budget.add_notes(notes)
    return "\n\n".join(sections), _finalize_notes(notes)


# ---------------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------------


class _SlideBox(NamedTuple):
    top: int
    left: int
    right: int
    bottom: int
    start: int
    end: int


def _slide_order(boxes: list[_SlideBox]) -> list[_SlideBox]:
    """Order siblings in their own coordinate system. A group moves as one box on its parent slide."""
    near = 91_440  # A tenth of an inch in PowerPoint units.
    rows: list[list[_SlideBox]] = []
    for box in sorted(boxes):
        if not rows or box.top > rows[-1][0].top + near:
            rows.append([])
        rows[-1].append(box)
    for row in rows:
        row.sort(key=lambda box: box.left)
        if any(a.right > b.left + near for a, b in zip(row, row[1:], strict=False)):
            return boxes  # Overlapping labels, for example on a drawing.

    # Two stacks with a clear gutter and aligned left edges.
    if len(boxes) >= 4:
        across = sorted(boxes, key=lambda box: box.left)
        left = [box for box in across if box.left <= across[0].left + near]
        right = across[len(left):]
        if (len(left) >= 2 and len(right) >= 2 and right[-1].left <= right[0].left + near
                and max(box.right for box in left) + near < right[0].left
                and abs(min(box.top for box in left) - min(box.top for box in right)) <= near):
            return sorted(left) + sorted(right)

    # Leave scattered labels and staggered columns in the order the author chose.
    if len(rows) >= 3 and all(len(row) == 1 for row in rows):
        if any(a[0].right < b[0].left or b[0].right < a[0].left for a, b in zip(rows, rows[1:], strict=False)):
            return boxes
    paired = [row for row in rows if len(row) == 2]
    if any(abs(a.left - b.left) > near for row in paired[1:] for a, b in zip(paired[0], row, strict=True)):
        return boxes
    if any(max(box.bottom for box in a) > b[0].top + near for a, b in zip(rows, rows[1:], strict=False)):
        return boxes
    return [box for row in rows for box in row]


def _cover_heading(spans: list[tuple[Any, int, int]]) -> bool:
    """Some covers put the title in a regular text box below the event name."""
    def size(shape: Any) -> int:
        if not shape.has_text_frame:
            return 0
        return max((int(node.get("sz")) for node in shape._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}rPr")
                    if re.fullmatch(r"[0-9]{1,6}", node.get("sz", ""))), default=0)

    others = max(size(shape) for shape, _, _ in spans[1:])
    return others > 0 and size(spans[0][0]) >= 1.5 * others


def _is_turned(group: Any) -> bool:
    """Whether a group is rotated or mirrored, or says so in a way that can't be read."""
    try:
        frame = group._element.xfrm
        return frame is not None and bool(frame.rot or frame.flipH or frame.flipV)
    except (AttributeError, TypeError, ValueError):
        return True


def _order_slide_lines(
    lines: list[str], spans: list[tuple[Any, int, int]], layouts: dict[tuple[Any, int], Any], *, cover: bool,
) -> None:
    if len(spans) < 2:
        return
    if cover and _cover_heading(spans):
        spans = spans[1:]
    boxes = []
    for shape, start, end in spans:
        try:
            position = shape._element.xfrm
            if position is None:
                # Each of the four coordinates would otherwise look up the same layout and master again.
                key = (shape.part.slide_layout.part, shape._element.ph_idx)
                if key not in layouts:
                    base = shape._base_placeholder
                    if base is not None and base._element.xfrm is None:
                        base = base._base_placeholder
                    layouts[key] = base._element.xfrm if base is not None else None
                position = layouts[key]
            if position is None or position.rot:
                return
            x, y, w, h = position.x, position.y, position.cx, position.cy
        except (AttributeError, KeyError, TypeError, ValueError):
            return
        if None in (x, y, w, h) or w <= 0 or h <= 0:
            return
        boxes.append(_SlideBox(y, x, x + w, y + h, start, end))
    ordered = _slide_order(boxes)
    if ordered != boxes:
        lines[boxes[0].start:] = [line for box in ordered for line in lines[box.start:box.end]]


def extract_pptx_text(
    content: bytes, places: list[tuple[int | str, str]] | None = None, also_screen: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Extract slide titles, text boxes, group shapes, tables, SmartArt, and speaker notes from PPTX.

    ``places`` gets the number and the text of each slide.
    """
    validate_pptx_archive(content)
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from pptx.oxml.ns import qn
    from pptx.shapes.autoshape import Shape
    from pptx.shapes.placeholder import SlidePlaceholder
    from pptx.table import _Cell

    shape_tag, nv, ph = qn("p:sp"), qn("p:nvPr"), qn("p:ph")

    def _slide_shapes(slide: Any) -> tuple[Any, list[Any]]:
        # Find the title and the other placeholders together. Asking for each one separately
        # repeats the same XPath queries for every box.
        title = None
        shapes = []
        for element in slide.shapes._spTree.iter_shape_elms():
            placeholder = element[0].find(nv + "/" + ph) if len(element) else None
            if element.tag == shape_tag:
                shape = (SlidePlaceholder if placeholder is not None else Shape)(element, slide.shapes)
            else:
                shape = slide.shapes._shape_factory(element)
            if title is None and placeholder is not None and placeholder.idx == 0:
                title = shape
            else:
                shapes.append(shape)
        return title, shapes

    def _frame_lines(tf: Any) -> list[str]:
        return [line for p in tf.paragraphs if (line := _clean_inline(p.text or ""))]

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        lookup = _zip_lookup(zf)

        @lru_cache(maxsize=None)
        def _diagram_lines(path: str) -> list[str]:
            """The words of one SmartArt drawing. Read once, however many slides name it."""
            lines: list[str] = []
            parts: list[str] | None = None
            try:
                with zf.open(path) as stream:
                    for event, elem in ET.iterparse(stream, events=("start", "end")):
                        local = _xml_local_name(elem.tag)
                        if event == "start" and local == "p":
                            parts = []
                        elif event == "end":
                            if parts is not None and local == "t" and elem.text:
                                parts.append(elem.text)
                            elif local == "p" and parts is not None:
                                if text := _clean_inline("".join(parts)):
                                    lines.append(text)
                                parts = None
                                elem.clear()
                            elif local in {"pt", "cxn"}:
                                elem.clear()
            except ET.ParseError:
                pass
            return lines

        try:
            prs = Presentation(io.BytesIO(content))
            if len(prs.slides) == 0:
                return "", _finalize_notes(["Presentation has no slides"])

            sections: list[str] = []
            notes: list[str] = []
            budget = TextBudget()
            read_parts: set[str] = set()

            file_order: list[str] = []
            layouts: dict[tuple[Any, int], Any] = {}
            for slide_idx, slide in enumerate(prs.slides, start=1):
                if budget.exhausted:
                    break
                if slide_idx > MAX_PPTX_SLIDES:
                    notes.append(f"Presentation exceeded {MAX_PPTX_SLIDES} slides; remaining slides were not read")
                    break

                slide_part_path = str(getattr(slide.part, "partname", "") or "").lstrip("/")
                if slide_part_path in read_parts:
                    notes.append(f"Slide {slide_idx} is the same as an earlier one and was not read again")
                    continue
                read_parts.add(slide_part_path)
                smartart_paths: dict[str, None] = {}
                comment_rels = rel_chart_count = 0
                for _, rel_type, target in (_parse_ooxml_rels(zf, lookup, slide_part_path) if slide_part_path else []):
                    rt, tl = rel_type.lower(), target.lower()
                    if (rt.endswith("/diagramdata") or (tl.startswith("ppt/diagrams/data") and tl.endswith(".xml"))):
                        if info := _tree_info(lookup, target):
                            smartart_paths[info.filename] = None
                    elif rt.endswith("/comments"):
                        comment_rels += 1
                    elif rt.endswith(("/chart", "/chartex")):
                        rel_chart_count += 1

                title_shape, shapes = _slide_shapes(slide)
                title = " ".join(_frame_lines(title_shape.text_frame)) if (title_shape is not None and title_shape.has_text_frame) else ""

                slide_header = budget.take(f"Slide {slide_idx}: {title}" if title else f"Slide {slide_idx}", sep_len=2 if sections else 0)
                if slide_header is None:
                    break

                slide_lines = [slide_header]
                original = [slide_header]
                body_lines: list[str] = []
                has_picture = False
                shape_chart_count = 0

                def _add_body(line: str) -> None:
                    if line and not budget.exhausted and (taken := budget.take(line, sep_len=1)):
                        body_lines.append(taken)
                        if also_screen is not None:
                            original.append(taken)

                group_capped = False
                stack = [(iter(shapes), [], None, 0, False)]
                while stack and not budget.exhausted:
                    children, spans, group, first, turned = stack[-1]
                    for shape in children:
                        if budget.exhausted:
                            break
                        try:
                            st = None if shape.has_text_frame else shape.shape_type
                        except NotImplementedError:
                            st = None  # A shape without a stated form can still hold text.
                        if st == MSO_SHAPE_TYPE.GROUP:
                            if len(stack) > MAX_PPTX_GROUP_DEPTH:
                                group_capped = True
                                continue
                            stack.append((iter(shape.shapes), [], shape, len(body_lines), turned or _is_turned(shape)))
                            break
                        if getattr(shape, "has_chart", False):
                            shape_chart_count += 1
                            continue
                        if st == MSO_SHAPE_TYPE.PICTURE:
                            has_picture = True
                        elif st == MSO_SHAPE_TYPE.PLACEHOLDER:
                            try:
                                _ = shape.image
                                has_picture = True
                            except (AttributeError, ValueError):
                                pass
                        start = len(body_lines)
                        if shape.has_table:
                            table = shape.table
                            # table.rows finds all rows again for each row that is asked for.
                            for row in table._tbl.tr_lst:
                                if budget.exhausted:
                                    break
                                # Asking an empty cell for its text would add some to the slide.
                                cells = [budget.cap_cell(" ".join(_frame_lines(_Cell(cell, table).text_frame))) if cell.txBody is not None else "" for cell in row.tc_lst]
                                if (row_text := " | ".join(cells)).strip(" |"):
                                    _add_body(row_text)
                        elif shape.has_text_frame:
                            for line in _frame_lines(shape.text_frame):
                                _add_body(line)
                        if len(body_lines) > start:
                            spans.append((shape, start, len(body_lines)))
                    else:
                        stack.pop()
                        # The places in a turned or mirrored group are not the places on the slide.
                        if not turned:
                            _order_slide_lines(body_lines, spans, layouts, cover=not stack and slide_idx == 1 and title_shape is None)
                        if stack and len(body_lines) > first:
                            stack[-1][1].append((group, first, len(body_lines)))
                if newer_shapes := _has_text_in_newer_shapes(slide._element):
                    notes.append(f"Slide {slide_idx} has shapes in a newer format that were not read")
                if group_capped:
                    notes.append(f"Slide {slide_idx} has deeply nested groups that were not read")

                for diagram_path in smartart_paths:
                    for line in _diagram_lines(diagram_path) if not budget.exhausted else ():
                        _add_body(line)

                slide_lines.extend(body_lines)
                speaker_notes: list[str] = []
                notes_path = str(slide.notes_slide.part.partname) if slide.has_notes_slide else ""
                notes_unread = bool(notes_path) and notes_path not in read_parts
                read_parts.add(notes_path)
                if (
                    not budget.exhausted
                    and notes_unread
                    and (notes_frame := slide.notes_slide.notes_text_frame) is not None
                    and (raw_notes := _frame_lines(notes_frame))
                    and (notes_hdr := budget.take("Notes:", sep_len=1)) is not None
                ):
                    slide_lines.append(notes_hdr)
                    for line in raw_notes:
                        if (taken := budget.take(line, sep_len=1)):
                            speaker_notes.append(taken)
                            slide_lines.append(taken)
                        if budget.exhausted:
                            break

                chart_count = max(rel_chart_count, shape_chart_count)
                if chart_count > 0:
                    notes.append(f"Slide {slide_idx} has {chart_count} chart{'s' if chart_count != 1 else ''} that {'was' if chart_count == 1 else 'were'} not read")
                if comment_rels > 0:
                    notes.append(f"Slide {slide_idx} has comments that were not read")
                if not (title or body_lines or speaker_notes) and not budget.exhausted:
                    if has_picture:
                        notes.append(f"Slide {slide_idx} has only pictures")
                    elif chart_count == 0 and comment_rels == 0 and not newer_shapes:
                        notes.append(f"Slide {slide_idx} is empty")

                if also_screen is not None:
                    original.extend(slide_lines[1 + len(body_lines):])
                    file_order.append("\n".join(original))
                sections.append("\n".join(slide_lines))
                if places is not None:
                    places.append((slide_idx, sections[-1]))

            budget.add_notes(notes)
            if also_screen is not None and file_order != sections:
                also_screen.append("\n\n".join(file_order))
            return "\n\n".join(sections), _finalize_notes(notes)
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            raise UnsafeArchiveError("PPTX archive is malformed or unreadable.") from exc


# ---------------------------------------------------------------------------
# HTML (streaming HTMLParser kept over lxml.html because libxml2 silently drops
# text past nesting depth 256/2048 and builds an unbounded DOM before budget)
# ---------------------------------------------------------------------------


# The same tags as the standard parser finds, but these patterns never step back, so they need no memory for it.
_ATTRIBUTE = r"""(?<=['"\t\n\r\f /])(?P<name>[^\t\n\r\f />][^\t\n\r\f /=>]*+)
    (?:[\t\n\r\f ]*+=[\t\n\r\f ]*(?:'[^']*+'|"[^"]*+"|(?!['"])[^>\t\n\r\f ]*+))?+[\t\n\r\f /]*+"""
_ATTRIBUTE_RE = re.compile(r"[\t\n\r\f /]*+" + _ATTRIBUTE, re.VERBOSE)
_TAG_RE = re.compile(rf"(?P<name>[a-zA-Z][^\t\n\r\f />]*+)[\t\n\r\f /]*+(?:{_ATTRIBUTE.replace('?P<name>', '?:')})*+>?+", re.VERBOSE)


_LONG_TAG = "HTML file has a tag that is too long to read safely."


class _PlainHTMLParser(HTMLParser):
    """Streaming plain-text HTML reader honouring inline hidden styles and text budget."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})
    _VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
    _BLOCK_TAGS = frozenset({
        "h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "section", "article",
        "header", "footer", "main", "aside", "nav", "blockquote", "address",
        "dt", "dd", "figcaption", "ul", "ol", "dl", "hr",
        "summary", "legend", "option", "button",
    })
    _P_CLOSERS = frozenset({
        "address", "article", "aside", "blockquote", "details", "div", "dl",
        "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3",
        "h4", "h5", "h6", "header", "hgroup", "hr", "main", "menu", "nav",
        "ol", "p", "pre", "search", "section", "table", "ul",
    })
    _AUTO_CLOSE: dict[str, tuple[frozenset[str], frozenset[str]]] = {
        "li": (frozenset({"li"}), frozenset({"ul", "ol", "menu", "table"})),
        "dt": (frozenset({"dt", "dd"}), frozenset({"dl", "table"})),
        "dd": (frozenset({"dt", "dd"}), frozenset({"dl", "table"})),
        "td": (frozenset({"td", "th"}), frozenset({"tr", "table", "thead", "tbody", "tfoot"})),
        "th": (frozenset({"td", "th"}), frozenset({"tr", "table", "thead", "tbody", "tfoot"})),
        "tr": (frozenset({"tr"}), frozenset({"table", "thead", "tbody", "tfoot"})),
        "option": (frozenset({"option"}), frozenset({"select"})),
        "body": (frozenset({"head"}), frozenset({"html"})),
    }
    _P_SCOPE = frozenset({"table", "td", "th", "caption", "svg", "template", "object"})

    def __init__(self, budget: TextBudget) -> None:
        super().__init__(convert_charrefs=True)
        self._budget = budget
        self._skip: list[str] = []
        self._skip_counts: dict[str, int] = {}
        self._open: list[tuple[str, bool]] = []
        self._tag_pos: dict[str, list[int]] = {}
        self._hidden_depth = self._svg_depth = self._pre_depth = self._buf_chars = 0
        self._hidden_has_text = self._in_title = self._title_done = self._in_li = False
        self.hidden_count = self.image_count = 0
        self._pre: list[str] = []
        self._title: list[str] = []
        self._buf: list[str] = []
        self._rows: list[list[list[str]]] = []
        self._cell_active: list[bool] = []
        self._blocks: list[str] = []

    def pass_on_waiting_text(self) -> None:
        """Hand over long text that the standard parser holds back because a sign like ``&amp;`` may be cut in half."""
        if len(self.rawdata) > _HTML_FEED_CHUNK_CHARS and self.rawdata[0] != "<" and not self.cdata_elem:
            # The longest name of a sign has 33 characters, so an earlier one is complete.
            cut = max(self.rawdata.rfind("&", 0, -34), 0)
            self.handle_data(unescape(self.rawdata[:cut]))
            self.rawdata = self.rawdata[cut:]

    def parse_starttag(self, i: int) -> int:
        return self._parse_tag(i, i + 1, super().parse_starttag)

    def parse_endtag(self, i: int) -> int:
        return self._parse_tag(i, i + 2, super().parse_endtag)

    def _parse_tag(self, i: int, name_at: int, parse: Callable[[int], int]) -> int:
        """Give the standard parser a very long tag without what this reader has no use for.

        That parser needs hundreds of bytes for each attribute. A picture kept inside a
        page is one long value, and such a page has to stay readable.
        """
        self._budget.tags += 1
        if self._budget.tags > MAX_HTML_TAGS:
            self._budget.exhausted = True
        rawdata = self.rawdata
        if len(rawdata) - i <= MAX_HTML_TAG_CHARS or not rawdata[name_at].isalpha():
            return parse(i)
        end = (match := _TAG_RE.match(rawdata, name_at)).end()
        if rawdata[end - 1] != ">":
            return -1  # The rest of the tag is still to come.
        if end - i <= MAX_HTML_TAG_CHARS:
            return parse(i)
        kept, position = [rawdata[i : match.end("name")]], match.end("name")
        for _ in range(MAX_HTML_TAG_PARTS + 1):
            if (attribute := _ATTRIBUTE_RE.match(rawdata, position)) is None:
                break
            if attribute["name"].lower() in {"hidden", "style"}:
                if attribute[0].count("&") > MAX_HTML_TAG_PARTS:
                    raise ValueError(_LONG_TAG)
                kept.append(attribute[0].strip("/ \t\n\r\f"))
            position = attribute.end()
        else:
            raise ValueError(_LONG_TAG)
        self.rawdata = " ".join(kept) + (" />" if rawdata[end - 2] == "/" else " >")
        try:
            parse(0)
        finally:
            self.rawdata = rawdata
        return end

    @staticmethod
    def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
        for raw_key, raw_val in attrs:
            key = raw_key.lower()
            if key == "hidden":
                return True
            if key == "style" and raw_val:
                if raw_val.count(";") > MAX_HTML_TAG_PARTS:
                    raise ValueError(_LONG_TAG)
                for decl in _CSS_COMMENT_RE.sub("", raw_val).split(";"):
                    if ":" not in decl:
                        continue
                    prop, val = decl.split(":", 1)
                    prop, val = prop.strip().lower(), val.strip().lower()
                    if val.endswith("important") and (rest := val[:-9].rstrip()).endswith("!"):
                        val = rest[:-1].rstrip()
                    if (prop == "display" and val == "none") or (prop == "visibility" and val in {"hidden", "collapse"}) or (prop == "font-size" and _CSS_ZERO_LENGTH_RE.match(val)):
                        return True
                    if prop == "opacity":
                        try:
                            num = float(val[:-1].strip() if val.endswith("%") else val)
                            if math.isfinite(num) and num == 0.0:
                                return True
                        except ValueError:
                            pass
        return False

    @property
    def _in_cell(self) -> bool:
        return bool(self._cell_active and self._cell_active[-1])

    def _emit(self, text: str) -> None:
        if text and not self._budget.exhausted and (taken := self._budget.take(text, sep_len=1 if self._blocks else 0)):
            self._blocks.append(taken)

    def _flush_buf(self) -> None:
        if not self._buf:
            return
        text = _clean_inline("".join(self._buf))
        self._buf.clear()
        self._buf_chars = 0
        if text:
            self._emit(f"- {text}" if self._in_li else text)

    def _flush_pre(self) -> None:
        if not self._pre:
            return
        cleaned = "".join(self._pre).strip("\n")
        self._pre.clear()
        self._buf_chars = 0
        if cleaned.strip():
            self._emit(cleaned)

    def _emit_row(self, row: list[list[str]]) -> None:
        row_text = " | ".join(_clean_inline("".join(c)) for c in row)
        if not row_text.strip(" |"):
            return
        if self._in_cell and self._rows and self._rows[-1] and len(self._rows) <= _MAX_NESTED_ROWS:
            self._rows[-1][-1].extend((" ", row_text, " "))
        else:
            self._emit(row_text)

    def _break_inline(self) -> None:
        if self._in_cell and self._rows and self._rows[-1]:
            self._rows[-1][-1].append(" ")
        elif self._in_li:
            self._buf.append(" ")
        elif self._pre_depth > 0:
            self._pre.append("\n")
        else:
            self._flush_buf()

    def _pop(self) -> None:
        tag, was_hidden = self._open.pop()
        self._tag_pos[tag].pop()
        if tag == "svg":
            self._svg_depth = max(0, self._svg_depth - 1)
        if was_hidden:
            self._hidden_depth = max(0, self._hidden_depth - 1)
            if self._hidden_depth == 0:
                self.hidden_count += int(self._hidden_has_text)
                self._hidden_has_text = False
            return
        if self._hidden_depth > 0 or tag == "svg":
            return
        if tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
            if self._pre_depth == 0:
                if self._in_cell and self._rows and self._rows[-1]:
                    self._rows[-1][-1].append(" ")
                elif self._in_li:
                    self._buf.append(" ")
                else:
                    self._flush_pre()
        elif tag == "title" and self._in_title:
            self._in_title = False
            if _clean_inline("".join(self._title)):
                self._title_done = True
        elif tag in {"td", "th"} and self._cell_active:
            self._cell_active[-1] = False
        elif tag == "tr" and self._rows:
            row = self._rows.pop()
            self._cell_active.pop()
            self._emit_row(row)
        elif tag == "li" and not self._in_cell:
            self._flush_buf()
            self._in_li = False
        elif tag in self._BLOCK_TAGS:
            self._break_inline()

    def _close_topmost(self, targets: frozenset[str], stop_at: frozenset[str]) -> None:
        target_idx = max((pos[-1] for t in targets if (pos := self._tag_pos.get(t))), default=-1)
        if target_idx < 0:
            return
        stop_idx = max((pos[-1] for s in stop_at if (pos := self._tag_pos.get(s))), default=-1)
        if stop_idx > target_idx:
            return
        while len(self._open) > target_idx:
            self._pop()

    def _push_skip(self, tag: str) -> None:
        self._skip.append(tag)
        self._skip_counts[tag] = self._skip_counts.get(tag, 0) + 1

    def _handle_void(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._hidden_depth > 0 or self._is_hidden(attrs):
            return
        if tag == "img":
            self.image_count += 1
        elif tag == "br":
            self._break_inline()
        elif tag == "hr" and not self._in_cell and not self._in_li and self._pre_depth == 0:
            self._flush_buf()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        # A browser ignores the slash, so <td/> opens a cell. Tags that hide what follows are
        # left alone: a page meant as XML would lose everything after <script src="..."/>.
        if tag in self._VOID_TAGS or tag in self._SKIP_TAGS or tag in {"title", "svg"} or self._svg_depth > 0:
            if not self._budget.exhausted and not self._skip:
                self._handle_void(tag, attrs)
        else:
            self.handle_starttag(tag, attrs)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._budget.exhausted:
            return
        tag = tag.lower()
        if self._skip:
            if tag in self._SKIP_TAGS:
                self._push_skip(tag)
            return
        if tag in self._P_CLOSERS:
            self._close_topmost(frozenset({"p"}), self._P_SCOPE)
        if (rule := self._AUTO_CLOSE.get(tag)) is not None:
            self._close_topmost(*rule)
        if tag in self._SKIP_TAGS or (tag == "title" and self._svg_depth > 0):
            self._push_skip(tag)
            return
        if tag in self._VOID_TAGS:
            self._handle_void(tag, attrs)
            return

        is_hidden = self._is_hidden(attrs)
        if len(self._open) >= MAX_HTML_OPEN_TAGS:
            raise ValueError("HTML file nests its tags too deeply to read safely.")
        self._tag_pos.setdefault(tag, []).append(len(self._open))
        self._open.append((tag, is_hidden))
        if tag == "svg":
            self._svg_depth += 1
        if is_hidden:
            if self._hidden_depth == 0:
                self._hidden_has_text = False
            self._hidden_depth += 1
            return
        if self._hidden_depth > 0:
            return

        if tag == "pre":
            if self._pre_depth == 0:
                if self._in_cell and self._rows and self._rows[-1]:
                    self._rows[-1][-1].append(" ")
                elif self._in_li:
                    self._buf.append(" ")
                else:
                    self._flush_buf()
            self._pre_depth += 1
        elif tag == "title":
            if not self._title_done:
                self._in_title = True
            else:
                self._push_skip("title")
        elif tag in {"table", "tr"}:
            if self._in_cell and self._rows and self._rows[-1]:
                self._rows[-1][-1].append(" ")
            else:
                self._flush_buf()
            if tag == "tr":
                self._rows.append([])
                self._cell_active.append(False)
        elif tag in {"td", "th"}:
            if not self._rows:
                self._rows.append([])
                self._cell_active.append(False)
            self._rows[-1].append([])
            self._cell_active[-1] = True
        elif tag == "li":
            if self._in_cell and self._rows and self._rows[-1]:
                self._rows[-1][-1].append(" ")
            else:
                self._flush_buf()
                self._in_li = True
        elif tag in self._BLOCK_TAGS:
            self._break_inline()

    def handle_endtag(self, tag: str) -> None:
        if self._budget.exhausted:
            return
        tag = tag.lower()
        if self._skip:
            if self._skip_counts.get(tag, 0) > 0:
                while self._skip:
                    popped = self._skip.pop()
                    self._skip_counts[popped] -= 1
                    if popped == tag:
                        break
            return
        if tag in self._VOID_TAGS:
            return
        if not (positions := self._tag_pos.get(tag)):
            return
        target_idx = positions[-1]
        while len(self._open) > target_idx:
            self._pop()

    def handle_data(self, data: str) -> None:
        if self._budget.exhausted or self._skip or not data:
            return
        if self._hidden_depth > 0:
            if data.strip():
                self._hidden_has_text = True
            return
        if self._in_title:
            self._title.append(data)
            return
        if self._in_cell and self._rows and self._rows[-1]:
            self._rows[-1][-1].append(data)
            self._buf_chars += len(data)
            if self._buf_chars > self._budget.max_chars + 4096:
                while self._open:
                    self._pop()
            return
        if self._pre_depth > 0 and not self._in_li:
            norm = data.replace("\r\n", "\n").replace("\r", "\n")
            limit = self._budget.remaining + 4096
            if self._buf_chars + len(norm) > limit:
                if (take_len := max(0, limit - self._buf_chars)) > 0:
                    self._pre.append(norm[:take_len])
                self._flush_pre()
                return
            self._pre.append(norm)
            self._buf_chars += len(norm)
            return
        self._buf.append(data)
        self._buf_chars += len(data)
        if self._buf_chars > self._budget.max_chars + 4096:
            self._flush_buf()

    def get_text(self) -> str:
        while self._open:
            self._pop()
        self._flush_pre()
        self._flush_buf()
        while self._rows and not self._budget.exhausted:
            if self._cell_active:
                self._cell_active.pop(0)
            self._emit_row(self._rows.pop(0))
        title = _clean_inline("".join(self._title))
        blocks = list(self._blocks)
        if title and (not blocks or blocks[0] != title) and (taken := self._budget.take(title, sep_len=1 if blocks else 0)):
            blocks.insert(0, taken)
        return "\n".join(blocks).strip()


def extract_html_text(
    content: bytes,
    *,
    charset_hint: str | None = None,
    _budget: TextBudget | None = None,
) -> tuple[str, list[str]]:
    """Extract readable plain text from HTML bytes while honouring declared charsets."""
    if not content or not content.strip():
        raise ValueError("HTML file is empty.")
    if len(content) > MAX_HTML_BYTES:
        raise ValueError("HTML file exceeds the size limit.")
    has_wide_bom = content.startswith(
        (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)
    )
    if not has_wide_bom and b"\x00" in content[:4096]:
        raise ValueError("HTML file appears to be binary or unreadable.")

    head = content[:HTML_CHARSET_SNIFF_BYTES].decode("latin-1", errors="ignore")
    declared = m.group(1) if (m := _XML_ENCODING_RE.search(head) or _META_CHARSET_RE.search(head)) else None
    if not declared:
        for tag_match in _META_CONTENT_TYPE_RE.finditer(head):
            if (cm := _CONTENT_CHARSET_RE.search(tag_match.group(0))):
                declared = cm.group(1)
                break
    html_str, decode_note = _decode_bytes(content, declared or charset_hint)

    standalone = _budget is None
    budget = TextBudget() if _budget is None else _budget
    parser = _PlainHTMLParser(budget=budget)
    offset = 0
    while offset < len(html_str) and not budget.exhausted:
        # The parser starts again at a tag, comment or script that has not ended. When each
        # piece is as long as what is waiting, that adds up to a few readings and no more.
        size = max(_HTML_FEED_CHUNK_CHARS, len(parser.rawdata))
        parser.feed(html_str[offset : offset + size])
        offset += size
        parser.pass_on_waiting_text()
    parser.close()

    text = parser.get_text()
    notes = [decode_note] if decode_note else []
    if parser.hidden_count > 0:
        notes.append(f"{parser.hidden_count} hidden part{' of this page was' if parser.hidden_count == 1 else 's of this page were'} left out")
    if parser.image_count > 0:
        notes.append(f"{parser.image_count} image{' was' if parser.image_count == 1 else 's were'} not read")
    if standalone and not text:
        notes.append("HTML document contained no readable text")
    if standalone:
        budget.add_notes(notes)
        return text, _finalize_notes(notes)
    return text, notes


# ---------------------------------------------------------------------------
# EML
# ---------------------------------------------------------------------------


class _UnsafeEmailError(ValueError):
    """An email that would take too much work or memory to read."""


class _HeaderLimits:
    """How much work the headers of one email may take, each and all together.

    Names and subjects count, and so do content types and file names, also in forwarded
    messages. A header that nobody reads costs nothing.
    """

    def __init__(self) -> None:
        self.work = self.count = 0
        self.notes: list[str] = []

    def bounded(self, name: str, value: str) -> tuple[str, bool]:
        """Shorten one raw header, and count it towards the limit of the file. Also says whether to read it plainly."""
        longest = next(chars for spent, chars in _EML_HEADER_STEPS if self.work >= spent)
        if name.lower().startswith("content-"):
            longest = max(longest, 1_000)  # What a part is matters more than a long list of names.
        plainly = len(value) > longest and name.lower() in _EML_PLAIN_HEADERS
        if plainly:
            longest = MAX_EML_PLAIN_HEADER_CHARS
        if len(value) > longest:
            marks = (",;", " \n") if name.lower() in {"from", "to", "cc"} else (" ,;\n",)  # Not inside an address.
            cuts = (max(value.rfind(mark, longest - longest // 4, longest) for mark in group) for group in marks)
            value = value[: next((cut for cut in cuts if cut > 0), longest)]
            label = {"subject": "Subject ", "from": "From ", "to": "To ", "cc": "Cc "}.get(name.lower(), "")
            if (note := f"A very long {label}header of this email was shortened") not in self.notes:
                self.notes.append(note)
        self.work += 10 + (len(value) // 50 if plainly else len(value) + len(value) ** 2 // 6_000)
        if self.work > MAX_EML_HEADER_WORK:
            raise _UnsafeEmailError("EML file has too many long headers to read safely.")
        return value, plainly


class _BoundedPolicy(email_policy.EmailPolicy):
    """The standard rules for reading an email. Every header that is read passes through here."""

    limits: _HeaderLimits
    parsed: Callable[[str, str], Any]

    def __init__(self) -> None:
        super().__init__()
        limits, parse = _HeaderLimits(), super().header_fetch_parse

        def _read(name: str, value: str) -> str:
            value, plainly = limits.bounded(name, value)
            try:
                return _decode_raw_header(value) if plainly else parse(name, value)
            except Exception:  # Some broken headers end the standard reader, for example with too many brackets.
                return _decode_raw_header(value)

        # A policy does not let its settings change, but these belong to one file.
        object.__setattr__(self, "limits", limits)
        object.__setattr__(self, "parsed", lru_cache(maxsize=32)(_read))

    def header_source_parse(self, sourcelines: list[str]) -> tuple[str, str]:
        self.limits.count += 1
        if self.limits.count > MAX_EML_HEADERS:
            raise _UnsafeEmailError("EML file has too many headers to read safely.")
        return super().header_source_parse(sourcelines)

    def header_fetch_parse(self, name: str, value: Any) -> Any:
        return value if hasattr(value, "name") else self.parsed(name, value)


def _decode_raw_header(raw_value: str) -> str:
    """Read the coded words of a header, such as =?utf-8?q?Ren=C3=A9?=, in one pass over the text.

    Python's own reader loses the space between a coded word and the plain text on the next line, and
    takes time with the square of the length.
    """
    parts: list[str] = []
    coded: list[bytes] = []  # Words that follow each other in one charset: a letter can begin in one and end in the next.
    charset, end = "", 0

    def finish() -> None:
        if coded:
            parts.append(_decode_bytes(b"".join(coded), charset)[0])
            coded.clear()

    def plain(text: str) -> None:
        if _UNCODED_LETTERS_RE.search(text):
            text = _decode_bytes(text.encode("utf-8", "surrogateescape"))[0]
        parts.append(text)

    at = 0
    while (match := _CODED_WORD_RE.search(raw_value, at)) and (stop := raw_value.find("?=", match.end())) >= 0:
        at = stop + 2
        name, body = match[1].split("*")[0].lower(), raw_value[match.end():stop].encode("utf-8", "surrogateescape")
        try:
            raw = binascii.a2b_qp(body, header=True) if match[2] in "qQ" else binascii.a2b_base64(body + b"=" * (-len(body) % 4))
        except binascii.Error:
            continue  # It stays as it stands.
        between = raw_value[end:match.start()]
        if between.strip() or not end:
            finish()
            plain(between)
        elif name != charset:
            finish()
        charset, end = name, at
        coded.append(raw)
    finish()
    plain(raw_value[end:])
    return _clean_inline("".join(parts))


def _extract_email_headers(
    msg: Message, *, header_order: tuple[str, ...], notes: list[str], budget: TextBudget, sep_before_first: int = 0
) -> list[str]:
    lines: list[str] = []
    limits: _HeaderLimits = msg.policy.limits
    for name in header_order:
        if budget.exhausted:
            break
        try:
            values = [c for item in (msg.get_all(name) or []) if (c := _clean_inline(str(item)))]
        except _UnsafeEmailError:
            raise
        except Exception:
            values = []
        if not values:
            try:
                raws = [limits.bounded(k, raw)[0] for k, raw in msg.raw_items() if k.lower() == name.lower()]
                values = [c for raw in raws if (c := _decode_raw_header(raw))]
            except _UnsafeEmailError:
                raise
            except Exception:
                values = []
        if not values:
            continue
        if name == "From":
            if len(values) > 1 or sum(1 for _, addr in getaddresses(values) if "@" in addr) > 1:
                if (note := "This email names more than one sender") not in notes:
                    notes.append(note)
            for value in values:
                if (taken := budget.take(f"From: {value}", sep_len=1 if lines else sep_before_first)):
                    lines.append(taken)
                if budget.exhausted:
                    break
        elif (taken := budget.take(
            f"{name}: {', '.join(values)}" if name in {"To", "Cc"} else f"{name}: {values[0]}",
            sep_len=1 if lines else sep_before_first,
        )):
            lines.append(taken)
    return lines


def _is_encrypted_smime(part: Message) -> bool:
    ctype = (part.get_content_type() or "").lower()
    return ctype == "multipart/encrypted" or (
        ctype in {"application/pkcs7-mime", "application/x-pkcs7-mime"}
        and (part.get_param("smime-type") or "").strip().lower() != "signed-data"
    )


def _part_bytes(part: Message) -> bytes:
    """Return decoded leaf payload bytes via policy.default without manual CTE decoding."""
    if isinstance((raw := part.get_payload(decode=True)), bytes):
        return raw
    try:
        content = part.get_content()
    except _UnsafeEmailError:
        raise
    except Exception:
        return b""
    return content if isinstance(content, bytes) else (content.encode("utf-8", errors="replace") if isinstance(content, str) else b"")


def _part_filename(part: Message) -> str | None:
    try:
        if not (fname := part.get_filename()):
            return None
        return _decode_raw_header(fname)
    except _UnsafeEmailError:
        raise
    except Exception:
        return None


def _is_file_in_version(part: Message) -> bool:
    """Whether a part of a version that was not chosen is a file, and not that version's own text or picture."""
    if part.get_content_disposition() == "attachment":
        return True
    if not _part_filename(part) or part.get_content_type() in {
        "text/plain", "text/html", "application/pgp-signature", "application/pkcs7-signature",
    }:
        return False
    return part.get_content_maintype() != "image" or not (part.get("Content-ID") or part.get_content_disposition() == "inline")


def _mail_html_bytes(raw: bytes, charset: str | None) -> bytes:
    """Drop a few stray zero bytes, as mail programs do. In UTF-16 and UTF-32 they are half of a letter."""
    if b"\x00" not in raw or raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return raw
    if re.match(r"\W*(?:(?:utf|u)[-_]?(?:16|32)|(?:iso-10646-)?ucs-?[24])", charset or "", re.IGNORECASE):
        # The mark in front tells the HTML reader which encoding this is.
        return codecs.BOM_UTF16_BE + _decode_bytes(raw, charset)[0].encode("utf-16-be", errors="replace")
    if raw.count(b"\x00") > 1 + len(raw) // 100:
        return raw
    cleaned = raw.replace(b"\x00", b"")
    if charset is None:
        try:
            cleaned.decode("utf-8")
        except UnicodeDecodeError:
            if _UTF16_TAG.search(raw):
                return raw  # UTF-16 that nobody declared.
    return cleaned


def _extract_eml_part_blocks(part: Message, *, notes: list[str], budget: TextBudget, depth: int = 0) -> list[str]:
    """Extract ordered text blocks from a MIME tree, choosing alternatives within multipart/alternative."""
    if budget.exhausted:
        return []
    if depth > MAX_EML_NESTING_DEPTH:
        if (limit_note := "Email nesting exceeded the reader's limit; deeper parts were not read") not in notes:
            notes.append(limit_note)
        return []
    if _is_encrypted_smime(part):
        raise ValueError("Encrypted EML messages are not supported.")

    def _att_note(fname: str | None, ct: str) -> str:
        safe = _sanitize_note_text(fname, MAX_NOTE_NAME_CHARS) if fname else ""
        return f"Attachment not read: {safe}" if safe else f"Attachment not read: unnamed ({_sanitize_note_text(ct, MAX_NOTE_NAME_CHARS) or 'unknown'})"

    disposition = (part.get_content_disposition() or "").lower()
    filename = _part_filename(part)
    ctype = (part.get_content_type() or "text/plain").lower()

    if ctype in {"message/delivery-status", "message/global-delivery-status"}:
        blocks: list[str] = []
        payload = part.get_payload()
        subs = [s for s in payload if isinstance(s, Message)] if isinstance(payload, list) else []
        for sub in (subs or [part]):
            if budget.exhausted:
                break
            sub_lines = [f"{k}: {v}" for k, raw_v in sub.items() if (v := _clean_inline(str(raw_v)))] if subs else []
            if not sub_lines and (raw_sub := _part_bytes(sub)).strip():
                if (cleaned := _decode_bytes(raw_sub, sub.get_content_charset())[0].replace("\r\n", "\n").replace("\r", "\n").strip()):
                    sub_lines.append(cleaned)
            if sub_lines and (taken := budget.take("\n".join(sub_lines), sep_len=2)):
                blocks.append(taken)
        return blocks

    if ctype in {"message/rfc822", "message/global"}:
        payload = part.get_payload()
        inner_msgs = [s for s in payload if isinstance(s, Message)] if isinstance(payload, list) else ([payload] if isinstance(payload, Message) else [])
        blocks = []
        for inner_msg in inner_msgs:
            if _is_encrypted_smime(inner_msg):
                raise ValueError("Encrypted EML messages are not supported.")
            if budget.exhausted or (fwd_header := budget.take("Forwarded message", sep_len=2)) is None:
                break
            fwd_lines = [
                fwd_header,
                *_extract_email_headers(inner_msg, header_order=_FORWARDED_HEADER_ORDER, notes=notes, budget=budget, sep_before_first=1),
                *_extract_eml_part_blocks(inner_msg, notes=notes, budget=budget, depth=depth + 1),
            ]
            blocks.append("\n".join(fwd_lines))
        return blocks

    if part.is_multipart():
        if disposition == "attachment":
            notes.append(_att_note(filename, ctype))
            return []
        subparts = part.get_payload()
        msg_subparts = [s for s in subparts if isinstance(s, Message)] if isinstance(subparts, list) else []
        if ctype == "multipart/alternative":
            groups: tuple[list[Message], list[Message], list[Message]] = ([], [], [])
            for sub in msg_subparts:
                if _is_encrypted_smime(sub):
                    raise ValueError("Encrypted EML messages are not supported.")
                s_disp, s_name, s_ct = (sub.get_content_disposition() or "").lower(), _part_filename(sub), (sub.get_content_type() or "text/plain").lower()
                if not sub.is_multipart() and (s_disp == "attachment" or (s_name and s_disp != "inline")):
                    notes.append(_att_note(s_name, s_ct))
                elif s_ct == "text/plain":
                    groups[0].append(sub)
                elif s_ct == "text/html" or (sub.is_multipart() and s_ct == "multipart/related"):
                    groups[1].append(sub)
                else:
                    groups[2].append(sub)
            for idx, group in enumerate(groups):
                if not group:
                    continue
                chosen, g_notes = [], []
                for sub in group:
                    if not budget.exhausted:
                        chosen.extend(_extract_eml_part_blocks(sub, notes=g_notes, budget=budget, depth=depth + 1))
                if chosen:
                    notes.extend(g_notes)
                    # A file can hang inside a version of the text that was not chosen.
                    for leaf in (leaf for later in groups[idx + 1:] for sub in later for leaf in sub.walk()):
                        if not leaf.is_multipart() and _is_file_in_version(leaf):
                            name = _part_filename(leaf)
                            notes.append(_att_note(name, leaf.get_content_type()))
                    return chosen
                if idx > 0:
                    notes.extend(g_notes)
            return []
        blocks = []
        for sub in msg_subparts:
            if not budget.exhausted:
                blocks.extend(_extract_eml_part_blocks(sub, notes=notes, budget=budget, depth=depth + 1))
        return blocks

    if disposition == "attachment" or (filename and disposition != "inline"):
        notes.append(_att_note(filename, ctype))
        return []
    if ctype in {"text/plain", "text/rfc822-headers"}:
        decoded, decode_note = _decode_bytes(_part_bytes(part), part.get_content_charset())
        if decode_note:
            notes.append(decode_note)
        cleaned = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
        return [taken] if (cleaned and (taken := budget.take(cleaned, sep_len=2))) else []
    if ctype == "text/html":
        if not (raw := _part_bytes(part)).strip():
            return []
        raw = _mail_html_bytes(raw, part.get_content_charset())
        try:
            html_text, html_notes = extract_html_text(raw, charset_hint=part.get_content_charset(), _budget=budget)
        except ValueError:
            notes.append("An HTML part of this email could not be read")
            return []
        notes.extend(html_notes)
        return [html_text] if html_text else []
    if ctype not in {"application/pgp-signature", "application/pkcs7-signature"}:
        notes.append(_att_note(filename, ctype))
    return []


def extract_eml_text(content: bytes) -> tuple[str, list[str]]:
    """Extract headers, body, forwarded messages, and delivery reports from an EML message."""
    if not content or not content.strip():
        raise ValueError("EML file is empty.")
    if len(content) > MAX_EML_BYTES:
        raise ValueError("EML file exceeds the size limit.")
    if b"\x00" in re.split(rb"\r?\n\r?\n", content[:1024], maxsplit=1)[0]:
        raise ValueError("EML file is malformed or unreadable.")
    if content.count(b"\n") > MAX_EML_LINES:
        raise ValueError("EML file has too many lines to read safely.")
    part_count = 0
    policy = _BoundedPolicy()
    parser: BytesFeedParser | None = None

    def _bounded_factory(*args: Any, **kwargs: Any) -> Message:
        nonlocal part_count
        part_count += 1
        if part_count > MAX_EML_PARTS:
            raise _UnsafeEmailError(f"EML file contains too many parts (>{MAX_EML_PARTS}).")
        # Each line is compared with the end mark of every part that is still open.
        if parser is not None and len(parser._input._eofstack) > MAX_EML_OPEN_PARTS:
            raise _UnsafeEmailError("EML file nests its parts too deeply to read safely.")
        return policy.message_factory(*args, **kwargs)

    try:
        parser = BytesFeedParser(_factory=_bounded_factory, policy=policy)
        # Split lines only on LF (covering CRLF), so a bare CR never starts a new header
        # in the outer email or in any forwarded message/rfc822 part.
        parser._input._partial = io.StringIO(newline="\n")
        parser.feed(content)
        msg = parser.close()
    except _UnsafeEmailError:
        raise
    except Exception as exc:
        raise ValueError("EML file is malformed or unreadable.") from exc
    if not ({k.lower() for k in msg.keys()} & _RECOGNIZED_EMAIL_HEADERS):
        raise ValueError("EML file is malformed or missing standard email headers.")
    if _is_encrypted_smime(msg):
        raise ValueError("Encrypted EML messages are not supported.")

    notes = ["Email header block broke off early or was malformed"] if any(
        isinstance(d, _HEADER_BREAK_DEFECTS) for d in getattr(msg, "defects", ())
    ) else []
    budget = TextBudget()
    header_lines = _extract_email_headers(msg, header_order=_EMAIL_HEADER_ORDER, notes=notes, budget=budget)
    marker = budget.take("Message:", sep_len=3) or "" if (header_lines and not budget.exhausted) else ""
    body = "\n\n".join(_extract_eml_part_blocks(msg, notes=notes, budget=budget, depth=0))

    sections = ["\n".join(header_lines)] if header_lines else []
    if body:
        sections.append(f"{marker}\n{body}" if marker else body)
    elif not header_lines:
        raise ValueError("EML file contains no readable headers or body.")
    elif not budget.exhausted:
        notes.append("Email message had no readable text body")
    notes[:0] = policy.limits.notes
    budget.add_notes(notes)
    return "\n\n".join(sections), _finalize_notes(notes)


__all__ = [
    "BUDGET_EXCEEDED_NOTE", "MAX_CELL_CHARS", "MAX_DOCUMENT_CHARS", "MAX_EML_BYTES",
    "MAX_EML_PARTS", "MAX_HTML_BYTES", "MAX_NOTE_CHARS", "MAX_NOTE_NAME_CHARS",
    "MAX_PPTX_SLIDES", "MAX_READ_NOTES", "MAX_XLSX_COLS_PER_ROW", "MAX_XLSX_ROWS_PER_SHEET",
    "MAX_XLSX_TOTAL_CELLS", "TextBudget", "extract_eml_text", "extract_html_text",
    "extract_docx_text", "extract_pptx_text", "extract_xlsx_text",
]
