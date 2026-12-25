"""Local-only text extractors for XLSX, PPTX, EML, and HTML files.

Each extractor accepts raw file bytes and returns ``(text, notes)``, where
``notes`` is a bounded list of short plain-language notes describing anything
that was not read.

Hidden-text filtering for HTML pages and HTML emails inspects only the HTML
``hidden`` attribute and inline ``style`` attributes; ``<style>`` blocks and
external style sheets are not evaluated.

No extractor performs network access or resolves external XML entities.
"""

from __future__ import annotations

import codecs
import datetime
import io
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from email import errors as email_errors
from email import policy as email_policy
from email.feedparser import BytesFeedParser
from email.header import decode_header, make_header
from email.message import Message
from email.utils import getaddresses
from html.parser import HTMLParser
from typing import Any

from .archive_safety import UnsafeArchiveError, normalize_archive_member_name, validate_pptx_archive, validate_xlsx_archive

MAX_CELL_CHARS = 32_767
MAX_DOCUMENT_CHARS = 5_000_000
BUDGET_EXCEEDED_NOTE = "The file is longer than the reader's limit; the rest was not read"
MAX_READ_NOTES, MAX_NOTE_CHARS, MAX_NOTE_NAME_CHARS = 50, 200, 80
MAX_XLSX_ROWS_PER_SHEET, MAX_XLSX_COLS_PER_ROW, MAX_XLSX_TOTAL_CELLS = 10_000, 200, 100_000
MAX_PPTX_SLIDES, MAX_PPTX_GROUP_DEPTH = 500, 128
MAX_EML_NESTING_DEPTH, MAX_EML_BYTES, MAX_EML_PARTS = 32, 20 * 1024 * 1024, 2000
MAX_HTML_BYTES = 25 * 1024 * 1024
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
# Markup in UTF-16, in either byte order: every plain letter comes with a zero byte.
_UTF16_TAG = re.compile(rb"<\x00[!-~]\x00|\x00<\x00[!-~]")

_META_CHARSET_RE = re.compile(r"""<meta\b[^<>]{0,1024}\bcharset\s{0,16}=\s{0,16}["']?\s{0,16}([A-Za-z0-9._-]+)""", re.IGNORECASE)
_META_CONTENT_TYPE_RE = re.compile(r"""<meta\b[^<>]{0,1024}\bhttp-equiv\s{0,16}=\s{0,16}["']?content-type["']?[^<>]{0,1024}>""", re.IGNORECASE)
_CONTENT_CHARSET_RE = re.compile(r"""\bcharset\s{0,16}=\s{0,16}["']?\s{0,16}([A-Za-z0-9._-]+)""", re.IGNORECASE)
_XML_ENCODING_RE = re.compile(r"""<\?xml\b[^<>]{0,1024}\bencoding\s{0,16}=\s{0,16}["']([A-Za-z0-9._-]+)["']""", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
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


class TextBudget:
    """Shared character budget used by all four office/web/email readers."""

    def __init__(self, max_chars: int | None = None, max_cell_chars: int | None = None) -> None:
        self.max_chars = MAX_DOCUMENT_CHARS if max_chars is None else max_chars
        self.max_cell_chars = MAX_CELL_CHARS if max_cell_chars is None else max_cell_chars
        self.used = 0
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
    return _WHITESPACE_RE.sub(" ", _LINE_END_CHARS_RE.sub(" ", text.replace("\xa0", " "))).strip()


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
                if getattr(info, "_is_text_encoding", True):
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
    raw_str = value if isinstance(value, str) else str(value)
    if len(raw_str) > budget.max_cell_chars:
        cleaned = _clean_inline(raw_str[: budget.max_cell_chars + 1024])
        if len(cleaned) > budget.max_cell_chars:
            return budget.cap_cell(cleaned)
        if raw_str[budget.max_cell_chars + 1024 :].strip():
            budget.cell_truncated = True
        return cleaned
    return budget.cap_cell(_clean_inline(raw_str))


def extract_xlsx_text(content: bytes) -> tuple[str, list[str]]:
    """Extract sheet names and cell rows from an XLSX workbook using a single workbook load."""
    validate_xlsx_archive(content)
    import openpyxl
    from openpyxl.utils.cell import column_index_from_string

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        lookup = _zip_lookup(zf)
        if (wb_info := _zip_info(lookup, "xl/workbook.xml")) is None:
            raise UnsafeArchiveError("XLSX archive is malformed or unreadable.")
        try:
            wb_root = ET.fromstring(zf.read(wb_info))
        except ET.ParseError as exc:
            raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from exc

        rel_map = {rid: (rt, tgt) for rid, rt, tgt in _parse_ooxml_rels(zf, lookup, "xl/workbook.xml")}
        info_by_name: dict[str, tuple[str, bool, bool, int, bool]] = {}
        for idx, elem in enumerate((e for e in wb_root.iter() if _xml_local_name(e.tag) == "sheet"), start=1):
            name = elem.attrib.get("name") or f"Sheet{idx}"
            rel_id = next((v for k, v in elem.attrib.items() if _xml_local_name(k) == "id"), "")
            rel_type, target = rel_map.get(rel_id, ("", ""))
            is_chartsheet = rel_type.lower().endswith("/chartsheet") or "chartsheets/" in target.lower()
            has_comments, charts, has_boxes = False, 0, False
            if target and not is_chartsheet:
                for _, st_raw, s_tgt in _parse_ooxml_rels(zf, lookup, target):
                    st = st_raw.lower()
                    if st.endswith(("/comments", "/threadedcomment")) or "comments" in posixpath.basename(s_tgt.lower()):
                        has_comments = True
                    elif st.endswith("/drawing"):
                        if (d_info := _zip_info(lookup, s_tgt)) is not None:
                            has_boxes = has_boxes or bool(_DRAWN_TEXT_RE.search(zf.read(d_info).replace(b"\x00", b"")))
                        charts += sum(
                            1 for _, dt, d_tgt in _parse_ooxml_rels(zf, lookup, s_tgt)
                            if dt.lower().endswith(("/chart", "/chartex")) or "/charts/chart" in d_tgt.lower()
                        )
                    elif st.endswith(("/chart", "/chartex")):
                        charts += 1
            info_by_name[name] = (target, is_chartsheet, has_comments, charts, has_boxes)

        def _count_uncached_formulas(sheet_path: str, max_rows: int) -> tuple[int, bool]:
            if not sheet_path or (s_info := _zip_info(lookup, sheet_path)) is None:
                return 0, False
            missing, extra_cols, row_num, cur_col = 0, False, 0, 0
            try:
                with zf.open(s_info) as stream:
                    for event, elem in ET.iterparse(stream, events=("start", "end")):
                        local = _xml_local_name(elem.tag)
                        if event == "start" and local == "row":
                            r_attr = elem.attrib.get("r")
                            row_num = int(r_attr) if (r_attr and r_attr.isdigit()) else row_num + 1
                            cur_col = 0
                            if row_num > max_rows:
                                break
                        elif event == "end" and local == "c":
                            if row_num <= max_rows:
                                letters = (elem.attrib.get("r") or "").rstrip("0123456789")
                                try:
                                    col_idx = column_index_from_string(letters) - 1 if letters.isalpha() else cur_col
                                except ValueError:
                                    col_idx = cur_col
                                cur_col = col_idx + 1
                                ctype = elem.attrib.get("t") or ""
                                has_f = any(_xml_local_name(ch.tag) == "f" for ch in elem)
                                has_v = any(
                                    _xml_local_name(ch.tag) == "v" and ch.text is not None and (ch.text != "" or ctype == "str")
                                    for ch in elem
                                )
                                if has_f and not has_v:
                                    if col_idx < MAX_XLSX_COLS_PER_ROW:
                                        missing += 1
                                    else:
                                        extra_cols = True
                            elem.clear()
                        elif event == "end" and local == "row":
                            elem.clear()
            except ET.ParseError:
                pass
            return missing, extra_cols

        def _read_with_openpyxl(raw_bytes: bytes, initial_notes: list[str]) -> tuple[str, list[str]]:
            wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
            try:
                budget = TextBudget()
                sections: list[str] = []
                notes = list(initial_notes)
                total_cells, cell_cap_hit = 0, False

                for sheet_name in wb.sheetnames:
                    ws = wb[sheet_name]
                    info = info_by_name.get(sheet_name)
                    safe_sheet = _sanitize_note_text(sheet_name, MAX_NOTE_NAME_CHARS) or "Sheet"

                    if getattr(ws, "sheet_state", "visible") != "visible":
                        notes.append(f"Sheet {safe_sheet} is hidden")
                    if not hasattr(ws, "iter_rows") or (info is not None and info[1]):
                        notes.append(f"Sheet {safe_sheet} is a chart sheet and was not read")
                        continue
                    if info is not None:
                        if info[2]:
                            notes.append(f"Sheet {safe_sheet} has comments that were not read")
                        if info[4]:
                            notes.append(f"Sheet {safe_sheet} has text boxes that were not read")
                        if info[3] > 0:
                            notes.append(f"Sheet {safe_sheet} has {info[3]} chart{'s' if info[3] != 1 else ''} that {'was' if info[3] == 1 else 'were'} not read")
                    if budget.exhausted:
                        break
                    if cell_cap_hit:
                        notes.append(f"Sheet {safe_sheet} was not read because the workbook exceeded {MAX_XLSX_TOTAL_CELLS} cells")
                        continue
                    clean_sheet = _clean_inline(sheet_name) or "Sheet"
                    if (header_line := budget.take(f"Sheet: {clean_sheet}", sep_len=2 if sections else 0)) is None:
                        break

                    ws.reset_dimensions()  # The size a file states can be wrong, and rows past it would be lost.
                    sheet_lines = [header_line]
                    non_empty_rows = rows_scanned = 0
                    cols_capped = rows_capped = False

                    for row_idx, val_row in enumerate(ws.iter_rows(values_only=True), start=1):
                        if row_idx > MAX_XLSX_ROWS_PER_SHEET:
                            rows_capped = True
                            notes.append(f"Sheet {safe_sheet} exceeded {MAX_XLSX_ROWS_PER_SHEET} rows; remaining rows were not read")
                            break
                        rows_scanned = row_idx
                        if len(val_row) > MAX_XLSX_COLS_PER_ROW and any(c is not None for c in val_row[MAX_XLSX_COLS_PER_ROW:]):
                            cols_capped = True

                        cells: list[str] = []
                        row_chars = 0
                        row_limit = max(0, budget.remaining - 1)
                        for val_cell in val_row[:MAX_XLSX_COLS_PER_ROW]:
                            if val_cell is not None:
                                total_cells += 1
                                if total_cells > MAX_XLSX_TOTAL_CELLS:
                                    cell_cap_hit = True
                                    notes.append(f"Workbook exceeded {MAX_XLSX_TOTAL_CELLS} cells; remaining cells were not read")
                                    break
                            cell_str = _format_xlsx_cell(val_cell, budget)
                            cells.append(cell_str)
                            if cell_str:
                                row_chars += len(cell_str) + 3
                                if row_chars > row_limit + 3:
                                    break
                        while cells and not cells[-1]:
                            cells.pop()
                        if cells and (taken := budget.take(" | ".join(cells), sep_len=1)):
                            sheet_lines.append(taken)
                            non_empty_rows += 1
                        if cell_cap_hit or budget.exhausted:
                            break

                    f_rows = rows_scanned if (rows_capped or cell_cap_hit or budget.exhausted) else MAX_XLSX_ROWS_PER_SHEET
                    missing_formulas = 0
                    if info is not None and info[0]:
                        missing_formulas, extra_f_cols = _count_uncached_formulas(info[0], max(f_rows, 1) if not budget.exhausted else f_rows)
                        cols_capped = cols_capped or extra_f_cols

                    if cols_capped:
                        notes.append(f"Sheet {safe_sheet} had rows wider than {MAX_XLSX_COLS_PER_ROW} columns; extra cells were not read")
                    if missing_formulas > 0:
                        notes.append(f"Sheet {safe_sheet} has {missing_formulas} formula{'s' if missing_formulas != 1 else ''} with no saved value")
                    if not (non_empty_rows or missing_formulas or cell_cap_hit or rows_capped or budget.exhausted or (info is not None and (info[2] or info[3] > 0 or info[4]))):
                        notes.append(f"Sheet {safe_sheet} is empty")
                    sections.append("\n".join(sheet_lines))
                    if budget.exhausted:
                        break

                budget.add_notes(notes)
                return "\n\n".join(sections), _finalize_notes(notes)
            finally:
                try:
                    wb.close()
                except Exception:
                    pass

        try:
            return _read_with_openpyxl(content, [])
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            if _zip_info(lookup, "xl/styles.xml") is not None:
                out = io.BytesIO()
                with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                    for item in zf.infolist():
                        if normalize_archive_member_name(item.filename).lower() != "xl/styles.xml":
                            zout.writestr(item.filename, zf.read(item))
                try:
                    return _read_with_openpyxl(out.getvalue(), ["Spreadsheet styles could not be read; dates may appear as numbers"])
                except UnsafeArchiveError:
                    raise
                except Exception as retry_exc:
                    raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from retry_exc
            raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from exc


# ---------------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------------


def extract_pptx_text(content: bytes) -> tuple[str, list[str]]:
    """Extract slide titles, text boxes, group shapes, tables, SmartArt, and speaker notes from PPTX."""
    validate_pptx_archive(content)
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    def _frame_lines(tf: Any) -> list[str]:
        return [line for p in tf.paragraphs if (line := _clean_inline(p.text or ""))]

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        lookup = _zip_lookup(zf)
        try:
            prs = Presentation(io.BytesIO(content))
            if len(prs.slides) == 0:
                return "", _finalize_notes(["Presentation has no slides"])

            sections: list[str] = []
            notes: list[str] = []
            budget = TextBudget()

            for slide_idx, slide in enumerate(prs.slides, start=1):
                if budget.exhausted:
                    break
                if slide_idx > MAX_PPTX_SLIDES:
                    notes.append(f"Presentation exceeded {MAX_PPTX_SLIDES} slides; remaining slides were not read")
                    break

                slide_part_path = str(getattr(slide.part, "partname", "") or "").lstrip("/")
                smartart_paths: list[str] = []
                comment_rels = rel_chart_count = 0
                for _, rel_type, target in (_parse_ooxml_rels(zf, lookup, slide_part_path) if slide_part_path else []):
                    rt, tl = rel_type.lower(), target.lower()
                    if (rt.endswith("/diagramdata") or (tl.startswith("ppt/diagrams/data") and tl.endswith(".xml"))) and target not in smartart_paths:
                        smartart_paths.append(target)
                    elif rt.endswith("/comments"):
                        comment_rels += 1
                    elif rt.endswith(("/chart", "/chartex")):
                        rel_chart_count += 1

                title_shape = slide.shapes.title
                title_el = title_shape._element if title_shape is not None else None
                title = " ".join(_frame_lines(title_shape.text_frame)) if (title_shape is not None and title_shape.has_text_frame) else ""

                slide_header = budget.take(f"Slide {slide_idx}: {title}" if title else f"Slide {slide_idx}", sep_len=2 if sections else 0)
                if slide_header is None:
                    break

                slide_lines = [slide_header]
                body_lines: list[str] = []
                has_picture = False
                shape_chart_count = 0

                def _add_body(line: str) -> None:
                    if line and not budget.exhausted and (taken := budget.take(line, sep_len=1)):
                        body_lines.append(taken)

                group_capped = False
                stack: list[tuple[list[Any], int]] = [(list(slide.shapes), 0)]
                while stack and not budget.exhausted:
                    shapes_list, depth = stack.pop()
                    if depth > MAX_PPTX_GROUP_DEPTH:
                        group_capped = True
                        continue
                    for idx_s, shape in enumerate(shapes_list):
                        if budget.exhausted:
                            break
                        if title_el is not None and shape._element is title_el:
                            continue
                        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                            if idx_s + 1 < len(shapes_list):
                                stack.append((shapes_list[idx_s + 1 :], depth))
                            stack.append((list(shape.shapes), depth + 1))
                            break
                        if getattr(shape, "has_chart", False):
                            shape_chart_count += 1
                            continue
                        st = getattr(shape, "shape_type", None)
                        if st == MSO_SHAPE_TYPE.PICTURE:
                            has_picture = True
                        elif st == MSO_SHAPE_TYPE.PLACEHOLDER:
                            try:
                                _ = shape.image
                                has_picture = True
                            except (AttributeError, ValueError):
                                pass
                        if shape.has_table:
                            for row in shape.table.rows:
                                if budget.exhausted:
                                    break
                                cells = [
                                    budget.cap_cell(
                                        " ".join(_frame_lines(cell.text_frame))
                                        if cell.text_frame is not None
                                        else _clean_inline(cell.text or "")
                                    )
                                    for cell in row.cells
                                ]
                                if (row_text := " | ".join(cells)).strip(" |"):
                                    _add_body(row_text)
                        elif shape.has_text_frame:
                            for line in _frame_lines(shape.text_frame):
                                _add_body(line)
                if newer_shapes := _has_text_in_newer_shapes(slide._element):
                    notes.append(f"Slide {slide_idx} has shapes in a newer format that were not read")
                if group_capped:
                    notes.append(f"Slide {slide_idx} has deeply nested groups that were not read")

                for diagram_path in smartart_paths:
                    if budget.exhausted or (d_info := _zip_info(lookup, diagram_path)) is None:
                        continue
                    try:
                        with zf.open(d_info) as stream:
                            para_parts: list[str] | None = None
                            for event, elem in ET.iterparse(stream, events=("start", "end")):
                                if budget.exhausted:
                                    break
                                local = _xml_local_name(elem.tag)
                                if event == "start" and local == "p":
                                    para_parts = []
                                elif event == "end":
                                    if para_parts is not None and local == "t" and elem.text:
                                        para_parts.append(elem.text)
                                    elif local == "p" and para_parts is not None:
                                        if (text := _clean_inline("".join(para_parts))):
                                            _add_body(text)
                                        para_parts = None
                                        elem.clear()
                                    elif local in {"pt", "cxn"}:
                                        elem.clear()
                    except ET.ParseError:
                        pass

                slide_lines.extend(body_lines)
                speaker_notes: list[str] = []
                if (
                    not budget.exhausted
                    and slide.has_notes_slide
                    and slide.notes_slide.notes_text_frame is not None
                    and (raw_notes := _frame_lines(slide.notes_slide.notes_text_frame))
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

                sections.append("\n".join(slide_lines))

            budget.add_notes(notes)
            return "\n\n".join(sections), _finalize_notes(notes)
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            raise UnsafeArchiveError("PPTX archive is malformed or unreadable.") from exc


# ---------------------------------------------------------------------------
# HTML (streaming HTMLParser kept over lxml.html because libxml2 silently drops
# text past nesting depth 256/2048 and builds an unbounded DOM before budget)
# ---------------------------------------------------------------------------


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

    @staticmethod
    def _is_hidden(attrs: list[tuple[str, str | None]]) -> bool:
        for raw_key, raw_val in attrs:
            key = raw_key.lower()
            if key == "hidden":
                return True
            if key == "style" and raw_val:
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
    for offset in range(0, len(html_str), _HTML_FEED_CHUNK_CHARS):
        if budget.exhausted:
            break
        parser.feed(html_str[offset : offset + _HTML_FEED_CHUNK_CHARS])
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


def _decode_raw_header(raw_value: str) -> str:
    return _clean_inline("".join(
        _decode_bytes(chunk, charset)[0] if isinstance(chunk, bytes) else chunk
        for chunk, charset in decode_header(raw_value)
    ))


def _extract_email_headers(
    msg: Message, *, header_order: tuple[str, ...], notes: list[str], budget: TextBudget, sep_before_first: int = 0
) -> list[str]:
    lines: list[str] = []
    for name in header_order:
        if budget.exhausted:
            break
        try:
            values = [c for item in (msg.get_all(name) or []) if (c := _clean_inline(str(item)))]
        except Exception:
            values = []
        if not values:
            try:
                values = [c for k, raw in msg.raw_items() if k.lower() == name.lower() and (c := _decode_raw_header(raw))]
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
    except Exception:
        return b""
    return content if isinstance(content, bytes) else (content.encode("utf-8", errors="replace") if isinstance(content, str) else b"")


def _part_filename(part: Message) -> str | None:
    try:
        if not (fname := part.get_filename()):
            return None
        try:
            return _clean_inline(str(make_header(decode_header(fname))))
        except Exception:
            return _decode_raw_header(fname)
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
    part_count = 0

    def _bounded_factory(*args: Any, **kwargs: Any) -> Message:
        nonlocal part_count
        part_count += 1
        if part_count > MAX_EML_PARTS:
            raise ValueError(f"EML file contains too many parts (>{MAX_EML_PARTS}).")
        return email_policy.default.message_factory(*args, **kwargs)

    try:
        parser = BytesFeedParser(_factory=_bounded_factory, policy=email_policy.default)
        # Split lines only on LF (covering CRLF), so a bare CR never starts a new header
        # in the outer email or in any forwarded message/rfc822 part.
        parser._input._partial = io.StringIO(newline="\n")
        parser.feed(content)
        msg = parser.close()
    except ValueError as exc:
        if "too many parts" in str(exc):
            raise
        raise ValueError("EML file is malformed or unreadable.") from exc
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
    budget.add_notes(notes)
    return "\n\n".join(sections), _finalize_notes(notes)


__all__ = [
    "BUDGET_EXCEEDED_NOTE", "MAX_CELL_CHARS", "MAX_DOCUMENT_CHARS", "MAX_EML_BYTES",
    "MAX_EML_PARTS", "MAX_HTML_BYTES", "MAX_NOTE_CHARS", "MAX_NOTE_NAME_CHARS",
    "MAX_PPTX_SLIDES", "MAX_READ_NOTES", "MAX_XLSX_COLS_PER_ROW", "MAX_XLSX_ROWS_PER_SHEET",
    "MAX_XLSX_TOTAL_CELLS", "TextBudget", "extract_eml_text", "extract_html_text",
    "extract_pptx_text", "extract_xlsx_text",
]
