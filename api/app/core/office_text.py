"""Local-only text extractors for XLSX, PPTX, EML, and HTML files.

Each extractor accepts raw file bytes and returns ``(text, notes)``, where
``notes`` is a bounded list of short plain-language notes describing anything
that was not read (hidden or empty sheets, uncached formulas, unread comments
or charts, picture-only slides, unread email attachments, hidden page parts,
skipped images, or text/row/cell limits).

Hidden-text filtering for HTML pages and HTML emails inspects only the HTML
``hidden`` attribute and inline ``style`` attributes; ``<style>`` blocks and
external style sheets are not evaluated.

No extractor ever performs network access or resolves external XML entities.
"""

from __future__ import annotations

import base64
import codecs
import datetime
import io
import math
import posixpath
import quopri
import re
import xml.etree.ElementTree as ET
import zipfile
from email import errors as email_errors
from email import policy as email_policy
from email.header import decode_header, make_header
from email.message import Message
from email.parser import BytesParser
from email.utils import getaddresses
from html.parser import HTMLParser
from typing import Any

from .archive_safety import (
    UnsafeArchiveError,
    normalize_archive_member_name,
    validate_pptx_archive,
    validate_xlsx_archive,
)

MAX_CELL_CHARS = 32_767
MAX_DOCUMENT_CHARS = 5_000_000
BUDGET_EXCEEDED_NOTE = "The file is longer than the reader's limit; the rest was not read"

MAX_READ_NOTES = 50
MAX_NOTE_CHARS = 200
MAX_NOTE_NAME_CHARS = 80

MAX_XLSX_ROWS_PER_SHEET = 10_000
MAX_XLSX_COLS_PER_ROW = 200
MAX_XLSX_TOTAL_CELLS = 100_000

MAX_PPTX_SLIDES = 500
MAX_PPTX_TABLE_CELLS = 100_000
MAX_PPTX_GROUP_DEPTH = 32

MAX_EML_NESTING_DEPTH = 32
HTML_CHARSET_SNIFF_BYTES = 65_536
_HTML_FEED_CHUNK_CHARS = 65_536
_SAFE_INTEGER_FLOAT_LIMIT = 1 << 53

_CHARSET_ALIASES: dict[str, str] = {
    "x-mac-roman": "mac_roman",
    "macroman": "mac_roman",
    "win-1252": "cp1252",
    "win1252": "cp1252",
    "windows-1252": "cp1252",
    "ks_c_5601-1987": "cp949",
    "unicode-1-1-utf-7": "utf-7",
    "utf8": "utf-8",
    # Browsers treat ISO-8859-1 / Latin-1 labels as Windows-1252 (WHATWG Encoding).
    "latin1": "cp1252",
    "latin-1": "cp1252",
    "iso-8859-1": "cp1252",
    "iso8859-1": "cp1252",
    "iso_8859-1": "cp1252",
    "l1": "cp1252",
    "ansi_x3.4-1968": "ascii",
}

_META_CHARSET_RE = re.compile(
    r"""<meta\b[^>]*\bcharset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
_META_CONTENT_TYPE_RE = re.compile(
    r"""<meta\b[^>]*\bhttp-equiv\s*=\s*["']?content-type["']?[^>]*>""",
    re.IGNORECASE,
)
_CONTENT_CHARSET_RE = re.compile(
    r"""\bcharset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
_XML_ENCODING_RE = re.compile(
    r"""<\?xml\b[^>]*\bencoding\s*=\s*["']([A-Za-z0-9._-]+)["']""",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_LINE_END_CHARS_RE = re.compile(r"[\r\n\t\u2028\u2029]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_IMPORTANT_RE = re.compile(r"\s*!important\s*$", re.IGNORECASE)
_CSS_ZERO_LENGTH_RE = re.compile(r"^[+-]?(?:0+(?:\.0+)?|\.0+)(?:[a-z%]+)?$")
_CELL_REF_COL_RE = re.compile(r"^([A-Za-z]+)")

_RECOGNIZED_EMAIL_HEADERS = frozenset({
    "from",
    "to",
    "cc",
    "bcc",
    "date",
    "subject",
    "message-id",
    "mime-version",
    "content-type",
    "received",
    "return-path",
    "delivered-to",
    "reply-to",
    "sender",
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

    def __init__(
        self,
        max_chars: int | None = None,
        max_cell_chars: int | None = None,
    ) -> None:
        self.max_chars = MAX_DOCUMENT_CHARS if max_chars is None else max_chars
        self.max_cell_chars = MAX_CELL_CHARS if max_cell_chars is None else max_cell_chars
        self.used = 0
        self.exhausted = False
        self.cell_truncated = False

    @property
    def remaining(self) -> int:
        return max(0, self.max_chars - self.used)

    def cap_cell(self, text: str) -> str:
        """Enforce the per-cell character limit before adding a cell."""
        if len(text) > self.max_cell_chars:
            self.cell_truncated = True
            return text[: self.max_cell_chars]
        return text

    def take(self, piece: str, *, sep_len: int = 0) -> str | None:
        """Reserve budget before adding ``piece``; returns the allowed slice or ``None``."""
        if self.exhausted:
            return None
        if not piece:
            return ""
        needed = len(piece) + sep_len
        if self.used + needed <= self.max_chars:
            self.used += needed
            return piece
        avail = self.max_chars - self.used - sep_len
        self.exhausted = True
        if avail > 0:
            self.used = self.max_chars
            return piece[:avail]
        return None

    def mark_exhausted(self) -> None:
        self.exhausted = True

    def add_notes(self, notes: list[str]) -> None:
        if self.cell_truncated:
            cell_note = (
                f"Some cells were longer than {self.max_cell_chars} characters "
                f"and were shortened"
            )
            if cell_note not in notes:
                notes.append(cell_note)
        if self.exhausted and BUDGET_EXCEEDED_NOTE not in notes:
            notes.append(BUDGET_EXCEEDED_NOTE)


def _clean_inline(text: str) -> str:
    """Collapse internal line breaks and repeated spaces into a single-line string."""
    if not text:
        return ""
    cleaned = text.replace("\xa0", " ").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _sanitize_note_text(text: str, max_len: int = MAX_NOTE_CHARS) -> str:
    if not text:
        return ""
    cleaned = _LINE_END_CHARS_RE.sub(" ", text)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _sanitize_note_name(name: str, max_len: int = MAX_NOTE_NAME_CHARS) -> str:
    return _sanitize_note_text(name, max_len=max_len)


def _finalize_notes(notes: list[str]) -> list[str]:
    """Sanitize and cap read_notes to at most 50 notes of 200 characters each."""
    cleaned: list[str] = []
    for raw in notes:
        item = _sanitize_note_text(raw, max_len=MAX_NOTE_CHARS)
        if item:
            cleaned.append(item)
    if len(cleaned) <= MAX_READ_NOTES:
        return cleaned
    keep_count = MAX_READ_NOTES - 1
    kept = cleaned[:keep_count]
    overflow = len(cleaned) - keep_count
    if BUDGET_EXCEEDED_NOTE in cleaned and BUDGET_EXCEEDED_NOTE not in kept and kept:
        kept[-1] = BUDGET_EXCEEDED_NOTE
    kept.append(f"and {overflow} more")
    return kept


def _normalize_charset(name: str | None) -> str | None:
    if not name:
        return None
    cleaned = name.strip().strip("\"'").lower()
    if not cleaned:
        return None
    return _CHARSET_ALIASES.get(cleaned, cleaned)


def _lookup_codec(charset: str | None) -> str | None:
    """Resolve a charset name only when it names a real text encoding."""
    normalized = _normalize_charset(charset)
    if not normalized:
        return None
    try:
        info = codecs.lookup(normalized)
        if not getattr(info, "_is_text_encoding", True):
            return None
        b"".decode(info.name)
        return info.name
    except LookupError:
        return None


def _decode_bytes(
    raw: bytes,
    declared_charset: str | None = None,
) -> tuple[str, str | None]:
    """Decode bytes using BOM or declared charset, with safe fallbacks for odd charsets."""
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig", errors="replace"), None
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return raw.decode("utf-32", errors="replace"), None
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace"), None

    if declared_charset:
        safe_charset = _sanitize_note_name(declared_charset) or "unknown"
        codec = _lookup_codec(declared_charset)
        if codec is not None:
            try:
                return raw.decode(codec), None
            except UnicodeDecodeError:
                if codec in {"ascii", "iso8859-1"}:
                    for fallback in ("utf-8", "cp1252"):
                        try:
                            return raw.decode(fallback), None
                        except UnicodeDecodeError:
                            continue
                elif codec in {"gb2312", "gbk"}:
                    try:
                        return raw.decode("gb18030"), None
                    except UnicodeDecodeError:
                        pass
                return (
                    raw.decode(codec, errors="replace"),
                    f"Some bytes could not be decoded using charset {safe_charset}",
                )
        for fallback in ("utf-8", "cp1252"):
            try:
                return (
                    raw.decode(fallback),
                    f"Unknown charset {safe_charset}; decoded as {fallback}",
                )
            except UnicodeDecodeError:
                continue
        return (
            raw.decode("latin-1", errors="replace"),
            f"Unknown charset {safe_charset}; decoded as latin-1",
        )

    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252"), "The text encoding was guessed"
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace"), "The text encoding was guessed"


# ---------------------------------------------------------------------------
# Normalized OOXML zip helper
# ---------------------------------------------------------------------------


def _xml_local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _resolve_ooxml_target(base_part: str, target: str) -> str:
    cleaned = target.replace("\\", "/")
    if cleaned.startswith("/"):
        return posixpath.normpath(cleaned.lstrip("/"))
    parent = posixpath.dirname(base_part)
    joined = posixpath.join(parent, cleaned) if parent else cleaned
    return posixpath.normpath(joined)


class _NormalizedZip:
    """ZipFile wrapper that resolves member names with backslashes or mixed case."""

    def __init__(self, content: bytes) -> None:
        self._zf = zipfile.ZipFile(io.BytesIO(content))
        self._by_norm: dict[str, zipfile.ZipInfo] = {}
        self._by_lower: dict[str, zipfile.ZipInfo] = {}
        self.has_backslashes = False
        for info in self._zf.infolist():
            if "\\" in info.filename:
                self.has_backslashes = True
            norm = normalize_archive_member_name(info.filename)
            self._by_norm[norm] = info
            self._by_lower[norm.lower()] = info

    def __enter__(self) -> _NormalizedZip:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._zf.close()

    def get_info(self, path: str) -> zipfile.ZipInfo | None:
        norm = normalize_archive_member_name(path)
        info = self._by_norm.get(norm)
        if info is not None:
            return info
        return self._by_lower.get(norm.lower())

    def open(self, path: str):
        info = self.get_info(path)
        if info is None:
            raise KeyError(path)
        return self._zf.open(info)

    def read_bytes(self, path: str) -> bytes | None:
        info = self.get_info(path)
        if info is None:
            return None
        return self._zf.read(info)

    def parse_rels(self, part_path: str) -> list[tuple[str, str, str]]:
        norm_part = normalize_archive_member_name(part_path)
        parent = posixpath.dirname(norm_part)
        basename = posixpath.basename(norm_part)
        rels_path = posixpath.join(parent, "_rels", f"{basename}.rels") if parent else f"_rels/{basename}.rels"
        raw = self.read_bytes(rels_path)
        if not raw:
            return []
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            return []
        rels: list[tuple[str, str, str]] = []
        for elem in root:
            if _xml_local_name(elem.tag) != "Relationship":
                continue
            if (elem.attrib.get("TargetMode") or "").strip().lower() == "external":
                continue
            rel_id = elem.attrib.get("Id") or ""
            rel_type = elem.attrib.get("Type") or ""
            target = elem.attrib.get("Target") or ""
            if not target:
                continue
            resolved = _resolve_ooxml_target(norm_part, target)
            rels.append((rel_id, rel_type, resolved))
        return rels

    def repacked_bytes(self) -> bytes:
        """Rebuild the zip with normalized forward-slash names for libraries that require them."""
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for norm, info in self._by_norm.items():
                if not norm:
                    continue
                zout.writestr(norm, self._zf.read(info))
        return out.getvalue()


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------


def _col_ref_to_index(cell_ref: str) -> int | None:
    match = _CELL_REF_COL_RE.match(cell_ref)
    if not match:
        return None
    col = 0
    for ch in match.group(1).upper():
        col = col * 26 + (ord(ch) - ord("A") + 1)
    return col - 1


def _format_xlsx_cell(value: Any, budget: TextBudget) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, datetime.datetime):
        if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0):
            return value.date().isoformat()
        return value.isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.time):
        return value.isoformat()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if (
            math.isfinite(value)
            and value.is_integer()
            and abs(value) < _SAFE_INTEGER_FLOAT_LIMIT
        ):
            return str(int(value))
        return str(value)
    raw_str = value if isinstance(value, str) else str(value)
    if len(raw_str) > budget.max_cell_chars:
        # Cap before cleaning so a giant shared string never allocates huge copies.
        probe = raw_str[: budget.max_cell_chars + 1024]
        cleaned = _clean_inline(probe)
        if len(cleaned) > budget.max_cell_chars:
            return budget.cap_cell(cleaned)
        if raw_str[budget.max_cell_chars + 1024 :].strip():
            budget.cell_truncated = True
        return cleaned
    return budget.cap_cell(_clean_inline(raw_str))


class _XlsxSheetInfo:
    __slots__ = ("name", "state", "target_path", "is_chartsheet", "has_comments", "chart_count")

    def __init__(
        self,
        *,
        name: str,
        state: str,
        target_path: str,
        is_chartsheet: bool,
        has_comments: bool,
        chart_count: int,
    ) -> None:
        self.name = name
        self.state = state
        self.target_path = target_path
        self.is_chartsheet = is_chartsheet
        self.has_comments = has_comments
        self.chart_count = chart_count


def _inspect_xlsx_sheets(nz: _NormalizedZip) -> list[_XlsxSheetInfo]:
    """Read workbook.xml and sheet rels to locate sheets, chart sheets, comments, and charts."""
    wb_raw = nz.read_bytes("xl/workbook.xml")
    if wb_raw is None:
        raise UnsafeArchiveError("XLSX archive is malformed or unreadable.")
    try:
        wb_root = ET.fromstring(wb_raw)
    except ET.ParseError as exc:
        raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from exc

    rel_map: dict[str, tuple[str, str]] = {}
    for rel_id, rel_type, target in nz.parse_rels("xl/workbook.xml"):
        rel_map[rel_id] = (rel_type, target)

    sheets: list[_XlsxSheetInfo] = []
    for elem in wb_root.iter():
        if _xml_local_name(elem.tag) != "sheet":
            continue
        name = elem.attrib.get("name") or f"Sheet{len(sheets) + 1}"
        state = elem.attrib.get("state") or "visible"
        rel_id = ""
        for attr_key, attr_val in elem.attrib.items():
            if _xml_local_name(attr_key) == "id":
                rel_id = attr_val
                break
        rel_type, target_path = rel_map.get(rel_id, ("", ""))
        rel_type_lower = rel_type.lower()
        target_lower = target_path.lower()
        is_chartsheet = rel_type_lower.endswith("/chartsheet") or "chartsheets/" in target_lower

        has_comments = False
        chart_count = 0
        if target_path and not is_chartsheet:
            for _, s_rel_type, s_target in nz.parse_rels(target_path):
                st_lower = s_rel_type.lower()
                s_target_lower = s_target.lower()
                if st_lower.endswith(("/comments", "/threadedcomment")) or "comments" in posixpath.basename(s_target_lower):
                    has_comments = True
                elif st_lower.endswith("/drawing"):
                    for _, d_rel_type, d_target in nz.parse_rels(s_target):
                        dt_lower = d_rel_type.lower()
                        if dt_lower.endswith(("/chart", "/chartex")) or "/charts/chart" in d_target.lower():
                            chart_count += 1
                elif st_lower.endswith(("/chart", "/chartex")):
                    chart_count += 1

        sheets.append(
            _XlsxSheetInfo(
                name=name,
                state=state,
                target_path=target_path,
                is_chartsheet=is_chartsheet,
                has_comments=has_comments,
                chart_count=chart_count,
            )
        )
    return sheets


def _count_uncached_formulas_stream(
    nz: _NormalizedZip,
    sheet_path: str,
    *,
    max_rows: int,
    max_cols: int,
) -> tuple[int, bool]:
    """Stream sheet XML once to count formulas with no saved value without loading a second workbook."""
    if not sheet_path or nz.get_info(sheet_path) is None:
        return 0, False

    missing_formulas = 0
    extra_cols_had_formula = False
    current_row = 0
    current_col = 0

    try:
        with nz.open(sheet_path) as stream:
            for event, elem in ET.iterparse(stream, events=("start", "end")):
                local = _xml_local_name(elem.tag)
                if event == "start":
                    if local == "row":
                        r_attr = elem.attrib.get("r")
                        if r_attr and r_attr.isdigit():
                            current_row = int(r_attr)
                        else:
                            current_row += 1
                        current_col = 0
                        if current_row > max_rows:
                            break
                    continue

                if local == "c":
                    if current_row <= max_rows:
                        c_ref = elem.attrib.get("r")
                        col_idx = _col_ref_to_index(c_ref) if c_ref else None
                        if col_idx is None:
                            col_idx = current_col
                        current_col = col_idx + 1

                        has_formula = False
                        has_cached = False
                        cell_type = elem.attrib.get("t") or ""
                        for child in elem:
                            child_local = _xml_local_name(child.tag)
                            if child_local == "f":
                                has_formula = True
                            elif child_local == "v":
                                if child.text is not None and (child.text != "" or cell_type == "str"):
                                    has_cached = True
                        if has_formula and not has_cached:
                            if col_idx < max_cols:
                                missing_formulas += 1
                            else:
                                extra_cols_had_formula = True
                    elem.clear()
                elif local == "row":
                    elem.clear()
    except ET.ParseError:
        return missing_formulas, extra_cols_had_formula
    return missing_formulas, extra_cols_had_formula


def _read_shared_strings_stream(nz: _NormalizedZip, budget: TextBudget) -> list[str]:
    """Stream xl/sharedStrings.xml into memory while capping each string to the cell limit."""
    if nz.get_info("xl/sharedStrings.xml") is None:
        return []
    strings: list[str] = []
    in_si = False
    rph_depth = 0
    parts: list[str] = []
    parts_len = 0
    cap_plus_slack = budget.max_cell_chars + 1024

    with nz.open("xl/sharedStrings.xml") as stream:
        for event, elem in ET.iterparse(stream, events=("start", "end")):
            local = _xml_local_name(elem.tag)
            if event == "start":
                if local == "si":
                    in_si = True
                    parts = []
                    parts_len = 0
                elif in_si and local == "rPh":
                    rph_depth += 1
            else:
                if in_si and local == "rPh":
                    rph_depth = max(0, rph_depth - 1)
                elif in_si and rph_depth == 0 and local == "t":
                    if elem.text and parts_len < cap_plus_slack:
                        chunk = elem.text[: cap_plus_slack - parts_len]
                        parts.append(chunk)
                        parts_len += len(chunk)
                elif local == "si":
                    strings.append("".join(parts))
                    in_si = False
                    parts = []
                    parts_len = 0
                    elem.clear()
    return strings


def _extract_xlsx_via_xml_stream(
    nz: _NormalizedZip,
    sheet_infos: list[_XlsxSheetInfo],
    budget: TextBudget,
) -> tuple[str, list[str]]:
    """Fallback streaming XLSX value reader used when styles cannot be parsed by openpyxl."""
    shared_strings = _read_shared_strings_stream(nz, budget)

    sections: list[str] = []
    notes: list[str] = ["Spreadsheet styles could not be read; dates may appear as numbers"]
    total_cells_read = 0
    cell_cap_hit = False

    for info in sheet_infos:
        safe_sheet = _sanitize_note_name(info.name) or "Sheet"
        if info.state != "visible":
            notes.append(f"Sheet {safe_sheet} is hidden")

        if info.is_chartsheet:
            notes.append(f"Sheet {safe_sheet} is a chart sheet and was not read")
            continue

        if info.has_comments:
            notes.append(f"Sheet {safe_sheet} has comments that were not read")
        if info.chart_count == 1:
            notes.append(f"Sheet {safe_sheet} has 1 chart that was not read")
        elif info.chart_count > 1:
            notes.append(f"Sheet {safe_sheet} has {info.chart_count} charts that were not read")

        if budget.exhausted:
            break

        if cell_cap_hit:
            notes.append(
                f"Sheet {safe_sheet} was not read because the workbook exceeded "
                f"{MAX_XLSX_TOTAL_CELLS} cells"
            )
            continue

        if not info.target_path or nz.get_info(info.target_path) is None:
            raise UnsafeArchiveError("XLSX archive is malformed or unreadable.")

        section_sep = 2 if sections else 0
        header_line = budget.take(f"Sheet: {info.name}", sep_len=section_sep)
        if header_line is None:
            break
        sheet_lines: list[str] = [header_line]
        non_empty_rows = 0
        missing_formulas = 0
        cols_capped = False
        rows_capped = False

        current_row_num = 0
        rows_seen = 0
        row_cells: dict[int, str] = {}
        max_col_in_row = -1
        current_col = 0

        with nz.open(info.target_path) as stream:
            for event, elem in ET.iterparse(stream, events=("start", "end")):
                local = _xml_local_name(elem.tag)
                if event == "start":
                    if local == "row":
                        rows_seen += 1
                        r_attr = elem.attrib.get("r")
                        if r_attr and r_attr.isdigit():
                            current_row_num = int(r_attr)
                        else:
                            current_row_num += 1
                        row_cells = {}
                        max_col_in_row = -1
                        current_col = 0
                        if rows_seen > MAX_XLSX_ROWS_PER_SHEET or current_row_num > MAX_XLSX_ROWS_PER_SHEET:
                            rows_capped = True
                            notes.append(
                                f"Sheet {safe_sheet} exceeded {MAX_XLSX_ROWS_PER_SHEET} rows; "
                                f"remaining rows were not read"
                            )
                            break
                    continue

                if local == "c":
                    c_ref = elem.attrib.get("r")
                    col_idx = _col_ref_to_index(c_ref) if c_ref else None
                    if col_idx is None:
                        col_idx = current_col
                    current_col = col_idx + 1

                    cell_type = elem.attrib.get("t") or ""
                    has_formula = False
                    v_text: str | None = None
                    is_parts: list[str] = []
                    for child in elem:
                        child_local = _xml_local_name(child.tag)
                        if child_local == "f":
                            has_formula = True
                        elif child_local == "v":
                            v_text = child.text
                        elif child_local == "is":
                            for sub in child.iter():
                                if _xml_local_name(sub.tag) == "t" and sub.text:
                                    is_parts.append(sub.text)

                    cell_has_content = False
                    formatted = ""
                    if cell_type == "inlineStr":
                        raw_inline = "".join(is_parts)
                        if raw_inline:
                            cell_has_content = True
                            formatted = _format_xlsx_cell(raw_inline, budget)
                    elif cell_type == "s":
                        if v_text is not None and v_text.strip():
                            cell_has_content = True
                            try:
                                idx = int(v_text.strip())
                                raw_s = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
                            except ValueError:
                                raw_s = ""
                            formatted = _format_xlsx_cell(raw_s, budget)
                    elif cell_type == "b":
                        if v_text is not None and v_text.strip():
                            cell_has_content = True
                            formatted = "True" if v_text.strip() == "1" else "False"
                    elif cell_type in {"str", "e"}:
                        if v_text is not None:
                            cell_has_content = True
                            formatted = _format_xlsx_cell(v_text, budget)
                    else:
                        if v_text is not None and v_text.strip():
                            cell_has_content = True
                            raw_num = v_text.strip()
                            try:
                                formatted = _format_xlsx_cell(float(raw_num), budget)
                            except ValueError:
                                formatted = _format_xlsx_cell(raw_num, budget)

                    if col_idx >= MAX_XLSX_COLS_PER_ROW:
                        if cell_has_content or has_formula:
                            cols_capped = True
                    else:
                        if cell_has_content or has_formula:
                            total_cells_read += 1
                            if total_cells_read > MAX_XLSX_TOTAL_CELLS:
                                cell_cap_hit = True
                                notes.append(
                                    f"Workbook exceeded {MAX_XLSX_TOTAL_CELLS} cells; "
                                    f"remaining cells were not read"
                                )
                                elem.clear()
                                break
                        if has_formula and not cell_has_content:
                            missing_formulas += 1
                        elif formatted:
                            row_cells[col_idx] = formatted
                            if col_idx > max_col_in_row:
                                max_col_in_row = col_idx
                    elem.clear()
                elif local == "row":
                    if max_col_in_row >= 0:
                        formatted_cells = [
                            row_cells.get(i, "") for i in range(max_col_in_row + 1)
                        ]
                        while formatted_cells and formatted_cells[-1] == "":
                            formatted_cells.pop()
                        if formatted_cells:
                            row_line = " | ".join(formatted_cells)
                            taken = budget.take(row_line, sep_len=1)
                            if taken:
                                sheet_lines.append(taken)
                                non_empty_rows += 1
                            if budget.exhausted:
                                elem.clear()
                                break
                    elem.clear()
                    if cell_cap_hit or budget.exhausted:
                        break

        if cols_capped:
            notes.append(
                f"Sheet {safe_sheet} had rows wider than {MAX_XLSX_COLS_PER_ROW} columns; "
                f"extra cells were not read"
            )
        if missing_formulas == 1:
            notes.append(f"Sheet {safe_sheet} has 1 formula with no saved value")
        elif missing_formulas > 1:
            notes.append(
                f"Sheet {safe_sheet} has {missing_formulas} formulas with no saved value"
            )
        if (
            non_empty_rows == 0
            and missing_formulas == 0
            and not cell_cap_hit
            and not rows_capped
            and not budget.exhausted
            and not info.has_comments
            and info.chart_count == 0
        ):
            notes.append(f"Sheet {safe_sheet} is empty")

        sections.append("\n".join(sheet_lines))
        if budget.exhausted:
            break

    budget.add_notes(notes)
    return "\n\n".join(sections), _finalize_notes(notes)


def extract_xlsx_text(content: bytes) -> tuple[str, list[str]]:
    """Extract sheet names and cell rows from an XLSX workbook using a single workbook load."""
    validate_xlsx_archive(content)
    import openpyxl

    with _NormalizedZip(content) as nz:
        sheet_infos = _inspect_xlsx_sheets(nz)
        info_by_name = {info.name: info for info in sheet_infos}
        openpyxl_bytes = nz.repacked_bytes() if nz.has_backslashes else content

        wb_values = None
        budget = TextBudget()
        try:
            wb_values = openpyxl.load_workbook(
                io.BytesIO(openpyxl_bytes),
                read_only=True,
                data_only=True,
            )
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            # Openpyxl can fail on unusual LibreOffice colours/fonts in xl/styles.xml.
            # Fall back to reading values directly from workbook/sharedStrings/sheet XML;
            # only raise malformed if the sheets themselves cannot be read.
            try:
                return _extract_xlsx_via_xml_stream(nz, sheet_infos, TextBudget())
            except UnsafeArchiveError:
                raise
            except Exception as fallback_exc:
                raise UnsafeArchiveError(
                    "XLSX archive is malformed or unreadable."
                ) from (fallback_exc or exc)

        try:
            sections: list[str] = []
            notes: list[str] = []
            total_cells_read = 0
            cell_cap_hit = False

            for sheet_name in wb_values.sheetnames:
                ws_val = wb_values[sheet_name]
                info = info_by_name.get(sheet_name)
                safe_sheet = _sanitize_note_name(sheet_name) or "Sheet"

                if getattr(ws_val, "sheet_state", "visible") != "visible":
                    notes.append(f"Sheet {safe_sheet} is hidden")

                if not hasattr(ws_val, "iter_rows") or (info is not None and info.is_chartsheet):
                    notes.append(f"Sheet {safe_sheet} is a chart sheet and was not read")
                    continue

                if info is not None:
                    if info.has_comments:
                        notes.append(f"Sheet {safe_sheet} has comments that were not read")
                    if info.chart_count == 1:
                        notes.append(f"Sheet {safe_sheet} has 1 chart that was not read")
                    elif info.chart_count > 1:
                        notes.append(
                            f"Sheet {safe_sheet} has {info.chart_count} charts that were not read"
                        )

                if budget.exhausted:
                    break

                if cell_cap_hit:
                    notes.append(
                        f"Sheet {safe_sheet} was not read because the workbook exceeded "
                        f"{MAX_XLSX_TOTAL_CELLS} cells"
                    )
                    continue

                section_sep = 2 if sections else 0
                header_line = budget.take(f"Sheet: {sheet_name}", sep_len=section_sep)
                if header_line is None:
                    break

                sheet_lines: list[str] = [header_line]
                non_empty_rows = 0
                cols_capped = False
                rows_capped = False
                rows_scanned = 0

                for row_idx, val_row in enumerate(ws_val.iter_rows(values_only=True), start=1):
                    if row_idx > MAX_XLSX_ROWS_PER_SHEET:
                        rows_capped = True
                        notes.append(
                            f"Sheet {safe_sheet} exceeded {MAX_XLSX_ROWS_PER_SHEET} rows; "
                            f"remaining rows were not read"
                        )
                        break
                    rows_scanned = row_idx

                    if len(val_row) > MAX_XLSX_COLS_PER_ROW:
                        if any(cell is not None for cell in val_row[MAX_XLSX_COLS_PER_ROW:]):
                            cols_capped = True

                    val_slice = val_row[:MAX_XLSX_COLS_PER_ROW]
                    formatted_cells: list[str] = []
                    pending_empty = 0
                    row_char_budget = max(0, budget.remaining - 1)
                    row_chars = 0

                    for val_cell in val_slice:
                        if val_cell is not None:
                            total_cells_read += 1
                            if total_cells_read > MAX_XLSX_TOTAL_CELLS:
                                cell_cap_hit = True
                                notes.append(
                                    f"Workbook exceeded {MAX_XLSX_TOTAL_CELLS} cells; "
                                    f"remaining cells were not read"
                                )
                                break

                        cell_str = _format_xlsx_cell(val_cell, budget)
                        if not cell_str:
                            pending_empty += 1
                            continue
                        added_sep = (3 if formatted_cells else 0) + (3 * pending_empty)
                        if row_chars + added_sep + len(cell_str) > row_char_budget:
                            avail = row_char_budget - row_chars - added_sep
                            if avail > 0:
                                if pending_empty:
                                    formatted_cells.extend([""] * pending_empty)
                                    pending_empty = 0
                                formatted_cells.append(cell_str[:avail])
                            budget.mark_exhausted()
                            break
                        if pending_empty:
                            formatted_cells.extend([""] * pending_empty)
                            pending_empty = 0
                        formatted_cells.append(cell_str)
                        row_chars += added_sep + len(cell_str)

                    if formatted_cells:
                        row_line = " | ".join(formatted_cells)
                        if budget.exhausted:
                            # Already truncated to fit remaining budget.
                            budget.used = min(budget.max_chars, budget.used + 1 + len(row_line))
                            sheet_lines.append(row_line)
                            non_empty_rows += 1
                        else:
                            taken = budget.take(row_line, sep_len=1)
                            if taken:
                                sheet_lines.append(taken)
                                non_empty_rows += 1

                    if cell_cap_hit or budget.exhausted:
                        break

                formula_max_rows = (
                    rows_scanned
                    if (rows_capped or cell_cap_hit or budget.exhausted)
                    else MAX_XLSX_ROWS_PER_SHEET
                )
                missing_formulas = 0
                if info is not None and info.target_path:
                    missing_formulas, extra_formula_cols = _count_uncached_formulas_stream(
                        nz,
                        info.target_path,
                        max_rows=max(formula_max_rows, 1) if not budget.exhausted else formula_max_rows,
                        max_cols=MAX_XLSX_COLS_PER_ROW,
                    )
                    if extra_formula_cols:
                        cols_capped = True

                if cols_capped:
                    notes.append(
                        f"Sheet {safe_sheet} had rows wider than {MAX_XLSX_COLS_PER_ROW} columns; "
                        f"extra cells were not read"
                    )
                if missing_formulas == 1:
                    notes.append(f"Sheet {safe_sheet} has 1 formula with no saved value")
                elif missing_formulas > 1:
                    notes.append(
                        f"Sheet {safe_sheet} has {missing_formulas} formulas with no saved value"
                    )
                has_unreadable_objects = (
                    info is not None and (info.has_comments or info.chart_count > 0)
                )
                if (
                    non_empty_rows == 0
                    and missing_formulas == 0
                    and not cell_cap_hit
                    and not rows_capped
                    and not budget.exhausted
                    and not has_unreadable_objects
                ):
                    notes.append(f"Sheet {safe_sheet} is empty")

                sections.append("\n".join(sheet_lines))
                if budget.exhausted:
                    break

            budget.add_notes(notes)
            return "\n\n".join(sections), _finalize_notes(notes)
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            try:
                return _extract_xlsx_via_xml_stream(nz, sheet_infos, TextBudget())
            except UnsafeArchiveError:
                raise
            except Exception:
                raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from exc
        finally:
            if wb_values is not None:
                try:
                    wb_values.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# PPTX
# ---------------------------------------------------------------------------


def _is_pptx_picture(shape: Any, picture_type: Any, placeholder_type: Any) -> bool:
    shape_type = getattr(shape, "shape_type", None)
    if shape_type == picture_type:
        return True
    if shape_type == placeholder_type:
        try:
            _ = shape.image
            return True
        except (AttributeError, ValueError):
            return False
    return False


def _extract_text_frame_lines(text_frame: Any) -> list[str]:
    lines: list[str] = []
    for paragraph in text_frame.paragraphs:
        text = _clean_inline(paragraph.text or "")
        if text:
            lines.append(text)
    return lines


def _extract_smartart_lines(
    nz: _NormalizedZip,
    diagram_path: str,
    budget: TextBudget,
) -> list[str]:
    """Stream SmartArt XML (ppt/diagrams/data*.xml) to extract paragraph text."""
    if not diagram_path or nz.get_info(diagram_path) is None:
        return []
    lines: list[str] = []
    in_para = False
    para_parts: list[str] = []
    try:
        with nz.open(diagram_path) as stream:
            for event, elem in ET.iterparse(stream, events=("start", "end")):
                if budget.exhausted:
                    break
                local = _xml_local_name(elem.tag)
                if event == "start":
                    if local == "p":
                        in_para = True
                        para_parts = []
                else:
                    if in_para and local == "t" and elem.text:
                        para_parts.append(elem.text)
                    elif local == "p" and in_para:
                        text = _clean_inline("".join(para_parts))
                        in_para = False
                        para_parts = []
                        if text:
                            lines.append(text)
                        elem.clear()
                    elif local in {"pt", "cxn"}:
                        elem.clear()
    except ET.ParseError:
        return lines
    return lines


def extract_pptx_text(content: bytes) -> tuple[str, list[str]]:
    """Extract slide titles, text boxes, group shapes, tables, SmartArt, and speaker notes from PPTX."""
    validate_pptx_archive(content)
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    with _NormalizedZip(content) as nz:
        pptx_bytes = nz.repacked_bytes() if nz.has_backslashes else content
        try:
            prs = Presentation(io.BytesIO(pptx_bytes))
            sections: list[str] = []
            notes: list[str] = []
            budget = TextBudget()
            total_table_cells = 0
            table_cap_hit = False

            if len(prs.slides) == 0:
                notes.append("Presentation has no slides")
                return "", _finalize_notes(notes)

            for slide_idx, slide in enumerate(prs.slides, start=1):
                if budget.exhausted:
                    break
                if slide_idx > MAX_PPTX_SLIDES:
                    notes.append(
                        f"Presentation exceeded {MAX_PPTX_SLIDES} slides; "
                        f"remaining slides were not read"
                    )
                    break

                slide_part_path = str(getattr(slide.part, "partname", "") or "").lstrip("/")
                slide_rels = nz.parse_rels(slide_part_path) if slide_part_path else []
                smartart_paths: list[str] = []
                comment_rels = 0
                rel_chart_count = 0
                for _, rel_type, target in slide_rels:
                    rt_lower = rel_type.lower()
                    t_lower = target.lower()
                    if rt_lower.endswith("/diagramdata") or (
                        t_lower.startswith("ppt/diagrams/data") and t_lower.endswith(".xml")
                    ):
                        if target not in smartart_paths:
                            smartart_paths.append(target)
                    elif rt_lower.endswith("/comments"):
                        comment_rels += 1
                    elif rt_lower.endswith(("/chart", "/chartex")):
                        rel_chart_count += 1

                title_shape = slide.shapes.title
                title_element = title_shape._element if title_shape is not None else None
                title = ""
                if title_shape is not None and title_shape.has_text_frame:
                    title = " ".join(_extract_text_frame_lines(title_shape.text_frame))

                section_sep = 2 if sections else 0
                slide_header_raw = f"Slide {slide_idx}: {title}" if title else f"Slide {slide_idx}"
                slide_header = budget.take(slide_header_raw, sep_len=section_sep)
                if slide_header is None:
                    break

                slide_lines: list[str] = [slide_header]
                body_lines: list[str] = []
                has_picture = False
                shape_chart_count = 0

                def _add_body_line(line: str) -> None:
                    if not line or budget.exhausted:
                        return
                    taken = budget.take(line, sep_len=1)
                    if taken:
                        body_lines.append(taken)

                def _walk_shapes(shapes: Any, depth: int = 0) -> None:
                    nonlocal has_picture, shape_chart_count, total_table_cells, table_cap_hit
                    if depth > MAX_PPTX_GROUP_DEPTH or budget.exhausted:
                        return
                    for shape in shapes:
                        if budget.exhausted:
                            return
                        if title_element is not None and shape._element is title_element:
                            continue
                        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                            _walk_shapes(shape.shapes, depth + 1)
                            continue
                        if getattr(shape, "has_chart", False):
                            shape_chart_count += 1
                            continue
                        if _is_pptx_picture(shape, MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.PLACEHOLDER):
                            has_picture = True
                        if shape.has_table:
                            for row in shape.table.rows:
                                if table_cap_hit or budget.exhausted:
                                    break
                                cells: list[str] = []
                                for cell in row.cells:
                                    total_table_cells += 1
                                    if total_table_cells > MAX_PPTX_TABLE_CELLS:
                                        table_cap_hit = True
                                        notes.append(
                                            f"Presentation exceeded {MAX_PPTX_TABLE_CELLS} table cells; "
                                            f"remaining table cells were not read"
                                        )
                                        break
                                    raw_cell_text = (
                                        " ".join(_extract_text_frame_lines(cell.text_frame))
                                        if cell.text_frame is not None
                                        else _clean_inline(cell.text or "")
                                    )
                                    cells.append(budget.cap_cell(raw_cell_text))
                                row_text = " | ".join(cells)
                                if row_text.strip(" |"):
                                    _add_body_line(row_text)
                            continue
                        if shape.has_text_frame:
                            for line in _extract_text_frame_lines(shape.text_frame):
                                _add_body_line(line)

                _walk_shapes(slide.shapes)

                for diagram_path in smartart_paths:
                    if budget.exhausted:
                        break
                    for line in _extract_smartart_lines(nz, diagram_path, budget):
                        _add_body_line(line)

                slide_lines.extend(body_lines)

                speaker_notes: list[str] = []
                if (
                    not budget.exhausted
                    and slide.has_notes_slide
                    and slide.notes_slide.notes_text_frame is not None
                ):
                    raw_notes = _extract_text_frame_lines(slide.notes_slide.notes_text_frame)
                    if raw_notes:
                        notes_hdr = budget.take("Notes:", sep_len=1)
                        if notes_hdr is not None:
                            slide_lines.append(notes_hdr)
                            for line in raw_notes:
                                taken = budget.take(line, sep_len=1)
                                if taken:
                                    speaker_notes.append(taken)
                                    slide_lines.append(taken)
                                if budget.exhausted:
                                    break

                chart_count = max(rel_chart_count, shape_chart_count)
                if chart_count == 1:
                    notes.append(f"Slide {slide_idx} has 1 chart that was not read")
                elif chart_count > 1:
                    notes.append(f"Slide {slide_idx} has {chart_count} charts that were not read")
                if comment_rels > 0:
                    notes.append(f"Slide {slide_idx} has comments that were not read")

                has_any_text = bool(title or body_lines or speaker_notes)
                if not has_any_text and not budget.exhausted:
                    if has_picture and chart_count == 0 and comment_rels == 0:
                        notes.append(f"Slide {slide_idx} has only pictures")
                    elif has_picture:
                        notes.append(f"Slide {slide_idx} has pictures that were not read")
                    elif chart_count == 0 and comment_rels == 0:
                        notes.append(f"Slide {slide_idx} is empty")

                sections.append("\n".join(slide_lines))

            budget.add_notes(notes)
            return "\n\n".join(sections), _finalize_notes(notes)
        except UnsafeArchiveError:
            raise
        except Exception as exc:
            raise UnsafeArchiveError("PPTX archive is malformed or unreadable.") from exc


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def _sniff_html_charset(content: bytes) -> str | None:
    head = content[:HTML_CHARSET_SNIFF_BYTES].decode("latin-1", errors="ignore")
    xml_match = _XML_ENCODING_RE.search(head)
    if xml_match:
        return xml_match.group(1)
    meta_match = _META_CHARSET_RE.search(head)
    if meta_match:
        return meta_match.group(1)
    for tag_match in _META_CONTENT_TYPE_RE.finditer(head):
        charset_match = _CONTENT_CHARSET_RE.search(tag_match.group(0))
        if charset_match:
            return charset_match.group(1)
    return None


def _is_hidden_html_attrs(attrs: list[tuple[str, str | None]]) -> bool:
    """Return True when an HTML element is hidden via ``hidden`` or inline ``style``.

    Only inline styles are inspected; ``<style>`` blocks and external style sheets
    are not evaluated. ``aria-hidden`` alone is not treated as hidden because
    sighted users still see it.
    """
    for raw_key, raw_val in attrs:
        key = raw_key.lower()
        if key == "hidden":
            return True
        if key == "style" and raw_val:
            cleaned = _CSS_COMMENT_RE.sub("", raw_val)
            for decl in cleaned.split(";"):
                if ":" not in decl:
                    continue
                prop, val = decl.split(":", 1)
                prop = prop.strip().lower()
                val = _CSS_IMPORTANT_RE.sub("", val.strip()).strip().lower()
                if prop == "display" and val == "none":
                    return True
                if prop == "visibility" and val in {"hidden", "collapse"}:
                    return True
                if prop == "opacity":
                    num_str = val[:-1].strip() if val.endswith("%") else val
                    try:
                        num = float(num_str)
                        if math.isfinite(num) and num == 0.0:
                            return True
                    except ValueError:
                        pass
                if prop == "font-size" and _CSS_ZERO_LENGTH_RE.match(val):
                    return True
    return False


class _PlainHTMLParser(HTMLParser):
    """Extract plain structured text from HTML without executing or fetching anything.

    Hidden elements (``hidden`` attribute or inline ``display:none``,
    ``visibility:hidden``, ``opacity:0``, ``font-size:0``) are excluded and
    counted. Only inline styles are inspected, not ``<style>`` sheets.
    """

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})
    _VOID_TAGS = frozenset({
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    })
    _BLOCK_TAGS = frozenset({
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "div", "section", "article", "header", "footer", "main", "aside",
        "nav", "blockquote", "address", "dt", "dd", "figcaption",
        "ul", "ol", "dl", "hr",
    })
    _P_CLOSERS = frozenset({
        "address", "article", "aside", "blockquote", "details", "div", "dl",
        "fieldset", "figcaption", "figure", "footer", "form",
        "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr",
        "main", "menu", "nav", "ol", "p", "pre", "search", "section",
        "table", "ul",
    })
    _P_SCOPE_BOUNDARIES = frozenset({
        "table", "td", "th", "caption", "svg", "template", "object",
    })

    def __init__(self, budget: TextBudget) -> None:
        super().__init__(convert_charrefs=True)
        self._budget = budget
        self._skip_stack: list[str] = []
        self._open_stack: list[tuple[str, bool]] = []
        self._hidden_depth = 0
        self._hidden_subtree_has_text = False
        self.hidden_count = 0
        self._svg_depth = 0
        self._pre_depth = 0
        self._pre_parts: list[str] = []
        self._in_title = False
        self._title_done = False
        self._title_parts: list[str] = []
        self._current_block: list[str] = []
        self._in_list_item = False
        self._list_item_parts: list[str] = []
        self._table_rows: list[list[list[str]]] = []
        self._table_cell_active: list[bool] = []
        self._blocks: list[str] = []
        self._pending_chars = 0
        self.image_count = 0

    @property
    def _in_cell(self) -> bool:
        return bool(self._table_cell_active and self._table_cell_active[-1])

    def _emit_block(self, text: str) -> None:
        if not text or self._budget.exhausted:
            return
        sep_len = 1 if self._blocks else 0
        taken = self._budget.take(text, sep_len=sep_len)
        if taken:
            self._blocks.append(taken)

    def _flush_block(self) -> None:
        if not self._current_block:
            return
        text = _clean_inline("".join(self._current_block))
        self._current_block.clear()
        self._pending_chars = 0
        if text:
            self._emit_block(text)

    def _flush_pre(self) -> None:
        if not self._pre_parts:
            return
        raw = "".join(self._pre_parts)
        self._pre_parts.clear()
        self._pending_chars = 0
        # Preserve internal newlines and leading/internal spaces; trim only empty outer newlines.
        cleaned = raw.strip("\n")
        if cleaned.strip():
            self._emit_block(cleaned)

    def _flush_list_item(self) -> None:
        if not self._list_item_parts:
            return
        text = _clean_inline("".join(self._list_item_parts))
        self._list_item_parts.clear()
        self._pending_chars = 0
        if text:
            self._emit_block(f"- {text}")

    def _pop_open_entry(self) -> None:
        tag, was_hidden = self._open_stack.pop()
        if was_hidden:
            if tag == "svg":
                self._svg_depth = max(0, self._svg_depth - 1)
            self._hidden_depth = max(0, self._hidden_depth - 1)
            if self._hidden_depth == 0:
                if self._hidden_subtree_has_text:
                    self.hidden_count += 1
                self._hidden_subtree_has_text = False
            return
        if self._hidden_depth > 0:
            if tag == "svg":
                self._svg_depth = max(0, self._svg_depth - 1)
            return

        if tag == "svg":
            self._svg_depth = max(0, self._svg_depth - 1)
            return
        if tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
            if self._pre_depth == 0:
                self._flush_pre()
            return
        if tag == "title":
            if self._in_title:
                self._in_title = False
                if _clean_inline("".join(self._title_parts)):
                    self._title_done = True
            return
        if tag in {"td", "th"}:
            if self._table_cell_active:
                self._table_cell_active[-1] = False
            return
        if tag == "tr":
            if self._table_rows:
                row = self._table_rows.pop()
                self._table_cell_active.pop()
                cells = [_clean_inline("".join(cell)) for cell in row]
                row_text = " | ".join(cells)
                if row_text.strip(" |"):
                    if self._in_cell and self._table_rows and self._table_rows[-1]:
                        parent_cell = self._table_rows[-1][-1]
                        parent_cell.append(" ")
                        parent_cell.append(row_text)
                        parent_cell.append(" ")
                    else:
                        self._emit_block(row_text)
            return
        if tag == "li":
            if not self._in_cell:
                self._flush_list_item()
                self._in_list_item = False
            return
        if tag in self._BLOCK_TAGS:
            if self._pre_depth > 0:
                self._pre_parts.append("\n")
            elif self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            elif self._in_list_item:
                self._list_item_parts.append(" ")
            else:
                self._flush_block()

    def _close_topmost(self, targets: frozenset[str], stop_at: frozenset[str]) -> None:
        for idx in range(len(self._open_stack) - 1, -1, -1):
            open_tag = self._open_stack[idx][0]
            if open_tag in targets:
                while len(self._open_stack) > idx:
                    self._pop_open_entry()
                return
            if open_tag in stop_at:
                return

    def _auto_close_for(self, tag: str) -> None:
        if tag in self._P_CLOSERS:
            self._close_topmost(frozenset({"p"}), self._P_SCOPE_BOUNDARIES)
        if tag == "li":
            self._close_topmost(frozenset({"li"}), frozenset({"ul", "ol", "menu", "table"}))
        elif tag in {"dt", "dd"}:
            self._close_topmost(frozenset({"dt", "dd"}), frozenset({"dl", "table"}))
        elif tag in {"td", "th"}:
            self._close_topmost(frozenset({"td", "th"}), frozenset({"tr", "table", "thead", "tbody", "tfoot"}))
        elif tag == "tr":
            self._close_topmost(frozenset({"tr"}), frozenset({"table", "thead", "tbody", "tfoot"}))
        elif tag == "option":
            self._close_topmost(frozenset({"option"}), frozenset({"select"}))
        elif tag == "body":
            self._close_topmost(frozenset({"head"}), frozenset({"html"}))

    def _handle_br(self) -> None:
        if self._pre_depth > 0:
            self._pre_parts.append("\n")
        elif self._in_cell and self._table_rows and self._table_rows[-1]:
            self._table_rows[-1][-1].append(" ")
        elif self._in_list_item:
            self._list_item_parts.append(" ")
        else:
            self._flush_block()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._budget.exhausted:
            return
        tag = tag.lower()
        if self._skip_stack or self._hidden_depth > 0:
            return
        if _is_hidden_html_attrs(attrs):
            return
        if tag == "img":
            self.image_count += 1
        elif tag == "br":
            self._handle_br()
        elif tag == "hr":
            if not self._in_cell and not self._in_list_item and self._pre_depth == 0:
                self._flush_block()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._budget.exhausted:
            return
        tag = tag.lower()
        if self._skip_stack:
            if tag in self._SKIP_TAGS:
                self._skip_stack.append(tag)
            return

        self._auto_close_for(tag)

        if tag in self._SKIP_TAGS:
            self._skip_stack.append(tag)
            return

        if tag == "title" and self._svg_depth > 0:
            self._skip_stack.append("title")
            return

        if tag in self._VOID_TAGS:
            if self._hidden_depth == 0 and not _is_hidden_html_attrs(attrs):
                if tag == "img":
                    self.image_count += 1
                elif tag == "br":
                    self._handle_br()
                elif tag == "hr":
                    if not self._in_cell and not self._in_list_item and self._pre_depth == 0:
                        self._flush_block()
            return

        is_hidden = _is_hidden_html_attrs(attrs)
        self._open_stack.append((tag, is_hidden))
        if tag == "svg":
            self._svg_depth += 1
        if is_hidden:
            if self._hidden_depth == 0:
                self._hidden_subtree_has_text = False
            self._hidden_depth += 1
            return
        if self._hidden_depth > 0:
            return

        if tag == "pre":
            if self._pre_depth == 0:
                if self._in_list_item:
                    self._flush_list_item()
                elif not self._in_cell:
                    self._flush_block()
            self._pre_depth += 1
            return
        if tag == "title":
            if not self._title_done:
                self._in_title = True
            else:
                self._skip_stack.append("title")
            return
        if tag == "table":
            if self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            else:
                self._flush_block()
                self._flush_list_item()
            return
        if tag == "tr":
            if self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            else:
                self._flush_block()
                self._flush_list_item()
            self._table_rows.append([])
            self._table_cell_active.append(False)
            return
        if tag in {"td", "th"}:
            if not self._table_rows:
                self._table_rows.append([])
                self._table_cell_active.append(False)
            self._table_rows[-1].append([])
            self._table_cell_active[-1] = True
            return
        if tag == "li":
            if self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            else:
                self._flush_block()
                self._flush_list_item()
                self._in_list_item = True
            return
        if tag in self._BLOCK_TAGS:
            if self._pre_depth > 0:
                self._pre_parts.append("\n")
            elif self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            elif self._in_list_item:
                self._list_item_parts.append(" ")
            else:
                self._flush_block()

    def handle_endtag(self, tag: str) -> None:
        if self._budget.exhausted:
            return
        tag = tag.lower()
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack:
                    if self._skip_stack.pop() == tag:
                        break
            return
        if tag in self._VOID_TAGS:
            return
        for idx in range(len(self._open_stack) - 1, -1, -1):
            if self._open_stack[idx][0] == tag:
                while len(self._open_stack) > idx:
                    self._pop_open_entry()
                return

    def handle_data(self, data: str) -> None:
        if self._budget.exhausted or self._skip_stack or not data:
            return
        if self._hidden_depth > 0:
            if data.strip():
                self._hidden_subtree_has_text = True
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._pre_depth > 0:
            normalized = data.replace("\r\n", "\n").replace("\r", "\n")
            limit = self._budget.remaining + 4096
            if self._pending_chars + len(normalized) > limit:
                take_len = max(0, limit - self._pending_chars)
                if take_len > 0:
                    self._pre_parts.append(normalized[:take_len])
                self._flush_pre()
                return
            self._pre_parts.append(normalized)
            self._pending_chars += len(normalized)
            return
        if self._in_cell and self._table_rows and self._table_rows[-1]:
            self._table_rows[-1][-1].append(data)
            self._pending_chars += len(data)
            if self._pending_chars > self._budget.max_chars + 4096:
                self._drain_open_tags()
            return
        if self._in_list_item:
            self._list_item_parts.append(data)
            self._pending_chars += len(data)
            if self._pending_chars > self._budget.max_chars + 4096:
                self._flush_list_item()
            return
        self._current_block.append(data)
        self._pending_chars += len(data)
        if self._pending_chars > self._budget.max_chars + 4096:
            self._flush_block()

    def handle_comment(self, data: str) -> None:
        return

    def _drain_open_tags(self) -> None:
        while self._open_stack:
            self._pop_open_entry()

    def get_text(self) -> str:
        self._drain_open_tags()
        self._flush_pre()
        self._flush_block()
        self._flush_list_item()
        while self._table_rows and not self._budget.exhausted:
            row = self._table_rows.pop(0)
            if self._table_cell_active:
                self._table_cell_active.pop(0)
            cells = [_clean_inline("".join(cell)) for cell in row]
            row_text = " | ".join(cells)
            if row_text.strip(" |"):
                self._emit_block(row_text)

        title = _clean_inline("".join(self._title_parts))
        blocks = list(self._blocks)
        if title and (not blocks or blocks[0] != title):
            sep_len = 1 if blocks else 0
            taken_title = self._budget.take(title, sep_len=sep_len)
            if taken_title:
                blocks.insert(0, taken_title)
        return "\n".join(blocks).strip()


def _extract_html_text_with_budget(
    content: bytes,
    *,
    budget: TextBudget,
    charset_hint: str | None = None,
    note_if_empty: bool = True,
) -> tuple[str, list[str]]:
    if not content or not content.strip():
        raise ValueError("HTML file is empty.")

    has_wide_bom = content.startswith(
        (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)
    )
    if not has_wide_bom and b"\x00" in content[:4096]:
        raise ValueError("HTML file appears to be binary or unreadable.")

    declared = _sniff_html_charset(content) or charset_hint
    html_str, decode_note = _decode_bytes(content, declared)

    parser = _PlainHTMLParser(budget=budget)
    for offset in range(0, len(html_str), _HTML_FEED_CHUNK_CHARS):
        if budget.exhausted:
            break
        parser.feed(html_str[offset : offset + _HTML_FEED_CHUNK_CHARS])
    parser.close()

    text = parser.get_text()
    notes: list[str] = []
    if decode_note:
        notes.append(decode_note)
    if parser.hidden_count == 1:
        notes.append("1 hidden part of this page was left out")
    elif parser.hidden_count > 1:
        notes.append(f"{parser.hidden_count} hidden parts of this page were left out")
    if parser.image_count == 1:
        notes.append("1 image was not read")
    elif parser.image_count > 1:
        notes.append(f"{parser.image_count} images were not read")
    if note_if_empty and not text:
        notes.append("HTML document contained no readable text")
    return text, notes


def extract_html_text(
    content: bytes,
    *,
    charset_hint: str | None = None,
) -> tuple[str, list[str]]:
    """Extract readable plain text from HTML bytes while honouring declared charsets.

    Hidden elements marked with the ``hidden`` attribute or inline styles
    (``display:none``, ``visibility:hidden``, ``opacity:0``, ``font-size:0``)
    are omitted and noted. Only inline styles are inspected, not ``<style>``
    sheets or external CSS.
    """
    budget = TextBudget()
    text, notes = _extract_html_text_with_budget(
        content,
        budget=budget,
        charset_hint=charset_hint,
        note_if_empty=True,
    )
    budget.add_notes(notes)
    return text, _finalize_notes(notes)


# ---------------------------------------------------------------------------
# EML
# ---------------------------------------------------------------------------


def _sanitize_eml_header_cr(content: bytes) -> bytes:
    """Replace bare CR inside the header block so a lone ``\\r`` never starts a new header."""
    sep_match = re.search(rb"\r?\n\r?\n", content)
    if sep_match is None:
        header_part = content
        rest = b""
    else:
        header_part = content[: sep_match.start()]
        rest = content[sep_match.start() :]
    if b"\r" not in header_part:
        return content
    fixed_header = re.sub(rb"\r(?!\n)", b" ", header_part)
    return fixed_header + rest


def _decode_raw_header(raw_value: str) -> str:
    parts: list[str] = []
    for chunk, charset in decode_header(raw_value):
        if isinstance(chunk, bytes):
            decoded, _ = _decode_bytes(chunk, charset)
            parts.append(decoded)
        else:
            parts.append(chunk)
    return _clean_inline("".join(parts))


def _safe_header_all(msg: Message, name: str) -> list[str]:
    values: list[str] = []
    try:
        all_vals = msg.get_all(name) or []
        for item in all_vals:
            cleaned = _clean_inline(str(item))
            if cleaned:
                values.append(cleaned)
        if values:
            return values
    except Exception:
        pass
    try:
        raw_values = [val for key, val in msg.raw_items() if key.lower() == name.lower()]
        for raw in raw_values:
            cleaned = _decode_raw_header(raw)
            if cleaned:
                values.append(cleaned)
    except Exception:
        return []
    return values


def _extract_email_headers(
    msg: Message,
    *,
    header_order: tuple[str, ...],
    notes: list[str],
    budget: TextBudget,
    sep_before_first: int = 0,
) -> list[str]:
    lines: list[str] = []
    for header_name in header_order:
        if budget.exhausted:
            break
        values = _safe_header_all(msg, header_name)
        if not values:
            continue
        if header_name == "From":
            addr_count = sum(1 for _, addr in getaddresses(values) if "@" in addr)
            if len(values) > 1 or addr_count > 1:
                note = "This email names more than one sender"
                if note not in notes:
                    notes.append(note)
            for value in values:
                sep = 1 if lines else sep_before_first
                taken = budget.take(f"From: {value}", sep_len=sep)
                if taken:
                    lines.append(taken)
                if budget.exhausted:
                    break
        elif header_name in {"To", "Cc"}:
            sep = 1 if lines else sep_before_first
            taken = budget.take(f"{header_name}: {', '.join(values)}", sep_len=sep)
            if taken:
                lines.append(taken)
        else:
            sep = 1 if lines else sep_before_first
            taken = budget.take(f"{header_name}: {values[0]}", sep_len=sep)
            if taken:
                lines.append(taken)
    return lines


def _safe_filename(part: Message) -> str | None:
    try:
        filename = part.get_filename()
        if filename:
            try:
                return _clean_inline(str(make_header(decode_header(filename))))
            except Exception:
                return _decode_raw_header(filename)
    except Exception:
        return None
    return None


def _decode_part_payload(part: Message) -> bytes:
    payload = part.get_payload(decode=True)
    if isinstance(payload, bytes):
        return payload
    raw = part.get_payload(decode=False)
    if not isinstance(raw, str):
        return b""
    cte = (part.get("Content-Transfer-Encoding") or "").strip().lower()
    raw_bytes = raw.encode("latin-1", errors="replace")
    if cte == "base64":
        try:
            return base64.b64decode(raw_bytes, validate=False)
        except Exception:
            return raw_bytes
    if cte == "quoted-printable":
        try:
            return quopri.decodestring(raw_bytes)
        except Exception:
            return raw_bytes
    return raw_bytes


def _is_encrypted_smime(part: Message) -> bool:
    ctype = (part.get_content_type() or "").lower()
    if ctype == "multipart/encrypted":
        return True
    if ctype in {"application/pkcs7-mime", "application/x-pkcs7-mime"}:
        smime_type = (part.get_param("smime-type") or "").strip().lower()
        return smime_type != "signed-data"
    return False


def _format_attachment_note(filename: str | None, ctype: str) -> str:
    if filename:
        safe = _sanitize_note_name(filename)
        return f"Attachment not read: {safe or f'unnamed ({ctype})'}"
    return f"Attachment not read: unnamed ({_sanitize_note_name(ctype) or 'unknown'})"


def _is_leaf_attachment(part: Message, disposition: str, filename: str | None) -> bool:
    if disposition == "attachment":
        return True
    # Any part (including text/plain and text/html) with a filename and not marked inline is an attachment.
    if filename and disposition != "inline":
        return True
    return False


def _extract_delivery_status(part: Message, budget: TextBudget) -> list[str]:
    """Extract lines from a message/delivery-status part."""
    blocks: list[str] = []
    payload = part.get_payload()
    if isinstance(payload, list):
        for sub in payload:
            if budget.exhausted:
                break
            if not isinstance(sub, Message):
                continue
            sub_lines: list[str] = []
            for key, val in sub.items():
                cleaned_val = _clean_inline(str(val))
                if cleaned_val:
                    sub_lines.append(f"{key}: {cleaned_val}")
            if not sub_lines:
                raw_sub = _decode_part_payload(sub)
                if raw_sub.strip():
                    decoded, _ = _decode_bytes(raw_sub, sub.get_content_charset())
                    cleaned = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
                    if cleaned:
                        sub_lines.append(cleaned)
            if sub_lines:
                block_text = "\n".join(sub_lines)
                taken = budget.take(block_text, sep_len=2)
                if taken:
                    blocks.append(taken)
    else:
        raw = _decode_part_payload(part)
        if raw.strip():
            decoded, _ = _decode_bytes(raw, part.get_content_charset())
            cleaned = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
            if cleaned:
                taken = budget.take(cleaned, sep_len=2)
                if taken:
                    blocks.append(taken)
    return blocks


def _extract_eml_part_blocks(
    part: Message,
    *,
    notes: list[str],
    budget: TextBudget,
    depth: int = 0,
) -> list[str]:
    """Extract ordered text blocks from a MIME tree, choosing alternatives only within each multipart/alternative."""
    if budget.exhausted:
        return []
    if depth > MAX_EML_NESTING_DEPTH:
        limit_note = "Email nesting exceeded the reader's limit; deeper parts were not read"
        if limit_note not in notes:
            notes.append(limit_note)
        return []
    if _is_encrypted_smime(part):
        raise ValueError("Encrypted EML messages are not supported.")

    disposition = (part.get_content_disposition() or "").lower()
    filename = _safe_filename(part)
    ctype = (part.get_content_type() or "text/plain").lower()

    if ctype in {"message/delivery-status", "message/global-delivery-status"}:
        return _extract_delivery_status(part, budget)

    if ctype in {"message/rfc822", "message/global"}:
        payload = part.get_payload()
        inner_msgs: list[Message] = []
        if isinstance(payload, list):
            inner_msgs = [sub for sub in payload if isinstance(sub, Message)]
        elif isinstance(payload, Message):
            inner_msgs = [payload]
        blocks: list[str] = []
        for inner_msg in inner_msgs:
            if budget.exhausted:
                break
            if _is_encrypted_smime(inner_msg):
                raise ValueError("Encrypted EML messages are not supported.")
            fwd_header = budget.take("Forwarded message", sep_len=2)
            if fwd_header is None:
                break
            fwd_lines: list[str] = [fwd_header]
            inner_headers = _extract_email_headers(
                inner_msg,
                header_order=_FORWARDED_HEADER_ORDER,
                notes=notes,
                budget=budget,
                sep_before_first=1,
            )
            fwd_lines.extend(inner_headers)
            inner_blocks = _extract_eml_part_blocks(
                inner_msg,
                notes=notes,
                budget=budget,
                depth=depth + 1,
            )
            if inner_blocks:
                fwd_lines.extend(inner_blocks)
            blocks.append("\n".join(fwd_lines))
        return blocks

    if part.is_multipart():
        if disposition == "attachment":
            notes.append(_format_attachment_note(filename, ctype))
            return []
        subparts = part.get_payload()
        if not isinstance(subparts, list):
            return []
        msg_subparts = [sub for sub in subparts if isinstance(sub, Message)]

        if ctype == "multipart/alternative":
            return _extract_multipart_alternative(
                msg_subparts,
                notes=notes,
                budget=budget,
                depth=depth + 1,
            )

        blocks = []
        for sub in msg_subparts:
            if budget.exhausted:
                break
            blocks.extend(
                _extract_eml_part_blocks(sub, notes=notes, budget=budget, depth=depth + 1)
            )
        return blocks

    if _is_leaf_attachment(part, disposition, filename):
        notes.append(_format_attachment_note(filename, ctype))
        return []

    if ctype in {"text/plain", "text/rfc822-headers"}:
        raw = _decode_part_payload(part)
        decoded, decode_note = _decode_bytes(raw, part.get_content_charset())
        if decode_note:
            notes.append(decode_note)
        cleaned = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
        if cleaned:
            taken = budget.take(cleaned, sep_len=2)
            if taken:
                return [taken]
        return []

    if ctype == "text/html":
        raw = _decode_part_payload(part)
        if not raw.strip():
            return []
        try:
            html_text, html_notes = _extract_html_text_with_budget(
                raw,
                budget=budget,
                charset_hint=part.get_content_charset(),
                note_if_empty=False,
            )
        except ValueError:
            return []
        notes.extend(html_notes)
        return [html_text] if html_text else []

    if ctype not in {"application/pgp-signature", "application/pkcs7-signature"}:
        notes.append(_format_attachment_note(filename, ctype))
    return []


def _extract_multipart_alternative(
    subparts: list[Message],
    *,
    notes: list[str],
    budget: TextBudget,
    depth: int,
) -> list[str]:
    """Choose between text/plain and text/html among direct children of one multipart/alternative."""
    plain_candidates: list[Message] = []
    html_candidates: list[Message] = []
    other_candidates: list[Message] = []

    for sub in subparts:
        if _is_encrypted_smime(sub):
            raise ValueError("Encrypted EML messages are not supported.")
        sub_disp = (sub.get_content_disposition() or "").lower()
        sub_name = _safe_filename(sub)
        sub_ctype = (sub.get_content_type() or "text/plain").lower()
        if not sub.is_multipart() and _is_leaf_attachment(sub, sub_disp, sub_name):
            notes.append(_format_attachment_note(sub_name, sub_ctype))
            continue
        if sub_ctype == "text/plain":
            plain_candidates.append(sub)
        elif sub_ctype == "text/html" or (sub.is_multipart() and sub_ctype == "multipart/related"):
            html_candidates.append(sub)
        else:
            other_candidates.append(sub)

    if plain_candidates:
        plain_blocks: list[str] = []
        plain_notes: list[str] = []
        for sub in plain_candidates:
            if budget.exhausted:
                break
            plain_blocks.extend(
                _extract_eml_part_blocks(sub, notes=plain_notes, budget=budget, depth=depth)
            )
        if plain_blocks:
            notes.extend(plain_notes)
            return plain_blocks

    if html_candidates:
        html_blocks: list[str] = []
        for sub in html_candidates:
            if budget.exhausted:
                break
            html_blocks.extend(
                _extract_eml_part_blocks(sub, notes=notes, budget=budget, depth=depth)
            )
        if html_blocks:
            return html_blocks

    other_blocks: list[str] = []
    for sub in other_candidates:
        if budget.exhausted:
            break
        other_blocks.extend(
            _extract_eml_part_blocks(sub, notes=notes, budget=budget, depth=depth)
        )
    return other_blocks


def extract_eml_text(content: bytes) -> tuple[str, list[str]]:
    """Extract headers, body, forwarded messages, and delivery reports from an EML message."""
    if not content or not content.strip():
        raise ValueError("EML file is empty.")
    if b"\x00" in content[:1024]:
        raise ValueError("EML file is malformed or unreadable.")

    sanitized_content = _sanitize_eml_header_cr(content)
    try:
        msg = BytesParser(policy=email_policy.default).parsebytes(sanitized_content)
    except Exception as exc:
        raise ValueError("EML file is malformed or unreadable.") from exc

    header_names = {k.lower() for k in msg.keys()}
    if not (header_names & _RECOGNIZED_EMAIL_HEADERS):
        raise ValueError("EML file is malformed or missing standard email headers.")

    if _is_encrypted_smime(msg):
        raise ValueError("Encrypted EML messages are not supported.")

    notes: list[str] = []
    if any(isinstance(defect, _HEADER_BREAK_DEFECTS) for defect in getattr(msg, "defects", ())):
        notes.append("Email header block broke off early or was malformed")

    budget = TextBudget()
    header_lines = _extract_email_headers(
        msg,
        header_order=_EMAIL_HEADER_ORDER,
        notes=notes,
        budget=budget,
    )

    # Reserve the "Message:" marker (plus its trailing newline) before reading the body.
    message_marker = ""
    if header_lines and not budget.exhausted:
        taken_marker = budget.take("Message:", sep_len=3)
        if taken_marker:
            message_marker = taken_marker

    body_blocks = _extract_eml_part_blocks(msg, notes=notes, budget=budget, depth=0)
    body = "\n\n".join(body_blocks)

    sections: list[str] = []
    if header_lines:
        sections.append("\n".join(header_lines))
    if body:
        if message_marker:
            sections.append(f"{message_marker}\n{body}")
        else:
            sections.append(body)
    elif not header_lines:
        raise ValueError("EML file contains no readable headers or body.")
    elif not budget.exhausted:
        notes.append("Email message had no readable text body")

    budget.add_notes(notes)
    return "\n\n".join(sections), _finalize_notes(notes)


__all__ = [
    "BUDGET_EXCEEDED_NOTE",
    "MAX_CELL_CHARS",
    "MAX_DOCUMENT_CHARS",
    "MAX_NOTE_CHARS",
    "MAX_NOTE_NAME_CHARS",
    "MAX_PPTX_SLIDES",
    "MAX_PPTX_TABLE_CELLS",
    "MAX_READ_NOTES",
    "MAX_XLSX_COLS_PER_ROW",
    "MAX_XLSX_ROWS_PER_SHEET",
    "MAX_XLSX_TOTAL_CELLS",
    "TextBudget",
    "extract_eml_text",
    "extract_html_text",
    "extract_pptx_text",
    "extract_xlsx_text",
]
