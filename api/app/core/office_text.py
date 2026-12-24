"""Local-only text extractors for XLSX, PPTX, EML, and HTML files.

Each extractor accepts raw file bytes and returns ``(text, notes)``, where
``notes`` is a list of short plain-language notes describing anything that was
not read (hidden or empty sheets, uncached formulas, picture-only slides,
unread email attachments, skipped images, or row/cell caps).

No extractor ever performs network access or resolves external XML entities.
"""

from __future__ import annotations

import base64
import codecs
import datetime
import io
import math
import quopri
import re
from email import policy as email_policy
from email.header import decode_header, make_header
from email.message import Message
from email.parser import BytesParser
from html.parser import HTMLParser
from itertools import zip_longest
from typing import Any

from .archive_safety import (
    UnsafeArchiveError,
    validate_pptx_archive,
    validate_xlsx_archive,
)

MAX_XLSX_ROWS_PER_SHEET = 10_000
MAX_XLSX_COLS_PER_ROW = 200
MAX_XLSX_TOTAL_CELLS = 100_000

MAX_PPTX_SLIDES = 500
MAX_PPTX_TABLE_CELLS = 100_000
MAX_PPTX_GROUP_DEPTH = 32

_CHARSET_ALIASES: dict[str, str] = {
    "x-mac-roman": "mac_roman",
    "macroman": "mac_roman",
    "win-1252": "cp1252",
    "win1252": "cp1252",
    "windows-1252": "cp1252",
    "ks_c_5601-1987": "cp949",
    "unicode-1-1-utf-7": "utf-7",
    "utf8": "utf-8",
    "latin1": "latin-1",
    "iso-8859-1": "iso-8859-1",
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
_NEWLINE_COLLAPSE_RE = re.compile(r"\n{3,}")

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


def _clean_inline(text: str) -> str:
    """Collapse internal line breaks and repeated spaces into a single-line string."""
    if not text:
        return ""
    cleaned = text.replace("\xa0", " ").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _normalize_charset(name: str | None) -> str | None:
    if not name:
        return None
    cleaned = name.strip().strip("\"'").lower()
    if not cleaned:
        return None
    return _CHARSET_ALIASES.get(cleaned, cleaned)


def _lookup_codec(charset: str | None) -> str | None:
    normalized = _normalize_charset(charset)
    if not normalized:
        return None
    try:
        return codecs.lookup(normalized).name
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
                    f"Some bytes could not be decoded using charset {declared_charset}",
                )
        for fallback in ("utf-8", "cp1252"):
            try:
                return (
                    raw.decode(fallback),
                    f"Unknown charset {declared_charset}; decoded as {fallback}",
                )
            except UnicodeDecodeError:
                continue
        return (
            raw.decode("latin-1", errors="replace"),
            f"Unknown charset {declared_charset}; decoded as latin-1",
        )

    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252"), None
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace"), None


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------

def _is_formula_value(value: Any) -> bool:
    if isinstance(value, str) and value.startswith("="):
        return True
    return type(value).__name__ in {"ArrayFormula", "DataTableFormula"}


def _format_xlsx_cell(value: Any) -> str:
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
        if math.isfinite(value) and value.is_integer():
            return str(int(value))
        return str(value)
    return _clean_inline(str(value))


def extract_xlsx_text(content: bytes) -> tuple[str, list[str]]:
    """Extract sheet names and cell rows from an XLSX workbook in read-only mode."""
    validate_xlsx_archive(content)
    import openpyxl

    wb_values = None
    wb_formulas = None
    try:
        wb_values = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        wb_formulas = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=False)

        sections: list[str] = []
        notes: list[str] = []
        total_cells_read = 0
        cell_cap_hit = False

        for sheet_name in wb_values.sheetnames:
            ws_val = wb_values[sheet_name]
            ws_raw = wb_formulas[sheet_name]

            if getattr(ws_val, "sheet_state", "visible") != "visible":
                notes.append(f"Sheet {sheet_name} is hidden")

            if not hasattr(ws_val, "iter_rows"):
                notes.append(f"Sheet {sheet_name} is a chart sheet and was not read")
                continue

            if cell_cap_hit:
                notes.append(
                    f"Sheet {sheet_name} was not read because the workbook exceeded "
                    f"{MAX_XLSX_TOTAL_CELLS} cells"
                )
                continue

            sheet_lines: list[str] = [f"Sheet: {sheet_name}"]
            non_empty_rows = 0
            missing_formulas = 0
            cols_capped = False

            val_iter = ws_val.iter_rows(values_only=True)
            raw_iter = ws_raw.iter_rows(values_only=True)

            for row_idx, (val_row, raw_row) in enumerate(
                zip_longest(val_iter, raw_iter, fillvalue=()),
                start=1,
            ):
                if row_idx > MAX_XLSX_ROWS_PER_SHEET:
                    notes.append(
                        f"Sheet {sheet_name} exceeded {MAX_XLSX_ROWS_PER_SHEET} rows; "
                        f"remaining rows were not read"
                    )
                    break

                max_len = max(len(val_row), len(raw_row))
                if max_len > MAX_XLSX_COLS_PER_ROW:
                    extra_has_data = any(
                        cell is not None for cell in val_row[MAX_XLSX_COLS_PER_ROW:]
                    ) or any(
                        cell is not None for cell in raw_row[MAX_XLSX_COLS_PER_ROW:]
                    )
                    if extra_has_data:
                        cols_capped = True

                val_slice = val_row[:MAX_XLSX_COLS_PER_ROW]
                raw_slice = raw_row[:MAX_XLSX_COLS_PER_ROW]

                formatted_cells: list[str] = []
                for val_cell, raw_cell in zip_longest(val_slice, raw_slice, fillvalue=None):
                    if val_cell is not None or raw_cell is not None:
                        total_cells_read += 1
                        if total_cells_read > MAX_XLSX_TOTAL_CELLS:
                            cell_cap_hit = True
                            notes.append(
                                f"Workbook exceeded {MAX_XLSX_TOTAL_CELLS} cells; "
                                f"remaining cells were not read"
                            )
                            break

                    if val_cell is None and _is_formula_value(raw_cell):
                        missing_formulas += 1
                        formatted_cells.append("")
                    else:
                        formatted_cells.append(_format_xlsx_cell(val_cell))

                while formatted_cells and formatted_cells[-1] == "":
                    formatted_cells.pop()

                if formatted_cells:
                    sheet_lines.append(" | ".join(formatted_cells))
                    non_empty_rows += 1

                if cell_cap_hit:
                    break

            if cols_capped:
                notes.append(
                    f"Sheet {sheet_name} had rows wider than {MAX_XLSX_COLS_PER_ROW} columns; "
                    f"extra cells were not read"
                )
            if missing_formulas == 1:
                notes.append(f"Sheet {sheet_name} has 1 formula with no saved value")
            elif missing_formulas > 1:
                notes.append(
                    f"Sheet {sheet_name} has {missing_formulas} formulas with no saved value"
                )
            if non_empty_rows == 0 and missing_formulas == 0 and not cell_cap_hit:
                notes.append(f"Sheet {sheet_name} is empty")

            sections.append("\n".join(sheet_lines))

        return "\n\n".join(sections), notes
    except UnsafeArchiveError:
        raise
    except Exception as exc:
        raise UnsafeArchiveError("XLSX archive is malformed or unreadable.") from exc
    finally:
        if wb_values is not None:
            try:
                wb_values.close()
            except Exception:
                pass
        if wb_formulas is not None:
            try:
                wb_formulas.close()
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


def extract_pptx_text(content: bytes) -> tuple[str, list[str]]:
    """Extract slide titles, text boxes, group shapes, tables, and speaker notes from PPTX."""
    validate_pptx_archive(content)
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    try:
        prs = Presentation(io.BytesIO(content))
        sections: list[str] = []
        notes: list[str] = []
        total_table_cells = 0
        table_cap_hit = False

        for slide_idx, slide in enumerate(prs.slides, start=1):
            if slide_idx > MAX_PPTX_SLIDES:
                notes.append(
                    f"Presentation exceeded {MAX_PPTX_SLIDES} slides; "
                    f"remaining slides were not read"
                )
                break

            title_shape = slide.shapes.title
            title_element = title_shape._element if title_shape is not None else None
            title = ""
            if title_shape is not None and title_shape.has_text_frame:
                title = " ".join(_extract_text_frame_lines(title_shape.text_frame))

            body_lines: list[str] = []
            has_picture = False

            def _walk_shapes(shapes: Any, depth: int = 0) -> None:
                nonlocal has_picture, total_table_cells, table_cap_hit
                if depth > MAX_PPTX_GROUP_DEPTH:
                    return
                for shape in shapes:
                    if title_element is not None and shape._element is title_element:
                        continue
                    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                        _walk_shapes(shape.shapes, depth + 1)
                        continue
                    if _is_pptx_picture(shape, MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.PLACEHOLDER):
                        has_picture = True
                    if shape.has_table:
                        for row in shape.table.rows:
                            if table_cap_hit:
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
                                cell_text = " ".join(
                                    _extract_text_frame_lines(cell.text_frame)
                                ) if cell.text_frame is not None else _clean_inline(cell.text or "")
                                cells.append(cell_text)
                            row_text = " | ".join(cells)
                            if row_text.strip(" |"):
                                body_lines.append(row_text)
                        continue
                    if shape.has_text_frame:
                        body_lines.extend(_extract_text_frame_lines(shape.text_frame))

            _walk_shapes(slide.shapes)

            speaker_notes: list[str] = []
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                speaker_notes = _extract_text_frame_lines(slide.notes_slide.notes_text_frame)

            slide_lines: list[str] = [f"Slide {slide_idx}: {title}" if title else f"Slide {slide_idx}"]
            slide_lines.extend(body_lines)
            if speaker_notes:
                slide_lines.append("Notes:")
                slide_lines.extend(speaker_notes)

            has_any_text = bool(title or body_lines or speaker_notes)
            if not has_any_text:
                if has_picture:
                    notes.append(f"Slide {slide_idx} has only pictures")
                else:
                    notes.append(f"Slide {slide_idx} is empty")

            sections.append("\n".join(slide_lines))

        return "\n\n".join(sections), notes
    except UnsafeArchiveError:
        raise
    except Exception as exc:
        raise UnsafeArchiveError("PPTX archive is malformed or unreadable.") from exc


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

def _sniff_html_charset(content: bytes) -> str | None:
    head = content[:4096].decode("latin-1", errors="ignore")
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


class _PlainHTMLParser(HTMLParser):
    """Extract plain structured text from HTML without executing or fetching anything."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})
    _BLOCK_TAGS = frozenset({
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "div", "section", "article", "header", "footer", "main", "aside",
        "nav", "blockquote", "pre", "address", "dt", "dd", "figcaption",
        "ul", "ol", "dl", "hr",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._in_title = False
        self._title_parts: list[str] = []
        self._current_block: list[str] = []
        self._in_list_item = False
        self._list_item_parts: list[str] = []
        self._table_rows: list[list[list[str]]] = []
        self._table_cell_active: list[bool] = []
        self._blocks: list[str] = []
        self.image_count = 0

    @property
    def _in_cell(self) -> bool:
        return bool(self._table_cell_active and self._table_cell_active[-1])

    def _flush_block(self) -> None:
        if not self._current_block:
            return
        text = _clean_inline("".join(self._current_block))
        self._current_block.clear()
        if text:
            self._blocks.append(text)

    def _flush_list_item(self) -> None:
        if not self._list_item_parts:
            return
        text = _clean_inline("".join(self._list_item_parts))
        self._list_item_parts.clear()
        if text:
            self._blocks.append(f"- {text}")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_stack.append(tag)
            return
        if self._skip_stack:
            return
        if tag == "img":
            self.image_count += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if tag == "tr":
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
        if tag == "br":
            if self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            elif self._in_list_item:
                self._list_item_parts.append(" ")
            else:
                self._flush_block()
            return
        if tag in self._BLOCK_TAGS:
            if self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            else:
                self._flush_block()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_stack:
            if tag in self._skip_stack:
                while self._skip_stack:
                    popped = self._skip_stack.pop()
                    if popped == tag:
                        break
            return
        if tag == "title":
            self._in_title = False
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
                    self._blocks.append(row_text)
            return
        if tag == "li":
            if not self._in_cell:
                self._flush_list_item()
                self._in_list_item = False
            return
        if tag in self._BLOCK_TAGS:
            if self._in_cell and self._table_rows and self._table_rows[-1]:
                self._table_rows[-1][-1].append(" ")
            else:
                self._flush_block()

    def handle_data(self, data: str) -> None:
        if self._skip_stack or not data:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._in_cell and self._table_rows and self._table_rows[-1]:
            self._table_rows[-1][-1].append(data)
            return
        if self._in_list_item:
            self._list_item_parts.append(data)
            return
        self._current_block.append(data)

    def handle_comment(self, data: str) -> None:
        return

    def get_text(self) -> str:
        self._flush_block()
        self._flush_list_item()
        while self._table_rows:
            row = self._table_rows.pop(0)
            cells = [_clean_inline("".join(cell)) for cell in row]
            row_text = " | ".join(cells)
            if row_text.strip(" |"):
                self._blocks.append(row_text)

        title = _clean_inline("".join(self._title_parts))
        blocks = list(self._blocks)
        if title and (not blocks or blocks[0] != title):
            blocks.insert(0, title)
        text = "\n".join(blocks)
        return _NEWLINE_COLLAPSE_RE.sub("\n\n", text).strip()


def extract_html_text(
    content: bytes,
    *,
    charset_hint: str | None = None,
) -> tuple[str, list[str]]:
    """Extract readable plain text from HTML bytes while honouring declared charsets."""
    if not content or not content.strip():
        raise ValueError("HTML file is empty.")

    has_wide_bom = content.startswith(
        (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)
    )
    if not has_wide_bom and b"\x00" in content[:4096]:
        raise ValueError("HTML file appears to be binary or unreadable.")

    declared = _sniff_html_charset(content) or charset_hint
    html_str, decode_note = _decode_bytes(content, declared)

    parser = _PlainHTMLParser()
    parser.feed(html_str)
    parser.close()

    text = parser.get_text()
    notes: list[str] = []
    if decode_note:
        notes.append(decode_note)
    if parser.image_count == 1:
        notes.append("1 image was not read")
    elif parser.image_count > 1:
        notes.append(f"{parser.image_count} images were not read")
    if not text:
        notes.append("HTML document contained no readable text")
    return text, notes


# ---------------------------------------------------------------------------
# EML
# ---------------------------------------------------------------------------

def _decode_raw_header(raw_value: str) -> str:
    parts: list[str] = []
    for chunk, charset in decode_header(raw_value):
        if isinstance(chunk, bytes):
            decoded, _ = _decode_bytes(chunk, charset)
            parts.append(decoded)
        else:
            parts.append(chunk)
    return _clean_inline("".join(parts))


def _safe_header(msg: Message, name: str) -> str:
    try:
        value = msg.get(name)
        if value is None:
            return ""
        return _clean_inline(str(value))
    except Exception:
        pass
    try:
        raw_values = [val for key, val in msg.raw_items() if key.lower() == name.lower()]
        if not raw_values:
            return ""
        return _decode_raw_header(raw_values[0])
    except Exception:
        return ""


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


def extract_eml_text(content: bytes) -> tuple[str, list[str]]:
    """Extract headers and preferred text body from an EML message without reading attachments."""
    if not content or not content.strip():
        raise ValueError("EML file is empty.")
    if b"\x00" in content[:1024]:
        raise ValueError("EML file is malformed or unreadable.")

    try:
        msg = BytesParser(policy=email_policy.default).parsebytes(content)
    except Exception as exc:
        raise ValueError("EML file is malformed or unreadable.") from exc

    header_names = {k.lower() for k in msg.keys()}
    if not (header_names & _RECOGNIZED_EMAIL_HEADERS):
        raise ValueError("EML file is malformed or missing standard email headers.")

    if _is_encrypted_smime(msg):
        raise ValueError("Encrypted EML messages are not supported.")

    header_lines: list[str] = []
    for header_name in _EMAIL_HEADER_ORDER:
        value = _safe_header(msg, header_name)
        if value:
            header_lines.append(f"{header_name}: {value}")

    plain_parts: list[str] = []
    html_parts: list[tuple[bytes, str | None]] = []
    notes: list[str] = []

    def _walk_message(part: Message) -> None:
        if _is_encrypted_smime(part):
            raise ValueError("Encrypted EML messages are not supported.")

        disposition = (part.get_content_disposition() or "").lower()
        filename = _safe_filename(part)
        ctype = (part.get_content_type() or "text/plain").lower()

        if part.is_multipart():
            if disposition == "attachment" or (ctype == "message/rfc822" and filename):
                notes.append(f"Attachment not read: {filename or f'unnamed ({ctype})'}")
                return
            subparts = part.get_payload()
            if isinstance(subparts, list):
                for sub in subparts:
                    if isinstance(sub, Message):
                        _walk_message(sub)
            return

        if disposition == "attachment" or (filename and ctype not in {"text/plain", "text/html"}):
            notes.append(f"Attachment not read: {filename or f'unnamed ({ctype})'}")
            return

        if ctype == "text/plain":
            raw = _decode_part_payload(part)
            decoded, decode_note = _decode_bytes(raw, part.get_content_charset())
            if decode_note:
                notes.append(decode_note)
            cleaned = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
            if cleaned:
                plain_parts.append(cleaned)
            return

        if ctype == "text/html":
            raw = _decode_part_payload(part)
            if raw.strip():
                html_parts.append((raw, part.get_content_charset()))
            return

        if ctype not in {"application/pgp-signature", "application/pkcs7-signature"}:
            notes.append(f"Attachment not read: {filename or f'unnamed ({ctype})'}")

    _walk_message(msg)

    body = ""
    if plain_parts:
        body = "\n\n".join(plain_parts)
    elif html_parts:
        converted_parts: list[str] = []
        for raw_html, charset in html_parts:
            try:
                html_text, html_notes = extract_html_text(raw_html, charset_hint=charset)
            except ValueError:
                continue
            if html_text:
                converted_parts.append(html_text)
            notes.extend(html_notes)
        body = "\n\n".join(converted_parts)

    sections: list[str] = []
    if header_lines:
        sections.append("\n".join(header_lines))
    if body:
        sections.append(body)
    elif not header_lines:
        raise ValueError("EML file contains no readable headers or body.")
    else:
        notes.append("Email message had no readable text body")

    return "\n\n".join(sections), notes


__all__ = [
    "MAX_PPTX_SLIDES",
    "MAX_PPTX_TABLE_CELLS",
    "MAX_XLSX_COLS_PER_ROW",
    "MAX_XLSX_ROWS_PER_SHEET",
    "MAX_XLSX_TOTAL_CELLS",
    "extract_eml_text",
    "extract_html_text",
    "extract_pptx_text",
    "extract_xlsx_text",
]
