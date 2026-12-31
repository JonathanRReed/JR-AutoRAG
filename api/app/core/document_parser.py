"""Document parser provider layer with optional Docling support."""

from __future__ import annotations

import json
import mimetypes
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from ..model_store import EXTRA_COMMAND
from .archive_safety import validate_docx_archive, validate_pptx_archive

DOCLING_ONLY_SUFFIXES = frozenset({".doc", ".png", ".jpg", ".jpeg", ".tiff", ".tif"})

ParsedBlockType = Literal["text", "heading", "table", "image", "ocr", "metadata"]


@dataclass
class ParsedBlock:
    type: ParsedBlockType
    text: str = ""
    page: int | None = None
    heading_level: int | None = None
    confidence: float = 1.0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class ParsedPage:
    number: int
    text: str = ""
    blocks: list[ParsedBlock] = field(default_factory=list)
    confidence: float = 1.0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class ChunkProvenance:
    parser: str
    page_numbers: list[int] = field(default_factory=list)
    block_types: list[str] = field(default_factory=list)
    heading_path: list[str] = field(default_factory=list)
    confidence: float = 1.0


@dataclass
class ParserResult:
    provider: str
    engine: str
    text: str
    pages: list[ParsedPage] = field(default_factory=list)
    blocks: list[ParsedBlock] = field(default_factory=list)
    confidence: float = 1.0
    used_ocr: bool = False
    warnings: list[str] = field(default_factory=list)
    raw_metadata: dict[str, object] = field(default_factory=dict)
    page_count: int | None = None
    # False when the parser gave one run of text and nobody knows which page each part came from.
    pages_known: bool = False

    def preview_payload(self, max_blocks: int = 80) -> dict[str, object]:
        pages = [
            {
                "number": page.number,
                "text": page.text[:1200],
                "confidence": page.confidence,
                "metadata": page.metadata,
                "blocks": [asdict(block) for block in page.blocks[:20]],
            }
            for page in self.pages[:20]
        ]
        page_count = self.page_count if self.page_count is not None else len(self.pages)
        return {
            "parser_provider": self.provider,
            "parser_engine": self.engine,
            "confidence": self.confidence,
            "used_ocr": self.used_ocr,
            "warnings": self.warnings,
            "page_count": page_count,
            "block_count": len(self.blocks),
            "blocks": [asdict(block) for block in self.blocks[:max_blocks]],
            "pages": pages,
            "metadata": self.raw_metadata,
        }


class DocumentParserProvider(Protocol):
    name: str

    def available(self) -> bool:
        ...

    def parse(self, content: bytes, metadata: dict[str, str] | None = None) -> ParserResult:
        ...


def _infer_suffix(metadata: dict[str, str] | None) -> str:
    filename = (metadata or {}).get("filename") or (metadata or {}).get("original_filename")
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix:
            return suffix
    content_type = (metadata or {}).get("content_type")
    if content_type:
        return (mimetypes.guess_extension(content_type) or "").lower()
    return ".bin"


_HEADING_LINE_RE = re.compile(r"^(#{1,6})[ \t]+(.+)$")
_TABLE_SEP_LINE_RE = re.compile(r"^\|(?:\s*:?-{1,}:?\s*\|)+$|^\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)+$")


def _is_table_header_pair(header: str, separator: str) -> bool:
    return "|" in header and bool(_TABLE_SEP_LINE_RE.match(separator.strip()))


def _split_markdown_blocks(markdown: str) -> list[str]:
    """Split a text at its blank lines, and take a table out of the lines around it."""
    result: list[str] = []
    for raw in re.split(r"\n{2,}", markdown.replace("\r\n", "\n").replace("\r", "\n")):
        if not raw.strip():
            continue
        lines = raw.split("\n")
        pending: list[str] = []
        i = 0
        while i < len(lines):
            if i + 1 < len(lines) and _is_table_header_pair(lines[i], lines[i + 1]):
                if pending:
                    block = "\n".join(pending).strip()
                    if block:
                        result.append(block)
                    pending = []
                table_lines = [lines[i].strip(), lines[i + 1].strip()]
                i += 2
                while i < len(lines):
                    nxt = lines[i].strip()
                    if "|" not in nxt:
                        break
                    table_lines.append(nxt)
                    i += 1
                result.append("\n".join(table_lines))
                continue
            pending.append(lines[i])
            i += 1
        if pending:
            block = "\n".join(pending).strip()
            if block:
                result.append(block)
    return result


def _blocks_from_markdown(
    markdown: str,
    hash_headings: bool = True,
    *,
    page: int | None = None,
    heading_path: list[str] | None = None,
) -> list[ParsedBlock]:
    """The blocks of a text. With `page`, all of it is on that page, under the headings before it."""
    blocks: list[ParsedBlock] = []
    current_page = page or 1
    heading_path = list(heading_path) if heading_path else []
    for text in _split_markdown_blocks(markdown):
        if page is None and ("\f" in text or "[PAGE_BREAK]" in text):
            current_page += 1
        # The text of a Markdown upload has lost its heading markers, so a
        # "# " line left in it is a comment inside a code block.
        heading_match = _HEADING_LINE_RE.match(text) if hash_headings else None
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_path = heading_path[: max(level - 1, 0)] + [title]
            blocks.append(
                ParsedBlock(
                    type="heading",
                    text=title,
                    page=current_page,
                    heading_level=level,
                    metadata={"heading_path": list(heading_path)},
                )
            )
            continue
        lines = text.split("\n")
        block_type: ParsedBlockType = (
            "table" if len(lines) >= 2 and _is_table_header_pair(lines[0], lines[1]) else "text"
        )
        blocks.append(
            ParsedBlock(
                type=block_type,
                text=text,
                page=current_page,
                metadata={"heading_path": list(heading_path)},
            )
        )
    return blocks


def _pages_from_blocks(blocks: list[ParsedBlock], fallback_text: str) -> list[ParsedPage]:
    by_page: dict[int, list[ParsedBlock]] = {}
    for block in blocks:
        by_page.setdefault(block.page or 1, []).append(block)
    if not by_page:
        by_page[1] = [ParsedBlock(type="text", text=fallback_text[:1200], page=1)]
    pages: list[ParsedPage] = []
    for page_number in sorted(by_page):
        page_blocks = by_page[page_number]
        text = "\n\n".join(block.text for block in page_blocks if block.text)
        confidence = sum(block.confidence for block in page_blocks) / max(len(page_blocks), 1)
        pages.append(ParsedPage(number=page_number, text=text, blocks=page_blocks, confidence=confidence))
    return pages


def _in_a_picture(item: dict[str, object], document: dict[str, object]) -> bool:
    for _ in range(32):  # a list or a group may stand in between
        parent = item.get("parent")
        reference = parent.get("$ref") if isinstance(parent, dict) else None
        kind, _, index = str(reference or "").removeprefix("#/").partition("/")
        if kind == "pictures":
            return True
        above = document.get(kind)
        if not isinstance(above, list) or not index.isdigit() or int(index) >= len(above) or not isinstance(above[int(index)], dict):
            return False
        item = above[int(index)]
    return True


def _docling_page_texts(document: dict[str, object]) -> dict[int, list[str]]:
    """The texts of each page, from the places ("prov") Docling gives for its items.

    Empty when the shape is not the one we know: then nobody knows what was on which page.
    Only the body counts. Docling leaves its other layers, and the words it saw inside a
    picture, out of the Markdown that is stored, so those pages are not read.
    """
    pages: dict[int, list[str]] = {}
    for kind in ("texts", "tables"):
        items = document.get(kind)
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or item.get("content_layer", "body") != "body" or _in_a_picture(item, document):
                continue
            data = item.get("data")
            cells = data.get("table_cells") if isinstance(data, dict) else None
            text = item.get("text")
            if isinstance(cells, list):
                text = " ".join(str(cell.get("text", "")) for cell in cells if isinstance(cell, dict))
            places = item.get("prov")
            if not isinstance(text, str) or not text.strip() or not isinstance(places, list) or not places:
                continue
            for place in places:
                number = place.get("page_no") if isinstance(place, dict) else None
                if not isinstance(number, int) or number < 1:
                    continue
                part = text
                if len(places) > 1:  # goes on over a page break: each page gets only its own part
                    span = place.get("charspan")
                    if not (isinstance(span, (list, tuple)) and len(span) == 2 and all(isinstance(end, int) for end in span)):
                        continue
                    part = text[span[0]:span[1]]
                if part.strip():
                    pages.setdefault(number, []).append(part.strip())
    return pages


class DoclingDocumentParser:
    name = "docling"

    def available(self) -> bool:
        try:
            from docling.document_converter import DocumentConverter  # noqa: F401
        except Exception:
            return False
        return True

    def parse(self, content: bytes, metadata: dict[str, str] | None = None) -> ParserResult:
        suffix = _infer_suffix(metadata)
        if suffix == ".docx":
            validate_docx_archive(content)
        elif suffix == ".pptx":
            validate_pptx_archive(content)
        try:
            from docling.document_converter import DocumentConverter
        except Exception as exc:
            raise RuntimeError(
                f"Docling is not installed. Install the optional ML packages with: {EXTRA_COMMAND}"
            ) from exc

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / f"input{suffix}"
            path.write_bytes(content)
            converter = DocumentConverter()
            result = converter.convert(path)
            document = result.document
            text = document.export_to_markdown()
            raw_metadata: dict[str, object] = {}
            try:
                raw_metadata = document.export_to_dict()
            except Exception:
                raw_metadata = {}

        blocks = _blocks_from_markdown(text)
        status = str(getattr(result, "status", "") or "")
        errors = getattr(result, "errors", []) or []
        warnings = [str(error) for error in errors][:8]
        confidence = 0.95 if text.strip() else 0.0
        if status and "success" not in status.lower():
            confidence = min(confidence, 0.5)
        docling_pages = raw_metadata.get("pages") if isinstance(raw_metadata, dict) else None
        page_count = len(docling_pages) if isinstance(docling_pages, (dict, list)) and docling_pages else None
        page_texts = _docling_page_texts(raw_metadata) if isinstance(raw_metadata, dict) else {}
        if page_texts:
            places: dict[str, set[int]] = {}
            for number, texts in page_texts.items():
                for part in texts:
                    places.setdefault(part, set()).add(number)
            for block in blocks:
                # The Markdown has no pages, so a block gets one only when its text is found on just one.
                found = places.get(block.text, set())
                block.page = next(iter(found)) if len(found) == 1 else None
            pages = [ParsedPage(number=number, text="\n\n".join(page_texts[number])) for number in sorted(page_texts)]
        else:
            pages = _pages_from_blocks(blocks, text)
            if page_count != 1 and suffix == ".pdf":
                for block in blocks:
                    block.page = None
        return ParserResult(
            provider=self.name,
            engine="docling.DocumentConverter",
            text=text,
            pages=pages,
            blocks=blocks,
            confidence=confidence,
            used_ocr=any(block.type == "ocr" for block in blocks),
            warnings=warnings,
            raw_metadata={"status": status, "docling": raw_metadata},
            page_count=page_count,
            pages_known=bool(page_texts) or page_count == 1,
        )


class NativeDocumentParser:
    name = "native"

    def available(self) -> bool:
        return True

    def parse(self, content: bytes, metadata: dict[str, str] | None = None) -> ParserResult:
        suffix = _infer_suffix(metadata)
        if suffix in {".xlsx", ".pptx"} or (
            suffix != ".docx"
            and content.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"))
        ):
            return ParserResult(
                provider=self.name,
                engine="binary-archive-native",
                text="",
                pages=[],
                blocks=[],
                confidence=0.0,
            )
        text = content.decode("utf-8", errors="ignore")
        confidence = 1.0 if text.strip() else 0.0
        blocks = _blocks_from_markdown(text)
        pages = _pages_from_blocks(blocks, text)
        return ParserResult(
            provider=self.name,
            engine="utf8-markdown-native",
            text=text,
            pages=pages,
            blocks=blocks,
            confidence=confidence,
        )


class DocumentParserRouter:
    """Prefer Docling when available, otherwise leave native extraction in control."""

    def __init__(self, prefer_docling: bool = True) -> None:
        self._docling = DoclingDocumentParser()
        self._native = NativeDocumentParser()
        self._prefer_docling = prefer_docling

    def parse(self, content: bytes, metadata: dict[str, str] | None = None) -> ParserResult:
        suffix = _infer_suffix(metadata)
        if suffix in DOCLING_ONLY_SUFFIXES:
            if not self._docling.available():
                raise RuntimeError(
                    f"Reading {suffix} files requires Docling, which is not installed. "
                    f"Install the optional ML packages with: {EXTRA_COMMAND}"
                )
            return self._docling.parse(content, metadata)
        docling_candidate = suffix in {".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".markdown"}
        if self._prefer_docling and docling_candidate and self._docling.available():
            try:
                return self._docling.parse(content, metadata)
            except Exception as exc:
                native = self._native.parse(content, metadata)
                native.warnings.append(f"Docling fallback: {exc}")
                return native
        return self._native.parse(content, metadata)


def parser_result_from_text(
    text: str,
    provider: str = "native",
    engine: str = "stored-text",
    confidence: float = 0.75,
    used_ocr: bool = False,
    raw_metadata: dict[str, object] | None = None,
    hash_headings: bool = True,
    page_texts: list[tuple[int, str]] | None = None,
) -> ParserResult:
    """With `page_texts`, the number and text of each page, the blocks keep their real page numbers."""
    blocks: list[ParsedBlock] = []
    heading_path: list[str] = []
    for number, page_text in page_texts or []:
        found = _blocks_from_markdown(page_text, hash_headings, page=number, heading_path=heading_path)
        if found:
            heading_path = found[-1].metadata["heading_path"]  # type: ignore[assignment]
        blocks.extend(found)
    if not blocks:
        blocks = _blocks_from_markdown(text, hash_headings)
    pages = _pages_from_blocks(blocks, text)
    return ParserResult(
        provider=provider,
        engine=engine,
        text=text,
        pages=pages,
        blocks=blocks,
        confidence=confidence,
        used_ocr=used_ocr,
        raw_metadata=raw_metadata or {},
    )


def parser_result_to_metadata(
    result: ParserResult,
    extraction_metadata: dict[str, str] | None = None,
) -> dict[str, str]:
    if extraction_metadata:
        merged = dict(result.raw_metadata)
        merged.update(
            {
                "extraction_method": extraction_metadata.get("extraction_method", ""),
                "extraction_engine": extraction_metadata.get("extraction_engine", ""),
                "ocr_policy": extraction_metadata.get("ocr_policy", ""),
                "ocr_used": extraction_metadata.get("ocr_used", "False"),
                "ocr_attempted": extraction_metadata.get("ocr_attempted", ""),
            }
        )
        result.raw_metadata = merged
        if result.page_count is None:
            pages_total = extraction_metadata.get("pages_total", "")
            if pages_total.isdigit():
                result.page_count = int(pages_total)
    payload = result.preview_payload()
    block_types = sorted({block.type for block in result.blocks})
    headings = [block.text for block in result.blocks if block.type == "heading"][:20]
    return {
        "parser_provider": result.provider,
        "parser_engine": result.engine,
        "parser_confidence": f"{result.confidence:.3f}",
        "parser_page_count": str(payload["page_count"]),
        "parser_block_count": str(len(result.blocks)),
        "parser_block_types": ",".join(block_types),
        "parser_headings_json": json.dumps(headings),
        "parser_used_ocr": str(result.used_ocr),
        "parser_preview_json": json.dumps(payload),
    }


def build_preview_from_document_metadata(metadata: dict[str, str], text: str) -> dict[str, object]:
    raw = metadata.get("parser_preview_json", "")
    if raw:
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass
    from .markdown_text import uses_hash_headings
    from .places import from_metadata

    places, _ = from_metadata(metadata)
    result = parser_result_from_text(
        text=text,
        provider=metadata.get("parser_provider", "native"),
        engine=metadata.get("parser_engine", "stored-text"),
        confidence=float(metadata.get("parser_confidence", "0.75") or 0.75),
        used_ocr=metadata.get("parser_used_ocr", "").lower() == "true",
        hash_headings=uses_hash_headings(metadata),
        page_texts=[(name, text[start:end]) for name, start, end in places.spans if isinstance(name, int)] if places and places.kind == "page" else None,
    )
    pages_total = metadata.get("pages_total") or metadata.get("parser_page_count", "")
    if pages_total.isdigit():
        result.page_count = int(pages_total)
    from .pdf_pages import reading_warnings

    result.warnings = reading_warnings(metadata)
    return result.preview_payload()
