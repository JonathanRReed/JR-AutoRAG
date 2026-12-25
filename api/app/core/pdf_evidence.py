"""Exact, local original-PDF evidence. No OCR or fuzzy coordinate guesses: only words that are on the page once are marked."""
from __future__ import annotations

import base64
import io
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

# The lines ingestion puts above each passage. They are not on the page.
_ADDED_HEADER = re.compile(r"^Document: [^\n]*\n(?:(?!Document: |---\n).*\n)*?---\n|^\[Document: [^\n]*\]\n", re.MULTILINE)
_PAGE_BREAK = re.compile(r"\[PAGE_BREAK\]|\f")
# Signs that differ between a page and its stored text: hyphens at line ends, Markdown, table lines, bullets.
# A point, comma or dash inside a number stays, so 1.5 is never taken for 15.
_NOT_COMPARED = re.compile(r"(?!(?<=\d)[.,:/\u2010-\u2015-]\d)[\W_]")
_BLOCK = re.compile(r"\n\s*\n|\n(?=\s*(?:[-*+|#]|\d+[.)])\s)")
_MIN_PART_FOUND = 0.5
_CONTROL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100


class PDFEvidenceUnavailable(ValueError):
    """The original page cannot be safely highlighted."""


def _bare(word: str) -> str:
    """The letters and numbers of a word, which are the same on the page and in the stored text."""
    return _NOT_COMPARED.sub("", unicodedata.normalize("NFKC", word))


def _parts(text: str, start: int, end: int) -> list[str]:
    """The paragraphs, list items and table rows of a passage, without the lines ingestion added."""
    pieces, cursor = [], start
    for gap in sorted((*_ADDED_HEADER.finditer(text), *_PAGE_BREAK.finditer(text)), key=re.Match.start):
        if gap.end() > cursor and gap.start() < end:
            pieces.append(text[cursor:max(cursor, gap.start())])
            cursor = max(cursor, gap.end())
    if cursor < end:
        pieces.append(text[cursor:end])
    return [block for piece in pieces for block in _BLOCK.split(piece)]


def _find_words(needle: str, words: list, values: list[str]) -> list[list]:
    """Every run of whole words on a page that reads exactly like the needle. Two are enough to know it is not the only one."""
    joined = "".join(values)
    starts, ends, offset = {}, {}, 0
    for i, value in enumerate(values):
        starts[offset] = i
        offset += len(value)
        ends[offset] = i
    found: list[list] = []
    at = joined.find(needle)
    while at >= 0 and len(found) < 2:
        first, last = starts.get(at), ends.get(at + len(needle))
        if first is not None and last is not None:
            found.append(words[first:last + 1])
        at = joined.find(needle, at + 1)
    return found


def render_pdf_evidence(content: bytes, text: str, start: int, end: int) -> dict:
    if not (0 <= start < end <= len(text)) or end - start > 4000:
        raise PDFEvidenceUnavailable("Citation range is invalid or too large")
    if len(content) > MAX_PDF_BYTES or not content.startswith(b"%PDF-"):
        raise PDFEvidenceUnavailable("Original PDF exceeds the supported limits")
    if not shutil.which("pdftotext") or not shutil.which("pdftoppm"):
        raise PDFEvidenceUnavailable("Local PDF renderer is unavailable")
    try:
        from PIL import Image, ImageDraw
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted or not 0 < len(reader.pages) <= MAX_PAGES:
            raise PDFEvidenceUnavailable("Encrypted or oversized PDF is unsupported")
        # Words are compared without the spaces between them, because a word split over two lines has one too many.
        needles = list(dict.fromkeys(filter(None, ("".join(map(_bare, part.split())) for part in _parts(text, start, end)))))
        if not needles:
            raise PDFEvidenceUnavailable("Citation contains no text")
        with tempfile.TemporaryDirectory(prefix="jr-pdf-evidence-") as directory:
            source = Path(directory) / "source.pdf"
            source.write_bytes(content)
            bbox = Path(directory) / "words.html"
            subprocess.run(["pdftotext", "-bbox", str(source), str(bbox)],
                           check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if bbox.stat().st_size > 16 * 1024 * 1024:
                raise PDFEvidenceUnavailable("PDF text exceeds the supported limits")
            # Some fonts give control characters, which XML does not allow.
            root = ET.fromstring(_CONTROL.sub(b"", bbox.read_bytes()))
            pages = []
            for page in root.iter("{http://www.w3.org/1999/xhtml}page"):
                read = ((word, _bare("".join("".join(word.itertext()).split()))) for word in page.iter("{http://www.w3.org/1999/xhtml}word"))
                pages.append((page, [(word, value) for word, value in read if value]))
            marked: dict[int, list] = {}
            for needle in needles:
                matches = []
                for number, (_, read) in enumerate(pages):
                    matches += [(number, found) for found in _find_words(needle, [w for w, _ in read], [v for _, v in read])]
                    if len(matches) > 1:
                        break
                if len(matches) == 1:
                    marked.setdefault(matches[0][0], []).append((len(needle), matches[0][1]))
            # A row such as "Total 0" may stand on many pages. The rest of its passage can still show where it is.
            best = max(marked, key=lambda number: sum(size for size, _ in marked[number]), default=None)
            if best is None or sum(size for size, _ in marked[best]) < _MIN_PART_FOUND * sum(map(len, needles)):
                raise PDFEvidenceUnavailable("Citation has no unique exact whole-word match in the original PDF")
            page_number, page = best + 1, pages[best][0]
            words = [word for _, found in marked[best] for word in found]
            width, height = float(page.attrib["width"]), float(page.attrib["height"])
            if not all(math.isfinite(v) and 0 < v <= 20000 for v in (width, height)):
                raise PDFEvidenceUnavailable("PDF page dimensions are unsupported")
            output = Path(directory) / "page"
            subprocess.run(["pdftoppm", "-f", str(page_number), "-l", str(page_number),
                            "-singlefile", "-scale-to", "1600", "-png", str(source), str(output)],
                           check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            image = Image.open(output.with_suffix(".png")).convert("RGBA")
            overlay = Image.new("RGBA", image.size)
            draw = ImageDraw.Draw(overlay)
            for word in words:
                x1, y1, x2, y2 = [float(word.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax")]
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise PDFEvidenceUnavailable("PDF word coordinates are invalid")
                draw.rectangle((x1 * image.width / width, y1 * image.height / height,
                                x2 * image.width / width, y2 * image.height / height), fill=(255, 220, 0, 90))
            buffer = io.BytesIO()
            Image.alpha_composite(image, overlay).convert("RGB").save(buffer, format="PNG")
            return {"page_number": page_number, "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii")}
    except PDFEvidenceUnavailable:
        raise
    except Exception as exc:
        raise PDFEvidenceUnavailable("Original PDF page rendering is unavailable") from exc
