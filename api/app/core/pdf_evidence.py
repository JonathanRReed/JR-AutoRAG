"""Exact, local original-PDF evidence. No OCR or fuzzy coordinate guesses."""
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

_HYPHEN_AFTER_LETTER = re.compile(r"(?<=[^\W\d_])[-\u2010\u00ad]")
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100


class PDFEvidenceUnavailable(ValueError):
    """The original page cannot be safely highlighted."""


def _bare(word: str) -> str:
    """A word without what the stored text may have changed: hyphens at line ends and letters drawn as one sign."""
    return _HYPHEN_AFTER_LETTER.sub("", unicodedata.normalize("NFKC", word))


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
        selection = text[start:end]
        # Enrichment adds context before a separator. Only the original
        # whole-word body can be localized, never the generated header.
        if selection.startswith("Document: ") and "\n---\n" in selection:
            selection = selection.split("\n---\n", 1)[1]
        # Words are compared without the spaces between them, because a word split over two lines has one too many.
        needle = "".join(map(_bare, selection.split()))
        if not needle:
            raise PDFEvidenceUnavailable("Citation contains no text")
        with tempfile.TemporaryDirectory(prefix="jr-pdf-evidence-") as directory:
            source = Path(directory) / "source.pdf"
            source.write_bytes(content)
            bbox = Path(directory) / "words.html"
            subprocess.run(["pdftotext", "-bbox", str(source), str(bbox)],
                           check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if bbox.stat().st_size > 16 * 1024 * 1024:
                raise PDFEvidenceUnavailable("PDF text exceeds the supported limits")
            root = ET.parse(bbox).getroot()
            matches = []
            for page_number, page in enumerate(root.iter("{http://www.w3.org/1999/xhtml}page"), 1):
                read = ((word, _bare("".join("".join(word.itertext()).split()))) for word in page.iter("{http://www.w3.org/1999/xhtml}word"))
                words, values = [], []
                for word, value in read:
                    if value:
                        words.append(word)
                        values.append(value)
                joined = "".join(values)
                offsets = []
                offset = 0
                for value in values:
                    offsets.append((offset, offset + len(value)))
                    offset += len(value)
                starts = {a: i for i, (a, _) in enumerate(offsets)}
                ends = {b: i for i, (_, b) in enumerate(offsets)}
                for match in re.finditer("(?=" + re.escape(needle) + ")", joined):
                    first = starts.get(match.start())
                    last = ends.get(match.start() + len(needle))
                    if first is not None and last is not None:
                        matches.append((page_number, page, words[first:last + 1]))
                        if len(matches) > 1:
                            raise PDFEvidenceUnavailable("Citation has no unique exact whole-word match in the original PDF")
            if len(matches) != 1:
                raise PDFEvidenceUnavailable("Citation has no unique exact whole-word match in the original PDF")
            page_number, page, words = matches[0]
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
