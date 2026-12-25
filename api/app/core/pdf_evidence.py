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
from collections.abc import Iterator
from pathlib import Path

# The lines ingestion puts above each passage. They are not on the page.
_ADDED_HEADER = re.compile(r"^Document: [^\n]*\n(?:(?!Document: |---\n).*\n)*?---\n|^\[Document: [^\n]*\]\n", re.MULTILINE)
_PAGE_BREAK = re.compile(r"\[PAGE_BREAK\]|\f")
# Markdown, table lines, bullets and punctuation can differ between a page and its stored text. Hyphens are
# compared on their own. A point, comma or dash inside a number stays, and so does a sign in front of one, so
# neither 1.5 nor -15 is taken for 15. Signs that compare stay too: "x != 10" does not say "x = 10".
_HYPHENS = "-\u2010\u00ad"
_NOT_COMPARED = re.compile(r"(?!(?<=\d)[.,:/\u2010-\u2015-]\d|(?<![\w.])[+\u2010-\u2015\u2212-]?\.?\d|!=|(?<=[!<>])=|[<>\u2264\u2265\u2260]=?(?:\d|$))[\W_]")
_HYPHEN_IN_WORD = re.compile(rf"(?<=[^\W\d_])[{_HYPHENS}]+(?=\w)|(?<=\d)[{_HYPHENS}]+(?=[^\W\d_])")
_BLOCK = re.compile(r"\n\s*\n|\n(?=\s*(?:[-*+|#]|\d+[.)])\s)")
_MIN_PART_FOUND = 0.5
_CONTROL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PAGES = 100
MAX_TRIES = 20_000


class PDFEvidenceUnavailable(ValueError):
    """The original page cannot be safely highlighted."""


class _Line:
    """Words as one run of letters and numbers, with the places where words end and where hyphens stand."""

    def __init__(self, words: list[str]) -> None:
        self.borders: set[int] = set()
        self.hyphens: set[int] = set()
        self.open_ends: set[int] = set()
        self.places: list[tuple[int, int]] = []
        letters, at = [], 0
        for word in words:
            word = unicodedata.normalize("NFKC", word)
            begins = at
            for piece in _HYPHEN_IN_WORD.split(word):
                bare = _NOT_COMPARED.sub("", piece)
                if at > begins and bare:
                    self.hyphens.add(at)
                letters.append(bare)
                at += len(bare)
            self.places.append((begins, at))
            if at > begins:
                self.borders.add(at)
                if word[-1] in _HYPHENS:
                    self.open_ends.add(at)
        self.letters = "".join(letters)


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


def _find_words(quote: _Line, page: _Line, tries: Iterator[int]) -> list[tuple[int, int]]:
    """Every place on a page with the same words as the quote. Two are enough to know it is not the only one.

    A word that the page splits with a hyphen at the end of a line may be whole in the quote. Some pages also
    print gaps inside words ("walkin g"). In a long quote a few of these cannot point to another place.
    """
    found: list[tuple[int, int]] = []
    size = len(quote.letters)
    allowed = size // 20 if size >= 40 else 0
    at = page.letters.find(quote.letters)
    while at >= 0 and len(found) < 2:
        if next(tries, None) is None:
            raise PDFEvidenceUnavailable("Citation is too much like the rest of the PDF")
        end = at + size
        if (at == 0 or at in page.borders) and end in page.borders and allowed >= sum(
            (place in ours) != (place + at in theirs) and place + at not in page.open_ends
            for ours, theirs in ((quote.borders, page.borders), (quote.hyphens, page.hyphens))
            for place in range(1, size)
        ):
            found.append((at, end))
        at = page.letters.find(quote.letters, at + 1)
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
        parts = [part.split() for part in _parts(text, start, end)]
        whole = _Line([word for part in parts for word in part])
        quotes = [line for part in parts if (line := _Line(part)).letters]
        if not quotes:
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
                words = list(page.iter("{http://www.w3.org/1999/xhtml}word"))
                pages.append((page, words, _Line(["".join("".join(word.itertext()).split()) for word in words])))
            tries = iter(range(MAX_TRIES))
            marked: dict[int, list[tuple[int, int]]] = {}
            # Two rows that each stand on many pages may stand together on only one, so the whole passage goes first.
            for quote in [whole, *{quote.letters: quote for quote in quotes}.values()]:
                matches = []
                for number, (_, _, line) in enumerate(pages):
                    matches += [(number, place) for place in _find_words(quote, line, tries)]
                    if len(matches) > 1:
                        break
                if len(matches) == 1:
                    marked.setdefault(matches[0][0], []).append(matches[0][1])
                    if quote is whole:
                        break
            # A row such as "Total 0" may stand on many pages. The rest of its passage can still show where it is.
            def size_on(number: int) -> int:
                return sum(end - start for start, end in marked[number])

            best = max(marked, key=size_on, default=None)
            if best is None or size_on(best) < _MIN_PART_FOUND * sum(len(quote.letters) for quote in quotes):
                raise PDFEvidenceUnavailable("Citation has no unique exact whole-word match in the original PDF")
            page_number, (page, words, line) = best + 1, pages[best]
            words = [word for word, (begin, finish) in zip(words, line.places, strict=True)
                     if finish > begin and any(start <= begin and finish <= end for start, end in marked[best])]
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
