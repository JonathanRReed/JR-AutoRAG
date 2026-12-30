"""Files whose pages are pictures, and a stand-in for Tesseract that reads them.

The picture of a page holds its words as black and white squares. So every test runs where Tesseract is missing,
and what the reader sees is known to the letter.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from test_pdf_pages import typed_page

ACROSS, DOWN = 170, 220  # Squares on a page of 8.5 by 11 inches.
_READER = """#!{python} -I
import json, os, sys, time
if "--list-langs" in sys.argv:
    sys.exit(print("List of available languages (2):\\neng\\nosd"))
data = sys.stdin.buffer.read()
head, picture = data.split(b"\\n", 1)
width, height = map(int, head.split()[1:3])
with open({log!r}, "a") as log:
    log.write("x")
def bits():
    for down in range({down}):
        for across in range({across}):
            yield picture[(2 * down + 1) * height // (2 * {down}) * width + (2 * across + 1) * width // (2 * {across})] < 128
found = bits()
def number():
    return sum(next(found) << place for place in range(8))
print("level\\tpage_num\\tblock_num\\tpar_num\\tline_num\\tword_num\\tleft\\ttop\\twidth\\theight\\tconf\\ttext")
if number() != 74 or number() != 82:
    for word in range(30):
        print(5, 1, 1, 1, word // 10, word, 10, 10, 10, 10, 12, "~#", sep="\\t")
    sys.exit()
page = json.loads(bytes(number() for _ in range(number() + 256 * number())))
time.sleep(page["seconds"])
for line, text in enumerate(page["text"].split("\\n")):
    sure = page["sure"][min(line, len(page["sure"]) - 1)]
    for word, one in enumerate(text.split()):
        print(5, 1, 1, 1, line, word, width // 10 * (1 + word % 8), height // 100 * (line + 10), width // 10, height // 100, sure, one, sep="\\t")
"""


@pytest.fixture
def reader(tmp_path, monkeypatch):
    """The stand-in, in place of any other Tesseract. ``reader()`` says how often it was asked to read a page."""
    place, log = tmp_path / "programs", tmp_path / "pages read"
    place.mkdir()
    log.touch()
    program = place / "tesseract"
    program.write_text(_READER.format(python=sys.executable, log=str(log), down=DOWN, across=ACROSS))
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{place}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("JR_SCAN_LANGUAGES", raising=False)
    return lambda: log.stat().st_size


def picture(text: str, *sure: int, seconds: float = 0) -> Image.Image:
    """``sure``: how certain the reader is of each line, the last one also of those behind it."""
    said = json.dumps({"text": text, "sure": sure or [96], "seconds": seconds}).encode()
    data = b"JR" + len(said).to_bytes(2, "little") + said
    assert len(data) * 8 <= ACROSS * DOWN
    squares = [0 if byte >> place & 1 else 255 for byte in data for place in range(8)]
    image = Image.new("L", (ACROSS, DOWN), 255)
    image.putdata(squares + [255] * (ACROSS * DOWN - len(squares)))
    return image.resize((4 * ACROSS, 4 * DOWN), Image.Resampling.NEAREST)


def scanned(*pages: str | Image.Image | tuple[str, str | Image.Image | None]) -> bytes:
    """Each page is a picture, or typed text below a picture or with none."""
    writer = PdfWriter()
    for page in pages:
        typed, above = page if isinstance(page, tuple) else ("", page)
        if above is None:
            typed_page(writer, typed)
            continue
        buffer = io.BytesIO()
        (picture(above) if isinstance(above, str) else above).save(buffer, format="PDF", resolution=4 * ACROSS / 8.5)
        writer.append(io.BytesIO(buffer.getvalue()))
        if typed:
            below = PdfWriter()
            typed_page(below, typed)
            text = io.BytesIO()
            below.write(text)
            writer.pages[-1].merge_page(PdfReader(text).pages[0], over=False)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def write_scan(path: Path, text: str, lines: int = 25) -> None:
    """A text as a scan of so many lines on a page."""
    rows = text.split("\n")
    path.write_bytes(scanned(*("\n".join(rows[at:at + lines]) for at in range(0, len(rows), lines))))
