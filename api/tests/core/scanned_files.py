"""Files whose pages are pictures, and stand-ins for the programs that read them.

The picture of a page holds its words as black and white squares. So every test runs where those are missing,
and what the reader sees is known to the letter.
"""
from __future__ import annotations

import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfReader, PdfWriter
from test_pdf_pages import typed_page

from app.shelves import scanning

ACROSS, DOWN = 170, 220  # Squares on a page of 8.5 by 11 inches.
_READER = """#!{python} -I
import json, sys, time
CAREFUL = {careful}
if "--list-langs" in sys.argv:
    sys.exit(print("List of available languages (3):\\ndeu\\neng\\nosd"))
if CAREFUL:
    import pypdfium2
    page = pypdfium2.PdfDocument(sys.argv[-1])[int(sys.argv[sys.argv.index("--pages") + 1]) - 1]
    drawn = page.render(scale=200 / 72, grayscale=True).to_numpy()
    height, width = drawn.shape[:2]
    picture = drawn.tobytes()
else:
    head, picture = sys.stdin.buffer.read().split(b"\\n", 1)
    width, height = map(int, head.split()[1:3])
empty = min(picture) > 127
if not empty:  # An empty page only shows whether the program works.
    with open({log!r}, "a") as log:
        log.write("x")
def bits():
    for down in range({down}):
        for across in range({across}):
            yield picture[(2 * down + 1) * height // (2 * {down}) * width + (2 * across + 1) * width // (2 * {across})] < 128
found = bits()
def number():
    return sum(next(found) << place for place in range(8))
known = number() == 74 and number() == 82
page = json.loads(bytes(number() for _ in range(number() + 256 * number()))) if known else dict(text="" if empty else "~# " * 30, sure=[12], seconds=0, careful=None, deu=None)
time.sleep(page["seconds"])
text = page["text"]
if CAREFUL and page["careful"] is not None:
    text, page["sure"] = page["careful"], [96]
if not CAREFUL and page["deu"] is not None and "deu" in sys.argv[sys.argv.index("-l") + 1]:
    text = page["deu"]
if text == "broken":
    sys.exit(1)
if not CAREFUL:
    print("level\\tpage_num\\tblock_num\\tpar_num\\tline_num\\tword_num\\tleft\\ttop\\twidth\\theight\\tconf\\ttext")
lines = []
for line, words in enumerate(text.split("\\n")):
    sure = page["sure"][min(line, len(page["sure"]) - 1)]
    lines.append(dict(bbox=[0.1 * width, 0.01 * height * (line + 10), 0.9 * width, 0.01 * height * (line + 11)],
                      words=[dict(text=word, confidence=sure / 100) for word in words.split()]))
    for word, one in enumerate(words.split() if not CAREFUL else ()):
        print(5, 1, 1, 1, line, word, width // 10 * (1 + word % 8), height // 100 * (line + 10), width // 10, height // 100, sure, one, sep="\\t")
if CAREFUL:
    print(json.dumps(dict(page=1, width=width, height=height, lines=lines)))
"""


def _program(place: Path, log: Path, *, careful: bool) -> Callable[[], int]:
    log.touch()
    place.write_text(_READER.format(python=sys.executable, log=str(log), down=DOWN, across=ACROSS, careful=careful))
    place.chmod(0o755)
    return lambda: log.stat().st_size


@pytest.fixture
def reader(tmp_path, monkeypatch):
    """The stand-in, in place of any other Tesseract, and no darkline. ``reader()`` says how often it was asked to read a page."""
    (tmp_path / "programs").mkdir()
    monkeypatch.setenv("PATH", f"{tmp_path / 'programs'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("JR_SCAN_LANGUAGES", raising=False)
    monkeypatch.setattr(scanning, "scan_reader_installed", lambda: False)
    return _program(tmp_path / "programs" / "tesseract", tmp_path / "pages read", careful=False)


@pytest.fixture
def darkline(tmp_path, reader, monkeypatch):
    """A stand-in for darkline beside it."""
    monkeypatch.setattr(scanning, "scan_reader_installed", lambda: True)
    monkeypatch.setattr(scanning, "careful_tools", lambda: [str(tmp_path / "programs" / "darkline"), "models"])
    return _program(tmp_path / "programs" / "darkline", tmp_path / "pages read carefully", careful=True)


def broken(tmp_path: Path, name: str, *, on_empty_pages: bool = True) -> Callable[[], None]:
    """Let a program fail, on every page or only on those that hold something. Gives what repairs it."""
    place = tmp_path / "programs" / name
    good = place.read_text()
    place.write_text(good.replace("def bits():", "if not empty or not empty_works:\n    sys.exit(1)\ndef bits():").replace(
        "import json, sys, time\n", f"import json, sys, time\nempty_works = {not on_empty_pages}\n"))
    return lambda: place.write_text(good) and None


def picture(text: str, *sure: int, seconds: float = 0, careful: str | None = None, deu: str | None = None) -> Image.Image:
    """``sure``: how certain the reader is of each line, the last one also of those behind it. ``careful``: what darkline sees instead,
    and is sure of. ``deu``: what Tesseract sees in German."""
    said = json.dumps({"text": text, "sure": sure or [96], "seconds": seconds, "careful": careful, "deu": deu}).encode()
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
