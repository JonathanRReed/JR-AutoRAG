"""A PDF is read page by page, and pages that were not read are named."""

import io
import os
import shutil
import stat
import sys
import time
import types
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    IndirectObject,
    NameObject,
    NullObject,
    NumberObject,
    StreamObject,
)

from app.core import ocr
from app.core.ingest import IngestPipeline
from app.core.pdf_pages import (
    LARGE_PICTURE_PIXELS,
    PdfPage,
    is_garbled,
    is_unread,
    look_at_pages,
    needs_ocr,
    page_ranges,
    read_pdf_pages,
    reading_confidence,
    reading_report,
    reading_warnings,
    tidy_text_layers,
)
from app.schemas.config import AppConfig, OCRSettings, ProviderConfig

COVER = "Annual report of the harbour office. " * 20  # about 600 letters, enough to look like a full read
needs_tesseract = pytest.mark.skipif(
    not (shutil.which("tesseract") and shutil.which("pdftoppm")), reason="tesseract and poppler are not installed"
)


def typed_page(writer: PdfWriter, text: str) -> None:
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    lines = [text[start:start + 80] for start in range(0, len(text), 80)]
    stream.set_data(("BT /F1 11 Tf 14 TL 60 720 Td " + " ".join(f"({line}) Tj T*" for line in lines) + " ET").encode())
    page[NameObject("/Contents")] = writer._add_object(stream)


def scanned_page(writer: PdfWriter, text: str) -> None:
    image = Image.new("L", (1240, 1754), 255)
    ImageDraw.Draw(image).multiline_text((120, 200), text, fill=0, font=ImageFont.load_default(size=40), spacing=20)
    buffer = io.BytesIO()
    image.save(buffer, format="PDF", resolution=150)
    writer.append(io.BytesIO(buffer.getvalue()))


def pdf(*pages: tuple[str, str]) -> bytes:
    writer = PdfWriter()
    for kind, text in pages:
        if kind == "typed":
            typed_page(writer, text)
        elif kind == "scan":
            scanned_page(writer, text)
        else:
            writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def read(content: bytes, policy: str = "auto") -> tuple[str, dict[str, str]]:
    return IngestPipeline(Mock(), Mock())._extract_text_with_metadata(content, {"filename": "file.pdf", "ocr_policy": policy})


@needs_tesseract
def test_scans_behind_a_typed_cover_are_read():
    text, meta = read(pdf(("typed", COVER), ("scan", "The mooring fee is 340 euros"), ("blank", ""), ("scan", "Refunds need a receipt")))
    assert "harbour office" in text
    assert "mooring fee is 340 euros" in text
    assert "Refunds need a receipt" in text
    assert (meta["pages_total"], meta["pages_ocr"], meta["pages_blank"]) == ("4", "2, 4", "3")
    assert "pages_unread" not in meta
    assert meta["ocr_used"] == "true"


@pytest.mark.parametrize("policy", ["off", "auto"])
def test_scans_that_nothing_can_read_are_named_and_lower_the_confidence(policy, monkeypatch):
    for provider in (ocr.TesseractOCRProvider, ocr.VisionModelOCRProvider):
        monkeypatch.setattr(provider, "available", lambda self: False)
    scans = [("scan", "The mooring fee is 340 euros")] * 4
    text, meta = read(pdf(("typed", COVER), *scans), policy)
    assert "harbour office" in text
    assert meta["pages_unread"] == "2-5"
    assert float(meta["extraction_confidence"]) == pytest.approx(0.95 / 5, abs=0.001)
    assert reading_warnings(meta) == ["Pages 2-5 of 5 could not be fully read, so answers may miss what is on them."]


def test_a_typed_file_keeps_its_text_and_never_starts_ocr(monkeypatch):
    monkeypatch.setattr(ocr, "_render_page", Mock(side_effect=AssertionError("rendered a typed page")))
    content = pdf(("typed", COVER), ("typed", "Chapter 2"), ("typed", "12 40 88 1,204 77.5 " * 12), ("blank", ""))
    text, meta = read(content)
    assert text == "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)
    assert meta["extraction_method"] == "native_text"
    assert meta["pages_blank"] == "4"
    assert float(meta["extraction_confidence"]) == 0.95


def test_only_pictures_the_page_draws_count():
    writer = PdfWriter(clone_from=io.BytesIO(pdf(("scan", "Words"), ("blank", ""))))
    # Many programs list every picture of the file on each page.
    writer.pages[1][NameObject("/Resources")] = writer.pages[0]["/Resources"]
    buffer = io.BytesIO()
    writer.write(buffer)
    scan, blank = look_at_pages(PdfReader(io.BytesIO(buffer.getvalue())))
    assert scan.picture_pixels == 1240 * 1754
    assert blank.picture_pixels == 0


def test_one_broken_page_does_not_lose_the_others():
    good, bad = Mock(), Mock()
    good.extract_text.return_value = COVER
    bad.extract_text.side_effect = KeyError("/Font")
    pages = look_at_pages(Mock(pages=[good, bad, good]))
    assert [page.text for page in pages] == [COVER, "", COVER]
    assert [needs_ocr(page, threshold=0.65, min_characters=80) for page in pages] == [False, True, False]


def settle(page: PdfPage, text: str, confidence: float) -> PdfPage:
    ocr.OCRRouter(Mock(dual_merge_strategy="highest_confidence", min_characters=80))._settle(
        page, [ocr.OCRPage(text, confidence, "dedicated_ocr", "tesseract")]
    )
    return page


def test_typed_text_is_given_up_only_for_clearly_more():
    typed = "Total due 1,204.50 on 3 March"
    assert settle(PdfPage(1, typed), "Total due 1,2O4.5O on 3 Marcn", 0.9).text == typed
    assert settle(PdfPage(1, typed), "smudge " * 40, 0.3).text == typed
    assert settle(PdfPage(1, "Scanned with an app"), "The whole letter. " * 20, 0.8).state == "ocr"


def test_a_page_that_renders_as_a_dot_is_unread(monkeypatch):
    from pathlib import Path

    def render_dot(cmd, **kwargs):
        Image.new("L", (1, 1)).save(Path(f"{cmd[-1]}.png"), format="PNG")
        return Mock(returncode=0)

    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/usr/bin/pdftoppm" if name == "pdftoppm" else None)
    monkeypatch.setattr(ocr.subprocess, "run", render_dot)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    _, meta = read(pdf(("scan", "The mooring fee is 340 euros")))
    assert meta["pages_unread"] == "1"


def test_a_photo_without_words_is_not_called_unread():
    assert settle(PdfPage(1), "", 0.0).state == "picture"
    assert settle(PdfPage(1), "i | ~ rn", 0.2).state == "picture"


def test_a_reader_that_is_away_is_not_asked_again(monkeypatch):
    calls = []

    def away(self, image):
        calls.append(1)
        raise ocr.OCRUnavailable("no server")

    monkeypatch.setattr(ocr, "_render_page", lambda source, number, timeout=None: Mock())
    monkeypatch.setattr(ocr.VisionModelOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(ocr.VisionModelOCRProvider, "read_page", away)
    here = ProviderConfig(name="Ollama", base_url="http://127.0.0.1:11434")
    router = ocr.OCRRouter(ocr.OCRSettings(policy="vision_model"), provider_config=here)
    pages = router.read(b"%PDF", [PdfPage(n, picture_pixels=2_000_000) for n in range(1, 6)])
    assert len(calls) == 1
    assert {page.state for page in pages} == {"unread"}


def test_symbols_without_a_character_map_are_not_text():
    assert is_garbled("\ue001\ue002\ue003 \ue004")
    assert is_garbled("(cid:12)(cid:7)(cid:44)")
    assert not is_garbled("Übergrößenträger — 12 € \ufffd")
    assert not is_garbled("")


def test_page_ranges():
    assert page_ranges([2, 3, 4, 9, 11, 12]) == "2-4, 9, 11-12"
    assert page_ranges([]) == ""


def test_the_preview_of_a_half_read_file_does_not_claim_full_confidence(monkeypatch, tmp_path):
    from app.core.document_parser import build_preview_from_document_metadata
    from app.core.documents import DocumentStore

    store = DocumentStore(tmp_path / "documents.db")
    try:
        pipeline = IngestPipeline(store, Mock())
        pipeline._parser_router._prefer_docling = False
        result = pipeline.ingest_file("report.pdf", pdf(("typed", COVER), ("scan", "The fee")), {"ocr_policy": "off"}, sync=True)
        doc = store.get(result.document_id)
        assert float(doc.metadata["parser_confidence"]) < 0.5
        preview = build_preview_from_document_metadata(doc.metadata, doc.text)
        assert preview["warnings"] == ["Page 2 of 2 could not be fully read, so answers may miss what is on it."]
    finally:
        store.close()


def _nested_forms_pdf(levels: int, width: int) -> bytes:
    """Build a small PDF with nested Form XObjects (width children per level)."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    child_refs = []
    for _ in range(levels):
        current_refs = []
        if child_refs:
            resources = DictionaryObject({
                NameObject("/XObject"): DictionaryObject(
                    {NameObject(f"/F{i}"): ref for i, ref in enumerate(child_refs)}
                )
            })
            body = " ".join(f"/F{i} Do" for i in range(len(child_refs))).encode()
        else:
            resources = DictionaryObject()
            body = b"0 0 10 10 re S"
        for _ in range(width):
            form = DecodedStreamObject()
            form[NameObject("/Type")] = NameObject("/XObject")
            form[NameObject("/Subtype")] = NameObject("/Form")
            form[NameObject("/Resources")] = resources
            form.set_data(body)
            current_refs.append(writer._add_object(form))
        child_refs = current_refs

    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject(
            {NameObject(f"/F{i}"): ref for i, ref in enumerate(child_refs)}
        )
    })
    stream = DecodedStreamObject()
    stream.set_data(" ".join(f"/F{i} Do" for i in range(len(child_refs))).encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_nested_forms_stop_quickly_and_count_as_picture():
    # 4 levels x 20 children = 80 distinct forms (160,000 paths without deduplication/cap).
    content = _nested_forms_pdf(levels=4, width=20)
    import time

    started = time.monotonic()
    pages = look_at_pages(PdfReader(io.BytesIO(content)))
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert pages[0].picture_pixels >= LARGE_PICTURE_PIXELS


def test_shared_form_is_visited_once():
    """A form drawn many times on one page is visited only once."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    img = DecodedStreamObject()
    img[NameObject("/Type")] = NameObject("/XObject")
    img[NameObject("/Subtype")] = NameObject("/Image")
    img[NameObject("/Width")] = NumberObject(50)
    img[NameObject("/Height")] = NumberObject(40)
    img.set_data(b"\x00" * 10)
    img_ref = writer._add_object(img)

    leaf = DecodedStreamObject()
    leaf[NameObject("/Type")] = NameObject("/XObject")
    leaf[NameObject("/Subtype")] = NameObject("/Form")
    leaf[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): img_ref})
    })
    leaf.set_data(b"/Im0 Do")
    leaf_ref = writer._add_object(leaf)

    parents = []
    for _ in range(5):
        parent = DecodedStreamObject()
        parent[NameObject("/Type")] = NameObject("/XObject")
        parent[NameObject("/Subtype")] = NameObject("/Form")
        parent[NameObject("/Resources")] = DictionaryObject({
            NameObject("/XObject"): DictionaryObject({NameObject("/L"): leaf_ref})
        })
        parent.set_data(b"/L Do")
        parents.append(writer._add_object(parent))

    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({NameObject(f"/P{i}"): ref for i, ref in enumerate(parents)})
    })
    stream = DecodedStreamObject()
    stream.set_data(" ".join(f"/P{i} Do" for i in range(len(parents))).encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    pages = look_at_pages(PdfReader(io.BytesIO(buf.getvalue())))
    # Leaf is visited once, so its 50x40 image is counted once, not five times.
    assert pages[0].picture_pixels == 50 * 40


def test_typed_page_with_few_words_and_small_logo_keeps_its_text(monkeypatch):
    # Direct rule check: few words + small picture + little drawing -> no OCR.
    titled_with_logo = PdfPage(1, "Chapter 2: Harbour Fees", picture_pixels=10_000, drawn=False)
    assert not needs_ocr(titled_with_logo, threshold=0.65, min_characters=80)

    # No text + small picture -> still looked at.
    no_text_with_stamp = PdfPage(1, "", picture_pixels=10_000, drawn=False)
    assert needs_ocr(no_text_with_stamp, threshold=0.65, min_characters=80)

    # End-to-end with a real PDF: short typed title + 60x60 logo keeps its text and never runs OCR.
    writer = PdfWriter()
    typed_page(writer, "Chapter 2")
    logo = DecodedStreamObject()
    logo[NameObject("/Type")] = NameObject("/XObject")
    logo[NameObject("/Subtype")] = NameObject("/Image")
    logo[NameObject("/Width")] = NumberObject(60)
    logo[NameObject("/Height")] = NumberObject(60)
    logo.set_data(b"\x00" * 10)
    logo_ref = writer._add_object(logo)
    writer.pages[0][NameObject("/Resources")][NameObject("/XObject")] = DictionaryObject({NameObject("/Logo"): logo_ref})
    contents = writer.pages[0].get_contents()
    new_stream = DecodedStreamObject()
    new_stream.set_data(contents.get_data() + b" /Logo Do")
    writer.pages[0][NameObject("/Contents")] = writer._add_object(new_stream)
    buf = io.BytesIO()
    writer.write(buf)

    monkeypatch.setattr(ocr, "_render_page", Mock(side_effect=AssertionError("rendered a typed page with small logo")))
    text, meta = read(buf.getvalue(), policy="off")
    assert "Chapter 2" in text
    assert "pages_unread" not in meta


def test_inline_pictures_count_as_pictures():
    writer = PdfWriter()
    # Page 1: small inline image, no text -> picture_pixels == 200 * 100 and needs_ocr is True.
    p1 = writer.add_blank_page(width=612, height=792)
    s1 = DecodedStreamObject()
    s1.set_data(b"q 200 0 0 100 0 0 cm BI /W 200 /H 100 /CS /G /BPC 8 ID " + (b"\x80" * 50) + b" EI Q")
    p1[NameObject("/Contents")] = writer._add_object(s1)

    # Page 2: large inline image -> >= LARGE_PICTURE_PIXELS.
    p2 = writer.add_blank_page(width=612, height=792)
    s2 = DecodedStreamObject()
    s2.set_data(b"BI /Width 1000 /Height 1000 /CS /G /BPC 8 ID " + (b"\x00" * 20) + b" EI")
    p2[NameObject("/Contents")] = writer._add_object(s2)

    # Page 3: typed text literally containing "BI ... ID ... EI" -> NOT a picture.
    typed_page(writer, "Reference BI /W 500 /H 500 ID text EI inside prose")

    buf = io.BytesIO()
    writer.write(buf)
    pages = look_at_pages(PdfReader(io.BytesIO(buf.getvalue())))
    assert pages[0].picture_pixels == 20_000
    assert needs_ocr(pages[0], threshold=0.65, min_characters=80)
    assert pages[1].picture_pixels == 1_000_000
    assert pages[2].picture_pixels == 0


def test_control_characters_count_as_garbled():
    assert is_garbled("\x01\x02\x03\x04 \x05\x06")
    assert is_garbled("\x00\x00\x00\x00")
    assert is_garbled("\x1c\x1d\x1e\x1f")
    assert is_garbled("A\x01B\x02C\x03")
    assert not is_garbled("Normal text\twith\nlines\r\n\f")


def test_password_protected_pdf_cannot_be_opened_and_gives_warning():
    writer = PdfWriter()
    typed_page(writer, COVER)
    writer.encrypt("secret-password")
    buf = io.BytesIO()
    writer.write(buf)
    assert read_pdf_pages(PdfReader, buf.getvalue()) == []
    assert reading_warnings({"extraction_method": "pdf_failed", "pages_total": "0"}) == [
        "This PDF could not be read. It may be damaged or protected with a password."
    ]


@needs_tesseract
def test_huge_page_render_is_size_capped():
    writer = PdfWriter()
    writer.add_blank_page(width=14400, height=14400)
    buf = io.BytesIO()
    writer.write(buf)
    image = ocr._render_page(buf.getvalue(), 1)
    try:
        assert max(image.size) <= ocr.MAX_RENDER_PIXELS
    finally:
        image.close()


def test_render_timeout_kills_child_cleans_temp_files_and_marks_only_that_page_unread(tmp_path, monkeypatch):
    work_tmp = tmp_path / "scratch"
    work_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(work_tmp))
    pid_file = tmp_path / "hung.pid"
    good_png = tmp_path / "good.png"
    Image.new("L", (200, 200), 255).save(good_png, format="PNG")

    fake_pdftoppm = tmp_path / "pdftoppm"
    fake_pdftoppm.write_text(
        "#!/bin/sh\n"
        'page=""\n'
        'prev=""\n'
        'for arg in "$@"; do\n'
        '  if [ "$prev" = "-f" ]; then page="$arg"; fi\n'
        '  prev="$arg"\n'
        '  last="$arg"\n'
        "done\n"
        'if [ "$page" = "1" ]; then\n'
        f'  echo $$ > "{pid_file}"\n'
        '  echo partial > "${last}.png"\n'
        "  exec sleep 30\n"
        "fi\n"
        f'cp "{good_png}" "${{last}}.png"\n',
        encoding="utf-8",
    )
    fake_pdftoppm.chmod(fake_pdftoppm.stat().st_mode | stat.S_IXUSR)

    real_which = shutil.which
    monkeypatch.setattr(
        ocr.shutil,
        "which",
        lambda name: str(fake_pdftoppm) if name == "pdftoppm" else real_which(name),
    )
    monkeypatch.setattr(ocr, "PAGE_TIMEOUT_SECONDS", 0.25)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(
        ocr.TesseractOCRProvider,
        "read_page",
        lambda self, image: ocr.OCRPage("Recovered page two text", 0.9, "dedicated_ocr", "tesseract"),
    )

    router = ocr.OCRRouter(OCRSettings(policy="dedicated_ocr"))
    pages = router.read(
        b"%PDF-1.4 dummy",
        [PdfPage(1, picture_pixels=2_000_000), PdfPage(2, picture_pixels=2_000_000)],
    )
    assert [p.state for p in pages] == ["unread", "ocr"]
    assert pages[1].text == "Recovered page two text"

    hung_pid = int(pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(hung_pid, 0)
    assert list(work_tmp.iterdir()) == []


def test_pdf_written_once_per_read(tmp_path, monkeypatch):
    seen_sources: list[str] = []
    good_png = tmp_path / "good.png"
    Image.new("L", (200, 200), 255).save(good_png, format="PNG")

    def fake_run(cmd, **kwargs):
        # Last two args are <pdf_path> <out_prefix>
        seen_sources.append(str(cmd[-2]))
        Path(f"{cmd[-1]}.png").write_bytes(good_png.read_bytes())
        return Mock(returncode=0)

    from pathlib import Path

    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/usr/bin/pdftoppm" if name == "pdftoppm" else None)
    monkeypatch.setattr(ocr.subprocess, "run", fake_run)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(
        ocr.TesseractOCRProvider,
        "read_page",
        lambda self, image: ocr.OCRPage("Read text", 0.9, "dedicated_ocr", "tesseract"),
    )

    router = ocr.OCRRouter(OCRSettings(policy="dedicated_ocr"))
    pages = router.read(
        b"%PDF-1.4 dummy",
        [PdfPage(1, picture_pixels=2_000_000), PdfPage(2, picture_pixels=2_000_000)],
    )
    assert [p.state for p in pages] == ["ocr", "ocr"]
    assert len(seen_sources) == 2
    assert seen_sources[0] == seen_sources[1]


def test_overall_pdf_timeout_marks_remaining_pages_unread_not_lost(monkeypatch):
    def slow_read(self, image):
        time.sleep(0.08)
        return ocr.OCRPage("Read page text", 0.9, "dedicated_ocr", "tesseract")

    monkeypatch.setattr(ocr, "PDF_TIMEOUT_SECONDS", 0.12)
    monkeypatch.setattr(ocr, "_render_page", lambda source, number, timeout=None: Image.new("L", (100, 100), 255))
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "read_page", slow_read)

    router = ocr.OCRRouter(OCRSettings(policy="dedicated_ocr"))
    pages = router.read(b"%PDF", [PdfPage(n, picture_pixels=2_000_000) for n in range(1, 6)])
    assert len(pages) == 5
    assert pages[0].state == "ocr"
    assert pages[-1].state == "unread"


class SlowSecondPage:
    """Tesseract on a computer where page 2 needs a minute."""

    def __init__(self, monkeypatch):
        self.tries: list[tuple[int, float]] = []
        monkeypatch.setattr(ocr, "_render_page", lambda source, number, timeout=None: Mock(number=number))
        monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
        monkeypatch.setattr(ocr.TesseractOCRProvider, "read_page", lambda _, image: self.read(image))

    def read(self, image):
        given = ocr._effective_page_timeout()
        self.tries.append((image.number, round(given)))
        if image.number == 2 and given < 60:
            raise RuntimeError("Tesseract process timeout")
        return ocr.OCRPage(f"Words of page {image.number}", 0.9, "dedicated_ocr", "tesseract")


def test_a_page_that_ran_out_of_time_gets_a_longer_try_after_the_others(monkeypatch):
    slow = SlowSecondPage(monkeypatch)
    pages = ocr.OCRRouter(OCRSettings(policy="dedicated_ocr")).read(b"%PDF", [PdfPage(n, failed=True) for n in (1, 2, 3)])
    assert [page.text for page in pages] == ["Words of page 1", "Words of page 2", "Words of page 3"]
    assert [page.state for page in pages] == ["ocr"] * 3
    assert slow.tries == [(1, 30), (2, 30), (3, 30), (2, 150)]


def test_there_is_no_second_try_when_the_file_has_little_time_left(monkeypatch):
    slow = SlowSecondPage(monkeypatch)
    monkeypatch.setattr(ocr, "PDF_TIMEOUT_SECONDS", 80.0)
    pages = ocr.OCRRouter(OCRSettings(policy="dedicated_ocr")).read(b"%PDF", [PdfPage(n, failed=True) for n in (1, 2, 3)])
    assert [page.state for page in pages] == ["ocr", "unread", "ocr"]
    assert slow.tries == [(1, 30), (2, 30), (3, 30)]


def test_a_slow_page_that_the_vision_model_read_is_not_tried_again(monkeypatch):
    slow = SlowSecondPage(monkeypatch)
    seen: list[int] = []
    monkeypatch.setattr(ocr.VisionModelOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(ocr.VisionModelOCRProvider, "is_local", lambda self: True)
    monkeypatch.setattr(
        ocr.VisionModelOCRProvider, "read_page",
        lambda self, image: seen.append(image.number) or ocr.OCRPage("Seen by the model", 0.8, "vision_model", "vision_model"),
    )
    pages = ocr.OCRRouter(OCRSettings(policy="hybrid")).read(b"%PDF", [PdfPage(n, failed=True) for n in (1, 2)])
    assert pages[1].text == "Seen by the model"
    assert (seen, [number for number, _ in slow.tries]) == ([1, 2], [1, 2])


def test_pdfinfo_has_timeout_and_kills_child(tmp_path, monkeypatch):
    pid_file = tmp_path / "pdfinfo.pid"
    fake_pdfinfo = tmp_path / "pdfinfo"
    fake_pdfinfo.write_text(f'#!/bin/sh\necho $$ > "{pid_file}"\nexec sleep 30\n', encoding="utf-8")
    fake_pdfinfo.chmod(fake_pdfinfo.stat().st_mode | stat.S_IXUSR)

    monkeypatch.setattr(ocr.shutil, "which", lambda name: str(fake_pdfinfo) if name == "pdfinfo" else None)
    monkeypatch.setattr(ocr, "PAGE_TIMEOUT_SECONDS", 0.2)

    started = time.monotonic()
    assert ocr._count_pages(b"%PDF-1.4 dummy") == 0
    assert time.monotonic() - started < 2.0
    hung_pid = int(pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(hung_pid, 0)


def test_tesseract_skips_bad_confidences_and_falls_back_to_image_to_string(monkeypatch):
    class BadConfTess:
        class Output:
            DICT = "dict"

        class pytesseract:
            tesseract_cmd = "tesseract"

        @staticmethod
        def image_to_data(image, output_type=None, timeout=0):
            assert timeout > 0
            return {
                "text": ["Harbour", "fees", "apply"],
                "block_num": [1, 1, 1],
                "par_num": [1, 1, 1],
                "line_num": [1, 1, 1],
                "conf": ["", None, "bad", "-1", "90", "80"],
            }

        @staticmethod
        def image_to_string(image, timeout=0):
            raise AssertionError("should not fall back when table parsed")

    monkeypatch.setattr(ocr, "pytesseract", BadConfTess)
    res = ocr.TesseractOCRProvider().read_page(Mock())
    assert res.text == "Harbour fees apply"
    assert res.confidence == pytest.approx(0.85)

    class BrokenTableTess:
        class Output:
            DICT = "dict"

        class pytesseract:
            tesseract_cmd = "tesseract"

        @staticmethod
        def image_to_data(image, output_type=None, timeout=0):
            return {"text": ["a", "b"], "block_num": [1]}  # broken columns

        @staticmethod
        def image_to_string(image, timeout=0):
            assert timeout > 0
            return "Plain fallback text from tesseract"

    monkeypatch.setattr(ocr, "pytesseract", BrokenTableTess)
    res2 = ocr.TesseractOCRProvider().read_page(Mock())
    assert res2.text == "Plain fallback text from tesseract"
    assert res2.confidence > 0.0

    # On timeout, must NOT fall back to image_to_string.
    class TimeoutTess:
        class Output:
            DICT = "dict"

        class pytesseract:
            tesseract_cmd = "tesseract"

        @staticmethod
        def image_to_data(image, output_type=None, timeout=0):
            raise RuntimeError("Tesseract process timeout")

        @staticmethod
        def image_to_string(image, timeout=0):
            raise AssertionError("must not retry with image_to_string after timeout")

    monkeypatch.setattr(ocr, "pytesseract", TimeoutTess)
    with pytest.raises(RuntimeError, match="timeout"):
        ocr.TesseractOCRProvider().read_page(Mock())


FEE = "The mooring fee is 340 euros"
HERE = "http://127.0.0.1:11434"


@pytest.fixture
def model_calls(monkeypatch):
    """Every request that would leave for a model, whoever makes it, answered with FEE."""
    calls = []

    class Client:
        def __init__(self, **options):
            self.trust_env = options["trust_env"]
            assert options["follow_redirects"] is False

        def post(self, url, json):
            calls.append((url, self.trust_env))
            return Mock(json=lambda: {"choices": [{"message": {"content": FEE}}]})

        def close(self): ...

    monkeypatch.setattr(ocr.httpx, "Client", Client)
    monkeypatch.setattr(ocr, "_render_page", lambda source, number, timeout=None: Image.new("L", (100, 100), 255))
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: False)
    return calls


def read_scans(url: str, *, count: int = 1, model: str = "llava", **settings) -> list[PdfPage]:
    provider = ProviderConfig(name="Model", base_url=url, generator_model=model, api_key="k")
    router = ocr.OCRRouter(OCRSettings(**settings), provider_config=provider)
    return router.read(b"%PDF", [PdfPage(n, picture_pixels=2_000_000) for n in range(1, count + 1)])


@pytest.mark.parametrize("policy", ["auto", "vision_model", "hybrid"])
@pytest.mark.parametrize(("url", "model"), [
    ("https://api.openai.com/v1", "gpt-4o"),
    ("http://192.168.1.20:11434", "llava"),
    (HERE, "qwen3-vl:235b-cloud"),
    (HERE, "glm-5:cloud"),
    (HERE, "glm-5:cloud-q4"),
    (HERE, "qwen3-vl:235b-Cloud@sha256:0a1b"),
], ids=["cloud", "home-network", "ollama-cloud-tag", "ollama-cloud", "cloud-suffix", "cloud-digest"])
def test_no_page_leaves_this_computer_without_permission(model_calls, policy, url, model):
    pages = read_scans(url, count=3, model=model, policy=policy)
    assert model_calls == []
    assert {page.state for page in pages} == {"unread"}
    report = reading_report(pages)
    assert reading_warnings(report) == [
        "Pages 1-3 of 3 could not be fully read, so answers may miss what is on them. "
        "Cloud reading is off, so no page was sent to a model on another computer."
    ]


def test_with_permission_the_page_is_sent(model_calls):
    pages = read_scans("https://api.openai.com/v1", policy="auto", allow_cloud_fallback=True)
    assert model_calls == [("https://api.openai.com/v1/chat/completions", True)]
    assert (pages[0].state, pages[0].text) == ("ocr", FEE)
    assert "cloud_reading" not in reading_report(pages)


def test_a_model_on_this_computer_is_asked_without_permission_and_without_a_proxy(model_calls):
    pages = read_scans(HERE, policy="auto")
    assert model_calls == [(f"{HERE}/v1/chat/completions", False)]
    assert pages[0].text == FEE


@pytest.mark.parametrize("found", ["i | ~ rn", ""], ids=["noise", "nothing"])
def test_when_tesseract_finds_no_words_only_an_allowed_model_is_asked(model_calls, monkeypatch, found):
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(
        ocr.TesseractOCRProvider, "read_page",
        lambda self, image: ocr.OCRPage(found, 0.2, "dedicated_ocr", "tesseract"),
    )
    # Tesseract did look, so the page counts as a picture without words.
    assert read_scans("https://api.openai.com/v1")[0].state == "picture"
    assert model_calls == []
    assert read_scans(HERE)[0].text == FEE
    assert read_scans("https://api.openai.com/v1", allow_cloud_fallback=True)[0].text == FEE


def test_a_file_whose_every_page_is_scanned_sends_nothing(model_calls):
    cfg = AppConfig(
        deployment_profile="hybrid",
        provider=ProviderConfig(name="OpenAI", base_url="https://api.openai.com/v1", generator_model="gpt-4o"),
    )
    pipeline = IngestPipeline(Mock(), Mock(), config_getter=lambda: cfg)
    text, meta = pipeline._extract_text_with_metadata(pdf(("scan", FEE), ("scan", FEE)), {"filename": "file.pdf"})
    assert model_calls == []
    assert FEE not in text
    assert (meta["pages_unread"], meta["cloud_reading"]) == ("1-2", "off")


def test_garbled_or_failed_page_with_no_usable_ocr_is_unread_not_picture():
    garbled_empty = settle(PdfPage(1, "\ue001\ue002\ue003\ue004"), "", 0.0)
    assert garbled_empty.state == "unread"
    assert garbled_empty.text == ""

    garbled_noise = settle(PdfPage(1, "\ue001\ue002\ue003\ue004"), "i | ~ rn", 0.2)
    assert garbled_noise.state == "unread"
    assert garbled_noise.text == ""

    failed_empty = settle(PdfPage(1, "", failed=True), "", 0.0)
    assert failed_empty.state == "unread"

    failed_noise = settle(PdfPage(1, "", failed=True), "i | ~ rn", 0.2)
    assert failed_noise.state == "unread"


@pytest.mark.parametrize("engine", ["tesseract", "darkline,tesseract"])
def test_a_scan_read_with_little_certainty_is_named_unread_also_beside_typed_text(engine):
    assert is_unread(PdfPage(1, COVER, state="ocr", confidence=0.3, engine=engine))
    assert not is_unread(PdfPage(1, COVER, state="ocr", confidence=0.6, engine=engine))


def test_pdftotext_is_tried_when_pypdf_cannot_open_file(monkeypatch):
    from app.core import ingest as ingest_mod

    class BrokenReader:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("corrupt xref")

    monkeypatch.setattr(ingest_mod, "PdfReader", BrokenReader)
    monkeypatch.setattr(ingest_mod, "_count_pages", lambda source, timeout=None: 2)
    pipeline = IngestPipeline(Mock(), Mock())
    monkeypatch.setattr(
        pipeline,
        "_extract_pdf_text_pdftotext",
        lambda content: "Recovered page one text\fRecovered page two text\f",
    )
    pages = pipeline._extract_pdf_pages(b"%PDF-1.4 broken")
    assert [(p.number, p.text, p.engine, p.failed) for p in pages] == [
        (1, "Recovered page one text", "pdftotext", False),
        (2, "Recovered page two text", "pdftotext", False),
    ]


def test_pdftotext_matches_only_when_counts_agree_and_falls_back_to_single_page(monkeypatch):
    from app.core import ingest as ingest_mod

    pipeline = IngestPipeline(Mock(), Mock())
    monkeypatch.setattr(
        ingest_mod,
        "read_pdf_pages",
        lambda reader_cls, content: [PdfPage(1, "", failed=True), PdfPage(2, COVER)],
    )
    # 3 chunks after stripping one trailing \f != 2 pages -> must ask for page 1 only with -f 1 -l 1.
    monkeypatch.setattr(
        pipeline,
        "_extract_pdf_text_pdftotext",
        lambda content: "Part A\fPart B\fPage two\f",
    )
    single_calls: list[int] = []

    def fake_single(content, page_number, *, timeout=None):
        single_calls.append(page_number)
        return "Full single-page text for page one\f"

    monkeypatch.setattr(pipeline, "_extract_pdf_page_pdftotext", fake_single)
    pages = pipeline._extract_pdf_pages(b"%PDF-1.4")
    assert single_calls == [1]
    assert pages[0].text == "Full single-page text for page one"
    assert pages[0].engine == "pdftotext"
    assert pages[0].failed is False
    assert pages[1].text == COVER

    # Trailing empty page ("Page one\f\f") removes ONE trailing \f -> 2 pages -> matches directly.
    monkeypatch.setattr(
        ingest_mod,
        "read_pdf_pages",
        lambda reader_cls, content: [PdfPage(1, "", failed=True), PdfPage(2, "")],
    )
    monkeypatch.setattr(pipeline, "_extract_pdf_text_pdftotext", lambda content: "Page one text\f\f")
    single_calls.clear()
    pages2 = pipeline._extract_pdf_pages(b"%PDF-1.4")
    assert single_calls == []
    assert pages2[0].text == "Page one text"
    assert pages2[1].text == ""


def docling_document(*pages: list[str]) -> dict:
    """What Docling's export_to_dict() gives: every item says on which page it stands."""
    return {
        "pages": {str(number): {"page_no": number} for number in range(1, len(pages) + 1)},
        "texts": [
            {"text": text, "content_layer": "body", "prov": [{"page_no": number, "charspan": [0, len(text)]}]}
            for number, texts in enumerate(pages, 1) for text in texts
        ],
        "tables": [],
    }


def with_docling(monkeypatch, markdown: str, document: dict) -> None:
    """The app's own Docling parser, with only the package behind it replaced."""
    result = Mock(status="success", errors=[])
    result.document.export_to_markdown.return_value = markdown
    result.document.export_to_dict.return_value = document
    package, converter = types.ModuleType("docling"), types.ModuleType("docling.document_converter")
    converter.DocumentConverter = lambda: Mock(convert=lambda path: result)
    monkeypatch.setitem(sys.modules, "docling", package)
    monkeypatch.setitem(sys.modules, "docling.document_converter", converter)


FEE_PAGE = "The mooring fee is 340 euros for every boat longer than eight metres."
MORE = "Additional text extracted from the document body."
UNREAD_2 = "Page 2 of 2 could not be fully read, so answers may miss what is on it."


@pytest.mark.parametrize(("cover_read", "markdown", "document", "unread"), [
    (False, f"{COVER}\n\n<!-- image -->", docling_document([COVER], []), "2"),
    (True, f"{COVER}\n\n{MORE}", docling_document([COVER, MORE], []), "2"),
    (True, f"{COVER}\n\n{FEE_PAGE}", docling_document([COVER], [FEE_PAGE]), None),
    (True, f"{COVER}\n\nPage 2 of the report", docling_document([COVER], ["Page 2 of the report"]), "2"),
    (True, f"{COVER}\n\n{FEE_PAGE}", {"pages": {"1": {}, "2": {}}, "texts": [{"text": FEE_PAGE}]}, "2"),
    (True, f"{COVER}\n\n{FEE_PAGE}", {}, "2"),
], ids=["cover-only", "more-on-the-cover", "both-pages", "a-page-number", "no-places", "no-details"])
@pytest.mark.parametrize("scan_first", [False, True])
def test_docling_takes_only_the_pages_it_read_off_the_unread_list(
    monkeypatch, tmp_path, cover_read, markdown, document, unread, scan_first
):
    from app.core.document_parser import build_preview_from_document_metadata
    from app.core.documents import DocumentStore

    pages = [("typed", COVER), ("scan", FEE_PAGE)]
    if scan_first:
        # Docling's Markdown is one run of text: none of it says it is from page 1.
        pages.reverse()
        document = {**document, "texts": [
            {**item, "prov": [{**place, "page_no": 3 - place["page_no"]} for place in item["prov"]]} if "prov" in item else item
            for item in document.get("texts", [])
        ]}
        unread = "1" if unread else None
    with_docling(monkeypatch, markdown, document)
    store = DocumentStore(tmp_path / "documents.db")
    try:
        result = IngestPipeline(store, Mock()).ingest_file("report.pdf", pdf(*pages), {"ocr_policy": "off"}, sync=True)
        doc = store.get(result.document_id)
        preview = build_preview_from_document_metadata(doc.metadata, doc.text)
    finally:
        store.close()
    assert (doc.metadata["parser_provider"] == "docling") is cover_read
    assert doc.metadata.get("pages_unread") == unread
    assert preview["warnings"] == ([UNREAD_2.replace("Page 2", f"Page {unread}")] if unread else [])
    assert preview["page_count"] == 2
    if cover_read and "prov" not in str(document):
        assert {block["page"] for block in preview["blocks"]} == {None}


def test_a_docling_text_over_a_page_break_counts_for_each_page_with_its_own_part():
    from app.core.document_parser import _docling_page_texts

    text = "The first half. The second half."
    places = [{"page_no": 1, "charspan": [0, 15]}, {"page_no": 2, "charspan": [16, 32]}]
    assert _docling_page_texts({"texts": [{"text": text, "prov": places}]}) == {1: ["The first half."], 2: ["The second half."]}
    assert _docling_page_texts({"texts": [{"text": text, "prov": [{"page_no": 1}, {"page_no": 2}]}]}) == {}
    table = {"data": {"table_cells": [{"text": "Fee"}, {"text": "340"}]}, "prov": [{"page_no": 4}]}
    header = {"text": "Harbour office", "content_layer": "furniture", "prov": [{"page_no": 5}]}
    assert _docling_page_texts({"texts": [header], "tables": [table]}) == {4: ["Fee 340"]}


def test_the_preview_names_the_real_page_of_each_part(monkeypatch, tmp_path):
    from app.core.document_parser import build_preview_from_document_metadata
    from app.core.documents import DocumentStore

    store = DocumentStore(tmp_path / "documents.db")
    try:
        pipeline = IngestPipeline(store, Mock())
        pipeline._parser_router._prefer_docling = False
        content = pdf(("typed", COVER), ("blank", ""), ("typed", "Chapter 2"), ("typed", FEE_PAGE))
        result = pipeline.ingest_file("report.pdf", content, {"ocr_policy": "off"}, sync=True)
        doc = store.get(result.document_id)
        preview = build_preview_from_document_metadata(doc.metadata, doc.text)
    finally:
        store.close()
    assert [(block["page"], block["text"][:9]) for block in preview["blocks"]] == [(1, "Annual re"), (3, "Chapter 2"), (4, "The moori")]
    assert [page["number"] for page in preview["pages"]] == [1, 3, 4]


@pytest.mark.parametrize("count", [0, 3])
@pytest.mark.parametrize("whole", [True, False], ids=["whole-file", "page-by-page"])
def test_short_pages_of_a_file_pypdf_cannot_open_may_be_scans(monkeypatch, whole, count):
    from app.core import ingest as ingest_mod

    if not whole and not count:
        pytest.skip("without a page count there is nothing to ask for page by page")
    texts = [COVER, "Page 2", "   \n  "]
    monkeypatch.setattr(ingest_mod, "read_pdf_pages", lambda reader_cls, content: [])
    monkeypatch.setattr(ingest_mod, "_count_pages", lambda source, timeout=None: count)
    pipeline = IngestPipeline(Mock(), Mock())
    monkeypatch.setattr(pipeline, "_extract_pdf_text_pdftotext", lambda content: "\f".join(texts) + "\f" if whole else "")
    monkeypatch.setattr(
        pipeline, "_extract_pdf_page_pdftotext", lambda content, number, *, timeout=None: texts[number - 1] + "\f"
    )
    _, meta = pipeline._extract_text_with_metadata(b"%PDF-1.4 broken", {"filename": "file.pdf", "ocr_policy": "off"})
    assert (meta["pages_unread"], meta.get("pages_blank")) == ("2-3", None)


def one_page(program: bytes, resources: DictionaryObject | None = None, *, on_parent: bool = False):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    stream = DecodedStreamObject()
    stream.set_data(program)
    page[NameObject("/Contents")] = writer._add_object(stream)
    if resources is not None:
        (page["/Parent"].get_object() if on_parent else page)[NameObject("/Resources")] = resources
    if on_parent:
        page.pop("/Resources", None)
    return page


def picture(width: int = 1240, height: int = 1754) -> DecodedStreamObject:
    image = DecodedStreamObject()
    image.update({
        NameObject("/Subtype"): NameObject("/Image"),
        NameObject("/Width"): NumberObject(width), NameObject("/Height"): NumberObject(height),
    })
    return image


def goes_to_ocr(page) -> bool:
    return needs_ocr(look_at_pages(Mock(pages=[page]))[0], threshold=0.65, min_characters=80)


def test_a_scan_listed_in_the_page_tree_is_not_blank():
    resources = DictionaryObject({NameObject("/XObject"): DictionaryObject({NameObject("/Im0"): picture()})})
    assert goes_to_ocr(one_page(b"q /Im0 Do Q", resources, on_parent=True))
    loop = one_page(b"q /Im0 Do Q")
    loop.pop("/Resources", None)
    loop["/Parent"].get_object()[NameObject("/Parent")] = loop["/Parent"]
    assert goes_to_ocr(loop), "a page tree that goes in circles is not known to be blank"


@pytest.mark.parametrize("levels", [1, 4, 5, 9])
def test_a_scan_deep_inside_forms_is_not_blank(levels):
    inner, name = picture(), "/Im0"
    for _ in range(levels):
        form = DecodedStreamObject()
        form.set_data(f"{name} Do".encode())
        form.update({
            NameObject("/Subtype"): NameObject("/Form"),
            NameObject("/Resources"): DictionaryObject({NameObject("/XObject"): DictionaryObject({NameObject(name): inner})}),
        })
        inner, name = form, "/Fm0"
    assert goes_to_ocr(one_page(b"/Fm0 Do", DictionaryObject({NameObject("/XObject"): DictionaryObject({NameObject("/Fm0"): inner})})))


@pytest.mark.parametrize(("program", "looked_at"), [
    (b"", False),
    (b"q 0 0 612 792 re W n Q", False),
    (b"q " + b"0 0 612 792 re W n " * 30 + b"Q", False),
    (b"1 1 1 rg 0 0 612 792 re f", False),
    (b"72 60 m 540 60 l S", False),
    (b"10 20 m 10 700 l 20 710 20 710 30 710 c 500 710 l 510 710 510 700 510 690 c h S", False),
    # The outlines of three letters, far below 4,000 bytes.
    (b"72 700 m 80 720 l 88 700 l 85 700 l 80 713 l 75 700 l h f " * 3, True),
], ids=["empty", "clip", "many-clips", "background", "rule", "frame", "letters"])
def test_only_a_page_with_nothing_but_lines_on_it_is_blank(program, looked_at):
    assert goes_to_ocr(one_page(program)) is looked_at


def test_inline_picture_data_may_end_in_a_bracket():
    page = one_page(b"q BI /W 1240 /H 1754 /BPC 1 /F /A85 ID 5sdq,77Kd<8P2WL~>EI Q")
    assert look_at_pages(Mock(pages=[page]))[0].picture_pixels == 1240 * 1754


def test_a_thin_typed_header_does_not_win_from_a_whole_page_of_ocr():
    router = ocr.OCRRouter(Mock(dual_merge_strategy="prefer_text_parser", min_characters=80))
    header = "Scanned by the harbour office on the third of March, copy for the archive, not for sale, please return this sheet to the desk"
    letter = ocr.OCRPage("The whole letter about the mooring fee. " * 30, 0.9, "dedicated_ocr", "tesseract")
    thin, full = PdfPage(1, header), PdfPage(2, COVER)
    router._settle(thin, [letter])
    router._settle(full, [letter])
    assert (thin.state, full.state) == ("ocr", "text")


@pytest.mark.parametrize(("left", "asked"), [(4.0, True), (0.0, False)])
def test_the_second_try_of_tesseract_gets_only_the_time_that_is_left(monkeypatch, left, asked):
    now = [100.0]
    given = []

    def table(image, *, output_type, timeout):
        now[0] += timeout - left
        raise ValueError("broken table")

    def plain(image, *, timeout):
        given.append(timeout)
        return "Words"

    tess = Mock(image_to_data=table, image_to_string=plain)
    monkeypatch.setattr(ocr, "_get_pytesseract", lambda: tess)
    monkeypatch.setattr(ocr, "time", Mock(monotonic=lambda: now[0]))
    if asked:
        assert ocr.TesseractOCRProvider().read_page(Mock(), timeout=10.0).text == "Words"
    else:
        with pytest.raises(TimeoutError):
            ocr.TesseractOCRProvider().read_page(Mock(), timeout=10.0)
    assert given == ([pytest.approx(left)] if asked else [])


def test_ingest_file_parser_exception_keeps_reading_warnings_and_page_count(tmp_path):
    from app.core.document_parser import build_preview_from_document_metadata
    from app.core.documents import DocumentStore

    content = pdf(("typed", COVER), ("scan", "The fee"), ("typed", COVER))
    store = DocumentStore(tmp_path / "documents.db")
    try:
        pipeline = IngestPipeline(store, Mock())
        pipeline._parser_router.parse = Mock(side_effect=RuntimeError("parser boom"))
        result = pipeline.ingest_file("broken-parser.pdf", content, {"ocr_policy": "off"}, sync=True)
        doc = store.get(result.document_id)
        preview = build_preview_from_document_metadata(doc.metadata, doc.text)
        assert preview["warnings"] == ["Page 2 of 3 could not be fully read, so answers may miss what is on it."]
        assert preview["page_count"] == 3
        assert doc.metadata["parser_page_count"] == "3"
    finally:
        store.close()


def test_unopenable_pdf_and_multipage_preview_page_count(tmp_path):
    from app.core.document_parser import build_preview_from_document_metadata
    from app.core.documents import DocumentStore

    writer = PdfWriter()
    typed_page(writer, COVER)
    writer.encrypt("secret")
    encrypted = io.BytesIO()
    writer.write(encrypted)

    store = DocumentStore(tmp_path / "documents.db")
    try:
        pipeline = IngestPipeline(store, Mock())
        pipeline._parser_router._prefer_docling = False

        for name, raw in (("locked.pdf", encrypted.getvalue()), ("damaged.pdf", b"%PDF-1.4\nnot valid")):
            res = pipeline.ingest_file(name, raw, {"ocr_policy": "off"}, sync=True)
            doc = store.get(res.document_id)
            preview = build_preview_from_document_metadata(doc.metadata, doc.text)
            assert doc.metadata["extraction_method"] == "pdf_failed"
            assert doc.metadata["pages_total"] == "0"
            assert preview["page_count"] == 0
            assert preview["warnings"] == [
                "This PDF could not be read. It may be damaged or protected with a password."
            ]

        five_pages = pdf(*[("typed", f"Page {i} text. " + COVER) for i in range(1, 6)])
        res5 = pipeline.ingest_file("five.pdf", five_pages, {"ocr_policy": "off"}, sync=True)
        doc5 = store.get(res5.document_id)
        preview5 = build_preview_from_document_metadata(doc5.metadata, doc5.text)
        assert preview5["page_count"] == 5
        assert doc5.metadata["parser_page_count"] == "5"
    finally:
        store.close()


def resources(kind: str, name: str, item) -> DictionaryObject:
    return DictionaryObject({NameObject(kind): DictionaryObject({NameObject(name): item})})


def drawn_stream(program: bytes, uses: DictionaryObject | None = None, **entries: str) -> DecodedStreamObject:
    stream = DecodedStreamObject()
    stream.set_data(program)
    stream.update({NameObject(f"/{key}"): NameObject(value) for key, value in entries.items()})
    if uses is not None:
        stream[NameObject("/Resources")] = uses
    return stream


def noted_page(look, program: bytes = b"", subtype: str = "/Stamp", **entries):
    page = one_page(program)
    note = DictionaryObject({
        NameObject("/Subtype"): NameObject(subtype),
        NameObject("/AP"): DictionaryObject({NameObject("/N"): look}),
        **{NameObject(f"/{key}"): value for key, value in entries.items()},
    })
    page[NameObject("/Annots")] = ArrayObject([note])
    return page


SCAN = resources("/XObject", "/Im0", picture())


def test_a_scan_painted_as_a_pattern_is_not_blank():
    tile = drawn_stream(b"q 612 0 0 792 0 0 cm /Im0 Do Q", SCAN, Type="/Pattern")
    tile[NameObject("/PatternType")] = NumberObject(1)
    fill = b"/Pattern cs /P0 scn 0 0 612 792 re f"
    assert goes_to_ocr(one_page(fill, resources("/Pattern", "/P0", tile)))
    gradient = DictionaryObject({NameObject("/PatternType"): NumberObject(2)})
    assert not goes_to_ocr(one_page(fill, resources("/Pattern", "/P0", gradient)))


def test_a_scan_placed_as_a_stamp_is_not_blank():
    look = drawn_stream(b"/Im0 Do", SCAN, Subtype="/Form")
    assert goes_to_ocr(noted_page(look))
    states = DictionaryObject({NameObject("/On"): look, NameObject("/Off"): drawn_stream(b"")})
    assert goes_to_ocr(noted_page(states, AS=NameObject("/On")))
    assert not goes_to_ocr(noted_page(states, AS=NameObject("/Off")))
    assert goes_to_ocr(noted_page(drawn_stream(b"BT /F1 12 Tf (Approved) Tj ET", Subtype="/Form")))
    # What nobody sees on the page is not on it.
    assert not goes_to_ocr(noted_page(look, subtype="/Link"))
    assert not goes_to_ocr(noted_page(look, F=NumberObject(2)))


def test_a_picture_is_found_by_its_escaped_name_and_a_missing_one_is_not_called_blank():
    scan = resources("/XObject", "/Im 0", picture(800, 1000))
    assert look_at_pages(Mock(pages=[one_page(b"/Im#200 Do", scan)]))[0].picture_pixels == 800_000
    assert goes_to_ocr(one_page(b"/Im1 Do", scan))
    assert goes_to_ocr(one_page(b"/Im1 Do"))


def test_commands_that_never_end_are_not_blank_and_take_no_time():
    started = time.monotonic()
    assert goes_to_ocr(one_page(b"BI /W 1 ID x " * 20_000 + b"(EI)"))
    assert goes_to_ocr(one_page(b"(" * 200_000 + b" /Im0 Do"))
    assert time.monotonic() - started < 2.0


def test_text_commands_are_not_drawings():
    writer = PdfWriter()
    typed_page(writer, "x")
    page = writer.pages[0]
    letters = "The meeting is moved to Friday, please bring the signed papers with you."
    stream = DecodedStreamObject()
    stream.set_data(" ".join(
        f"BT /F1 11 Tf 1 0 0 1 {60 + 6 * i}.0000 720.0000 Tm 0.00000 Tc 0.00000 Tw ({letter}) Tj ET" for i, letter in enumerate(letters)
    ).encode())
    page[NameObject("/Contents")] = stream
    assert len(stream.get_data()) > 4_000
    assert not goes_to_ocr(page)


def test_signs_without_one_letter_are_not_read_text():
    assert is_garbled("!\"#$%&'*+,-./" * 10)
    assert not is_garbled("_" * 200)
    assert not is_garbled(". . . . -- . . .")


@pytest.mark.parametrize(("typed", "confidence", "state"), [
    ("Page 2", 0.42, "unread"), ("", 0.42, "ocr"), ("Page 2", 0.9, "ocr"), (COVER, 0.42, "text"),
])
def test_a_typed_stamp_does_not_hide_a_poor_scan(typed, confidence, state):
    page = settle(PdfPage(2, typed, picture_pixels=2_000_000), "The mooring fee is 340 euros and refunds need a receipt. " * 4, confidence)
    assert page.state == state
    assert (page.text == typed) is (state != "ocr")


@pytest.mark.parametrize(("confidence", "engine", "report"), [
    (0.45, "tesseract", {"pages_ocr": "1", "pages_unread": "1"}),
    (0.86, "tesseract", {"pages_ocr": "1"}),
    (0.45, "local_vision:llava", {"pages_ocr": "1"}),  # a model's score is only a guess from the text
])
def test_words_tesseract_was_not_sure_of_are_kept_and_the_page_is_named(confidence, engine, report):
    page = PdfPage(1, "nonsense from a scan that lies on its side " * 5, state="ocr", confidence=confidence, engine=engine)
    assert reading_report([page]) == {"pages_total": "1", **report}
    assert reading_confidence([page]) == (0.0 if "pages_unread" in report else confidence)


def test_commands_missing_from_the_file_are_not_blank():
    def with_contents(contents):
        page = one_page(b"")
        page[NameObject("/Contents")] = contents
        return page

    def packed(data: bytes) -> StreamObject:
        stream = drawn_stream(b"").flate_encode()
        stream._data = data
        return stream

    lost = IndirectObject(999, 0, PdfWriter())
    assert goes_to_ocr(with_contents(ArrayObject([drawn_stream(b"q Q"), packed(b"\x00damaged" * 20)])))
    assert goes_to_ocr(with_contents(lost))
    assert not goes_to_ocr(with_contents(drawn_stream(b"").flate_encode())), "an empty page packs to a few bytes"
    assert not goes_to_ocr(with_contents(NullObject()))


def test_a_note_that_is_empty_does_not_make_a_page_suspect():
    page = one_page(b"")
    page[NameObject("/Annots")] = ArrayObject([NullObject()])
    assert not goes_to_ocr(page)
    assert not goes_to_ocr(noted_page(NullObject()))
    page[NameObject("/Annots")] = NullObject()
    assert not goes_to_ocr(page)


def ingest_with_docling(monkeypatch, tmp_path, content, markdown, document, policy="off"):
    from app.core.documents import DocumentStore

    with_docling(monkeypatch, markdown, document)
    store = DocumentStore(tmp_path / "documents.db")
    try:
        result = IngestPipeline(store, Mock()).ingest_file("report.pdf", content, {"ocr_policy": policy}, sync=True)
        return store.get(result.document_id)
    finally:
        store.close()


@pytest.mark.parametrize("change", [
    {"parent": {"$ref": "#/pictures/0"}}, {"parent": {"$ref": "#/groups/0"}}, {"content_layer": "background"}, {"content_layer": "notes"},
], ids=["in-a-picture", "in-a-list-in-a-picture", "background", "notes"])
def test_words_docling_leaves_out_of_its_text_do_not_make_a_page_read(monkeypatch, tmp_path, change):
    document = docling_document([COVER], [FEE_PAGE], [MORE])
    document["texts"][2].update(change)
    document["groups"] = [{"parent": {"$ref": "#/pictures/0"}}]
    document["pictures"] = [{"parent": {"$ref": "#/body"}}]
    content = pdf(("typed", COVER), ("scan", FEE_PAGE), ("scan", MORE))
    doc = ingest_with_docling(monkeypatch, tmp_path, content, f"{COVER}\n\n{FEE_PAGE}\n\n<!-- image -->", document)
    assert doc.metadata["parser_provider"] == "docling"
    assert doc.metadata["pages_unread"] == "3"


@pytest.mark.parametrize("pages_known", [True, False])
def test_docling_does_not_replace_a_page_we_read_and_it_did_not(monkeypatch, tmp_path, pages_known):
    monkeypatch.setattr(ocr, "_render_page", lambda *args, **kwargs: Image.new("L", (10, 10)))
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "read_page", lambda self, image: ocr.OCRPage(FEE_PAGE, 0.86, "dedicated_ocr", "tesseract"))
    document = docling_document([COVER], []) if pages_known else {}
    content = pdf(("typed", COVER), ("scan", FEE_PAGE))
    doc = ingest_with_docling(monkeypatch, tmp_path, content, f"{COVER}\n\n<!-- image -->", document, policy="auto")
    assert "340 euros" in doc.text
    assert doc.metadata["pages_ocr"] == "2"


WHOLE_PAGE = "Boats longer than eight metres pay the mooring fee of 340 euros at the office. " * 8


@pytest.mark.parametrize(("docling_text", "confidence", "keeps_ours", "unread"), [
    (FEE_PAGE, 0.86, True, None),
    (WHOLE_PAGE[:480], 0.86, False, None),
    (FEE_PAGE, 0.45, True, "2"),
    (WHOLE_PAGE[:480], 0.45, False, None),
], ids=["one-line", "nearly-all", "one-line-poor-scan", "nearly-all-poor-scan"])
def test_docling_must_hold_about_as_much_of_a_page_as_we_do(monkeypatch, tmp_path, docling_text, confidence, keeps_ours, unread):
    monkeypatch.setattr(ocr, "_render_page", lambda *args, **kwargs: Image.new("L", (10, 10)))
    monkeypatch.setattr(ocr.TesseractOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(ocr.TesseractOCRProvider, "read_page", lambda self, image: ocr.OCRPage(WHOLE_PAGE, confidence, "dedicated_ocr", "tesseract"))
    content = pdf(("typed", COVER), ("scan", FEE_PAGE))
    document = docling_document([COVER], [docling_text])
    doc = ingest_with_docling(monkeypatch, tmp_path, content, f"{COVER}\n\n{docling_text}\n\n{MORE * 20}", document, policy="auto")
    assert (doc.metadata["parser_provider"] != "docling") is keeps_ours
    assert doc.metadata.get("pages_unread") == unread


def test_docling_does_not_drop_a_typed_line_from_a_page_nobody_could_read(monkeypatch, tmp_path):
    typed = "Received by the harbour office on 3 March, see case 4471 for the reply."
    writer = PdfWriter()
    typed_page(writer, COVER)
    typed_page(writer, typed)
    page = writer.pages[1]
    page["/Resources"][NameObject("/XObject")] = DictionaryObject({NameObject("/Im0"): picture()})
    page["/Contents"].get_object().set_data(page["/Contents"].get_object().get_data() + b" /Im0 Do")
    buffer = io.BytesIO()
    writer.write(buffer)
    document = docling_document([COVER, MORE], [])
    doc = ingest_with_docling(monkeypatch, tmp_path, buffer.getvalue(), f"{COVER}\n\n{MORE * 3}\n\n<!-- image -->", document)
    assert "case 4471" in doc.text
    assert doc.metadata["pages_unread"] == "2"


@pytest.mark.parametrize(("before", "after"), [
    ("a new labo-\nratory was built", "a new laboratory\nwas built"),
    ("the end of the para-\ngraph.\nNext line", "the end of the paragraph.\nNext line"),
    ("inter-\ndisci-\nplinary work", "interdisciplinary\nwork"),
    ("a well-known fact, and a well-\nknown one", "a well-known fact, and a well-known\none"),
    ("Dr. Oliveira-\nOgliari agreed", "Dr. Oliveira-Ogliari\nagreed"),
    ("a state-of-\nthe-art tool", "a state-of-the-art\ntool"),
    ("a state-\nof-the-art tool", "a state-of-the-art\ntool"),
    ("A peer has reviewed it. It is peer-\nreviewed work", "A peer has reviewed it. It is peer-reviewed\nwork"),
    ("a two-\ntailed test", "a two-tailed\ntest"),
    ("short-\nand long-term plans", "short-\nand long-term plans"),
    ("thou-\nsand or thousand", "thousand\nor thousand"),
    ("hyphen\u00ad\nation (soft)", "hyphenation\n(soft)"),
    ("Speci/f_ically, /T_he /f_low of a di/f_f_icult pro/f_ile", "Specifically, The flow of a difficult profile"),
    ("the \ufb01rst e\ufb00ect", "the first effect"),
    ("- one\n- two\nrange 3-\n5, COVID-\n19 and x -\ny", "- one\n- two\nrange 3-\n5, COVID-\n19 and x -\ny"),
    ("Use end-to-end tests. An end-to-\nend run", "Use end-to-end tests. An end-to-end\nrun"),
    ("max-retry-\ncount of count 3", "max-retry-count\nof count 3"),
    ("well-estab-\nlished work", "well-established\nwork"),
    ("The data on this base is a data-\nbase error", "The data on this base is a database\nerror"),
    ("Er sagte \u201eWissen-\nschaft\u201c", "Er sagte \u201eWissenschaft\u201c"),
    ("l\u2019in-\nformation claire", "l\u2019information\nclaire"),
    ("Prof. Mc-\nDonald spoke", "Prof. McDonald\nspoke"),
    ("twenty-\nfour hours", "twenty-four\nhours"),
    ("Wir machen es. Sie mach-\nen es", "Wir machen es. Sie machen\nes"),
    ("the labo-\nratory\u2014a new one\u2014opened", "the laboratory\u2014a\nnew one\u2014opened"),
    ("sti/f_f, /f_lat and pro/f_ile", "stiff, flat and profile"),
])
def test_words_that_typesetting_took_apart_are_put_together(before, after):
    pages = [PdfPage(1, before)]
    tidy_text_layers(pages)
    assert pages[0].text == after


@pytest.mark.parametrize("text", [
    "see src/f_index.py and http://a.org/some-\npath",
    "Open src/f_index now", "GET /f_info HTTP/1.1", "y = alpha/f_i + beta/f_j", "eta = 1 - Tc/T_hot",
    "Alpha   pre-\nbeta    done", "West   North-\nSouth   East", "Col A | pre-\nfix | 10",
    "x = width-\nheight", "delta = left-\nright;", "my-host-\nname:8080",
    "https://example.com/my-long-\npath/page",
    "Open src/my-config-\nfile.yaml now",
    "Mail mary-jane-\nsmith@example.com or info@my-long-\ndomain.org",
    "eta = 1 - T_c/T_h and y = a/f_i + b/f_j",
    "GET https://api.example.com/f_i and /var/log/f_i",
    "```python\nx = width-\nheight\n```",
    "| Col A | pre-\nfix | 10 |",
    "Alpha   pre-\nBeta    done",
    "Ein-\nund Ausgang",
])
def test_addresses_code_formulas_and_tables_are_left_alone(text):
    pages = [PdfPage(1, text)]
    tidy_text_layers(pages)
    assert pages[0].text == text


def test_the_whole_document_says_whether_a_hyphen_belongs_to_a_word():
    pages = [PdfPage(1, "A long-\nterm plan."), PdfPage(2, "Every long-term plan.")]
    tidy_text_layers(pages)
    assert [page.text for page in pages] == ["A long-term\nplan.", "Every long-term plan."]


@pytest.mark.parametrize("text", ["ab-\n" * 60_000, "a" * 300_000 + "-", "-" * 300_000, "ab-" * 100_000 + "\n", "ab-" + " " * 300_000, "/f_" * 100_000,
                                  ("aa-\ny\n" * 100_000) + "aa-\nbb-\ncc", "\ufb01-\ny\n" * 100_000, "a/f_i" * 100_000, "a'" * 100_000 + "-\nb"])
def test_putting_words_together_stays_quick(text):
    started = time.perf_counter()
    tidy_text_layers([PdfPage(1, text)])
    assert time.perf_counter() - started < 2


def test_a_pdf_has_whole_words_in_its_text_and_on_its_pages():
    line = "The harbour office keeps its water samples for ten years in the old brick labo-"
    pages: list[PdfPage] = []
    content = pdf(("typed", line.replace("samples", "samples ") + "ratory behind the mill. " + COVER))
    text, _ = IngestPipeline(Mock(), Mock())._extract_text_with_metadata(content, {"filename": "file.pdf", "ocr_policy": "off"}, pages)
    assert "old brick laboratory\nbehind the mill" in text
    assert text == pages[0].text


def test_only_the_selected_scan_supplies_its_margin_lines(monkeypatch):
    from app.core.page_edges import set_edges_apart

    body = [f"The harbour has {n} boats." for n in range(20)]
    lines = ["© Harbour Press", *body]
    data = {
        "text": [word for line in lines for word in ("", line)],
        "block_num": [1] * 42,
        "par_num": [1] * 42,
        "line_num": [i for i in range(1, 22) for _ in range(2)],
        "conf": [-1, 92] * 21,
        "level": [4, 5] * 21,
        "top": [y for y in [30, *range(150, 550, 20)] for _ in range(2)],
        "left": [50] * 42,
        "height": [15] * 42,
    }
    tess = Mock()
    tess.image_to_data.return_value = data
    monkeypatch.setattr(ocr, "pytesseract", tess)
    provider = ocr.TesseractOCRProvider()
    scan = provider.read_page(Mock(height=800))
    router = ocr.OCRRouter(OCRSettings())
    page = PdfPage(1)
    router._settle(page, [scan])
    assert "© Harbour Press" in set_edges_apart([page])
    assert page.text == "\n".join(body)
    assert page.as_read == scan.text
    typed = PdfPage(1, COVER)
    router._settle(typed, [scan])
    assert typed.text == COVER and not typed.edge_lines

    data["top"][:2] = [80, 80]  # Inside the scan, such a line can be the start of the body.
    assert not provider.read_page(Mock(height=800)).edge_lines
    data["top"][:2] = [30, 30]
    data["conf"] = [-1, 30] * 21
    assert not provider.read_page(Mock(height=800)).edge_lines
    data["conf"] = [-1, 92] * 21
    data["top"] = []
    assert provider.read_page(Mock(height=800)).text == scan.text
    tess.image_to_string.assert_not_called()


def test_scan_boxes_that_run_across_lines_leave_the_text_in_place():
    body = {(1, 1, n): f"Line {n} of the main text" for n in range(1, 21)}
    lines = {**body, (1, 1, 21): "A note about the", (1, 1, 22): "harbour"}
    data = {
        "block_num": [1] * 22, "par_num": [1] * 22, "line_num": list(range(1, 23)),
        "level": [4] * 22, "left": [40] * 21 + [120], "height": [15] * 20 + [10, 10],
        "top": [*range(150, 550, 20), 740, 740],
    }
    assert not ocr._scan_edges(data, Mock(height=800), lines)


def test_a_note_split_across_scan_lines_stays_together_after_joining_a_word():
    from app.core.page_edges import EdgeLine, set_edges_apart

    note = "The plan for the har-\nbour is in the archive."
    page = PdfPage(1, COVER + "\n" + note, engine="tesseract", state="ocr",
                   edge_lines=[EdgeLine(line, 0.92, small=True) for line in note.splitlines()])
    tidy_text_layers([page])
    assert not set_edges_apart([page])
    assert page.text.endswith("The plan for the harbour\nis in the archive.")


def test_a_scan_does_not_move_only_part_of_a_publishers_notice():
    body = {(1, 1, n): f"Line {n} of the main text" for n in range(1, 21)}
    notice = ["Published by Harbour Press", "© Harbour Press", "All rights reserved", "www.example.org"]
    lines = {**body, **{(1, 1, n): line for n, line in enumerate(notice, 21)}}
    data = {
        "block_num": [1] * 24, "par_num": [1] * 24, "line_num": list(range(1, 25)),
        "level": [4] * 24, "left": [40] * 24, "height": [15] * 20 + [10] * 4,
        "top": [*range(150, 550, 20), 700, 715, 730, 745],
    }
    assert not ocr._scan_edges(data, Mock(height=800), lines)
