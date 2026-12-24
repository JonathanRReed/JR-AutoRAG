"""A PDF is read page by page, and pages that were not read are named."""

import io
import shutil
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core import ocr
from app.core.ingest import IngestPipeline
from app.core.pdf_pages import PdfPage, is_garbled, look_at_pages, needs_ocr, page_ranges, reading_warnings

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
    assert reading_warnings(meta) == ["Pages 2-5 of 5 hold text that was not read. Answers cannot use them."]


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


@needs_tesseract
def test_a_page_that_renders_as_a_dot_is_unread(monkeypatch):
    monkeypatch.setattr(ocr, "_get_convert_from_bytes", lambda: lambda *a, **k: [Image.new("L", (1, 1))])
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

    monkeypatch.setattr(ocr, "_render_page", lambda content, number: Mock())
    monkeypatch.setattr(ocr.VisionModelOCRProvider, "available", lambda self: True)
    monkeypatch.setattr(ocr.VisionModelOCRProvider, "read_page", away)
    router = ocr.OCRRouter(ocr.OCRSettings(policy="vision_model"))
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
        assert preview["warnings"] == ["Page 2 of 2 holds text that was not read. Answers cannot use it."]
    finally:
        store.close()
