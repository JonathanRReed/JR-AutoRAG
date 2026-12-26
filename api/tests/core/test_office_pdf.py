"""Small type near a page edge can be part of a form or a contract."""

import io
import shutil
from unittest.mock import Mock

import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core.ingest import IngestPipeline
from app.core.page_edges import EDGE_LIST_TITLE

INVOICE = [
    "Total due $842.75", "Payment is due within fourteen days.", "Late balances accrue interest at 2% per month.",
    "Use reference RF728 on your payment.", "Send disputes to 15 Main Street, Dover.",
    "Approved by the manager", "Customer signature __________________",
]
CONTRACT = [
    "The buyer may cancel within five days.", "The supplier must refund any deposit within ten days.",
    "The term ends when the account closes.", "The office will retain records for seven years.",
    "The parties agree to arbitration in Dover.", "Signed by the supplier", "Customer signature __________________",
]
CLAIMS = "File a claim at www.example.org/claims"
QUANTITY = ["Order details at www.example.org/checkout", "Dispatch date 18 February 2027",
            "Number of boxes requested", "1", "Express shipping to Dover"]


def office_pdf(lines, *, size=9, bottom=31, copies=1, scan=False, indent=0):
    writer = PdfWriter()
    for number in range(copies):
        page = writer.add_blank_page(612, 792)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"), NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        })
        rows = [(54, 715, 16, f"Supply request {chr(65 + number)}")]
        rows.extend((54, 665 - 20 * i, 12, "We will inspect the equipment and send a copy of the delivery record.")
                    for i in range(12))
        rows.extend((54 + (indent if text == "1" else 0), bottom + 11 * (len(lines) - i - 1), size, text)
                    for i, text in enumerate(lines))
        stream = DecodedStreamObject()
        stream.set_data("".join(f"BT /F1 {pt} Tf {x} {y} Td <{text.encode('cp1252').hex()}> Tj ET\n"
                                for x, y, pt, text in rows).encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    if not scan:
        return output.getvalue()

    if not shutil.which("tesseract") or not shutil.which("pdftoppm"):
        pytest.skip("Tesseract and Poppler are needed to read scans")
    pdfium = pytest.importorskip("pypdfium2")
    with pdfium.PdfDocument(output.getvalue()) as doc:
        pictures: list[Image.Image] = [p.render(scale=2.5).to_pil().convert("RGB") for p in doc]
    result = io.BytesIO()
    pictures[0].save(result, "PDF", resolution=180, save_all=True, append_images=pictures[1:])
    return result.getvalue()


def cases():
    for title, terms in (("invoice", INVOICE), ("contract", CONTRACT)):
        for count in (4, 6, 8):
            for kind, end, size in (("url", CLAIMS, 9), ("copyright", "© Harbour Services", 9),
                                    ("phone", "For assistance call 555 0123", 9), ("body", CLAIMS, 12)):
                yield pytest.param([*terms[:count - 1], end], {"size": size}, id=f"{title}-{count}-{kind}")
    yield pytest.param([*INVOICE, CLAIMS], {"bottom": 21}, id="lower-invoice")
    yield pytest.param([*INVOICE[:4], CLAIMS], {"copies": 2}, id="two-orders")
    yield pytest.param(QUANTITY, {}, id="quantity")
    yield pytest.param(["Annual license $260.00", "Maintenance $112.00", "Annual support $60.00",
                        "First visit $40.00", "Cancellation fee $25.00"], {}, id="prices")
    yield pytest.param(["Sincerely,", "The claims officer", "Return mail to 11 Beech Street, Boston",
                        "www.example.org"], {}, id="return-address")
    yield pytest.param(["Emergency contact: Morgan", "Phone: 555 0192", "Consent expires on 30 June 2027",
                        "Signature: Casey", "Visit www.example.org/forms"], {}, id="signature")
    yield pytest.param(["Note 1. The east wing is excluded from this estimate."], {}, id="note")
    yield pytest.param(["Figure 5. Annual rainfall in inches."], {}, id="caption")
    yield pytest.param(["Note A. Excludes refunds received after June.", "The adjusted sample includes 87 households.",
                        "Read the full survey at https://example.org/review", "Figure 5. Annual rainfall in inches."],
                       {}, id="report")


@pytest.mark.parametrize("scan", [False, True], ids=["typed", "scan"])
@pytest.mark.parametrize(("lines", "options"), list(cases()))
def test_office_terms_stay_in_the_body(monkeypatch, lines, options, scan):
    monkeypatch.setattr("app.core.ingest.resolve_darkline_binary", lambda: None)
    pages = []
    text, meta = IngestPipeline(Mock(), Mock())._extract_text_with_metadata(
        office_pdf(lines, **options, scan=scan), {"filename": "order.pdf"}, pages,
    )
    assert meta["extraction_engine"] == ("tesseract" if scan else "pypdf")
    assert len(pages) == options.get("copies", 1)
    assert EDGE_LIST_TITLE not in text
    for page in pages:
        assert not page.as_read
        if not scan:
            assert page.text.endswith("\n".join(lines))
        elif lines == QUANTITY:
            assert "requested 1 Express" in " ".join(page.text.split())
        elif options.get("copies") == 2:
            assert "842.75" in page.text


@pytest.mark.parametrize("indent", [0, 32, 64])
def test_darkline_cannot_omit_a_form_quantity(monkeypatch, indent):
    monkeypatch.setattr("app.core.ingest.resolve_darkline_binary", lambda: "darkline")
    monkeypatch.setattr("app.core.ingest.read_pdf_with_darkline", lambda *a, **kw: {1: (
        "We will inspect the equipment and send a copy of the delivery record. " * 12
        + " ".join(line for line in QUANTITY if line != "1")
    )})
    text, _ = IngestPipeline(Mock(), Mock())._extract_text_with_metadata(
        office_pdf(QUANTITY, indent=indent), {"filename": "form.pdf"},
    )
    assert "requested 1 Express" in " ".join(text.partition(EDGE_LIST_TITLE)[0].split())
