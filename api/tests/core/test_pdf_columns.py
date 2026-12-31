"""Typed tables as the library and the prompt see them."""

import io
import shutil
from unittest.mock import Mock

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject

from app.core import ingest
from app.core.pdf_evidence import PDFEvidenceUnavailable, render_pdf_evidence
from app.core.pii_detector import mask_texts
from app.core.table_rows import TableRows, _column_note, read_rows


def pdf(*pages, rotation=0, width=612, by_column=False):
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(width=width, height=792)
        page.rotate(rotation)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F"): font})})
        parts = [(x, y, value) for y, cells in lines for x, value in cells]
        if by_column:
            parts.sort(key=lambda part: part[0])
        stream = DecodedStreamObject()
        stream.set_data(" ".join(f"BT /F 10 Tf {x} {y} Td ({value}) Tj ET" for x, y, value in parts).encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def read(content, orders=None):
    return ingest.IngestPipeline(Mock(), Mock())._extract_text_with_metadata(
        content, {"filename": "report.pdf", "ocr_policy": "off"}, also_screen=orders,
    )[0]


@pytest.fixture(autouse=True)
def builtin(monkeypatch):
    monkeypatch.setattr(ingest, "resolve_darkline_binary", lambda: None)


HEAD = (680, [(40, "Dock"), (220, "2021"), (330, "2022"), (440, "2023")])
BODY = [
    (660, [(40, "East ........."), (240, "-3,100"), (350, "NA"), (460, "(45)")]),
    (640, [(40, "West"), (240, "17a"), (460, "+24")]),
    (620, [(40, "North"), (240, "19"), (350, "(s)"), (460, "15")]),
]


def notes(text):
    return [_column_note(row) for row in read_rows(TableRows(text, len(text)), set())]


@pytest.mark.parametrize("by_column", [False, True])
def test_years_and_blanks(by_column):
    orders = []
    content = pdf([HEAD, *BODY], by_column=by_column)
    text = read(content, orders)
    assert "West | 17a |  | +24" in text
    assert orders == [PdfReader(io.BytesIO(content)).pages[0].extract_text()]
    assert "East .........: 2021 -3,100; 2022 NA; 2023 (45)" in notes(text)[0]
    assert "West: 2021 17a; 2023 +24" in notes(text)[1]
    assert "North: 2021 19; 2022 (s); 2023 15" in notes(text)[2]


def test_groups_and_wrapped_names():
    text = read(pdf([
        (700, [(240, "2023"), (440, "2024")]),
        (680, [(190, "Net"), (290, "Net"), (390, "Net"), (490, "Net")]),
        (668, [(190, "sales"), (290, "cost"), (390, "sales"), (490, "cost")]),
        (650, [(40, "Town"), (190, "2"), (290, "3"), (390, "4"), (490, "5")]),
        (636, [(40, "North")]),
        (630, [(190, "6"), (290, "7"), (390, "8"), (490, "9")]),
        (624, [(40, "quay")]),
        (605, [(40, "Port"), (190, "2"), (290, "1"), (390, "9"), (490, "5")]),
    ]))
    assert "North quay: 2023 Net sales 6; 2023 Net cost 7; 2024 Net sales 8; 2024 Net cost 9" in notes(text)[1]


def test_only_the_page_with_headings():
    text = read(pdf([HEAD, *BODY], BODY))
    assert len(notes(text)) == 3
    assert text.endswith(PdfReader(io.BytesIO(pdf(BODY))).pages[0].extract_text())


@pytest.mark.parametrize("lines", [
    BODY,
    [(680, [(240, "Price"), (405, "Cost")]), *BODY],
    [(680, [(240, "Price"), (350, "Cost"), (460, "Size")]), (660, [(40, "A"), (240, "1"), (350, "2"), (460, "3")]),
     (640, [(40, "B"), (240, "3"), (405, "4")])],
    [(700 - i * 15, [(40, "Contents ............"), (500, str(i))]) for i in range(8)],
    [(700 - i * 15, [(40, "A sentence in the first column."), (300, "A sentence on the right.")]) for i in range(8)],
    [(700 - i * 15, [(40, "Ship to:"), (220, "Apt 12"), (330, "101 Main St"), (440, "10001")]) for i in range(8)],
    [(700 - i * 15, [(40, "a + b ="), (220, "12"), (330, "+"), (440, "5")]) for i in range(8)],
])
def test_plain_text_and_uncertain_columns(lines):
    content = pdf(lines)
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()


@pytest.mark.parametrize("options", [{"rotation": 90}, {"width": 50000}])
def test_other_page_geometry(options):
    content = pdf([HEAD, *BODY], **options)
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()


@pytest.mark.skipif(not (shutil.which("pdftotext") and shutil.which("pdftoppm")), reason="needs Poppler")
def test_quote_on_original_page():
    content = pdf([HEAD, *BODY])
    text = read(content)
    start = text.index("West |")
    assert render_pdf_evidence(content, text, start, text.index("\n", start))["page_number"] == 1


@pytest.mark.skipif(not (shutil.which("pdftotext") and shutil.which("pdftoppm")), reason="needs Poppler")
def test_same_total_in_text_order_and_column_order():
    content = pdf(
        [(660, [(40, "Total 123 456")])],
        [(680, [(40, "Dock"), (240, "Sales"), (350, "Cost")]),
         (668, [(40, "Total"), (240, "123"), (350, "456")]),
         (656, [(40, "East"), (240, "10"), (350, "12")])],
        by_column=True,
    )
    text = read(content)
    row = "| Total | 123 | 456 |"
    start = text.index(row)
    with pytest.raises(PDFEvidenceUnavailable, match="unique"):
        render_pdf_evidence(content, text, start, start + len(row))


def test_caption_stays_with_years_aligned_like_the_data():
    text = read(pdf([
        (719, [(40, "Landings in tonnes")]),
        (702, [(40, " ")]),
        (680, [(40, "Dock"), (240, "2021"), (350, "2022"), (460, "2023")]),
        *BODY,
    ]))
    assert "Landings in tonnes: West: 2021 17a; 2023 +24" in notes(text)[1]


def test_an_uncertain_group_does_not_name_one_column():
    lines = [
        (700, [(245, "North"), (420, "South")]),
        (680, [(240, "Load"), (350, "Price"), (460, "Forecast")]),
        *BODY,
    ]
    content = pdf(lines)
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()


def test_keep_the_original_spacing_of_masked_values():
    content = pdf([HEAD, (660, [(40, "East"), (240, "555"), (350, "234"), (460, "5678")]), *BODY[1:]])
    original = PdfReader(io.BytesIO(content)).pages[0].extract_text()
    assert mask_texts(original)[0] != original
    assert read(content) == original


def test_repeated_headings_need_a_group():
    content = pdf([(680, [(240, "Rate"), (350, "Cost"), (460, "Rate")]), *BODY])
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()


def test_right_aligned_amounts_under_left_aligned_headings():
    content = pdf([
        (680, [(185, "Costs"), (295, "Sales")]),
        (660, [(40, "June"), (240, "15"), (340, "1234")]),
        (640, [(40, "July"), (230, "2000"), (350, "54")]),
    ])
    assert "July: Costs 2000; Sales 54" in notes(read(content))[1]


def test_form_fields_leave_the_page_alone():
    writer = PdfWriter(clone_from=io.BytesIO(pdf([HEAD, *BODY])))
    field = DictionaryObject({
        NameObject("/Type"): NameObject("/Annot"),
        NameObject("/Subtype"): NameObject("/Widget"),
        NameObject("/FT"): NameObject("/Tx"),
        NameObject("/Rect"): ArrayObject(map(NumberObject, [40, 640, 190, 660])),
    })
    writer.pages[0][NameObject("/Annots")] = ArrayObject([writer._add_object(field)])
    data = io.BytesIO()
    writer.write(data)
    assert read(data.getvalue()) == PdfReader(data).pages[0].extract_text()


def test_a_footer_stays_outside_the_table():
    text = read(pdf([
        (730, [(40, "Annual report")]),
        HEAD, *BODY,
        (35, [(40, "East"), (240, "21"), (350, "2"), (460, "45")]),
    ]))
    assert len(notes(text)) == 3
    assert "East 21 2 45" in text


def test_darkline_compares_the_original_reading(monkeypatch):
    content = pdf([HEAD, *BODY])
    raw = PdfReader(io.BytesIO(content)).pages[0].extract_text()
    monkeypatch.setattr(ingest, "resolve_darkline_binary", lambda: "reader")
    monkeypatch.setattr(ingest, "read_pdf_with_darkline", lambda *a, **k: {1: raw})
    compare = Mock(return_value=True)
    monkeypatch.setattr(ingest, "darkline_keeps_enough_letters", compare)
    assert read(content) == raw
    assert compare.call_args.args == (raw, raw)


@pytest.mark.parametrize("lines", [
    [(700, [(240, "Net"), (350, "Gross"), (460, "Tax")]),
     (680, [(40, "United"), (240, "$ 12"), (350, "$ 20"), (460, "$ 8")]), *BODY],
    [HEAD, *BODY, (600, [(40, "Total 41"), (350, "50"), (460, "9")])],
    [HEAD, (670, [(40, "Income"), (240, "$000"), (350, "$000"), (460, "$000")]), *BODY],
    [(700, [(40, "2024"), (65, "-"), (70, "25"), (240, "Lease")]),
     (680, [(240, "Costs"), (350, "Sales"), (460, "Tax")]), *BODY],
    [(700, [(240, "Baseline"), (405, "Actual")]), (690, [(40, "Turnover")]), HEAD, *BODY],
    [HEAD, *BODY, (607, [(40, "harbour")])],
    [(700, [(240, "2023"), (350, "2024"), (460, "2025")]),
     (680, [(40, "Company $m"), (350, "$m"), (460, "$m")]), *BODY],
])
def test_keep_uncertain_row_and_heading_boundaries(lines):
    content = pdf(lines)
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()


@pytest.mark.parametrize("above, middle", [
    ([(250, "Domestic")], "Cost"),
    ([], "Worldwide revenues now"),
    ([], "WWWWWWWWWWWWWW"),
])
def test_ambiguous_column_spans(above, middle):
    lines = [
        (695, above),
        (680, [(40, "Town"), (170, "Sales"), (220 if not above else 250, middle), (330, "Profit"), (410, "Tax")]),
        (660, [(40, "East"), (170, "24"), (250, "20"), (330, "4"), (410, "2")]),
        (640, [(40, "West"), (170, "16"), (250, "10"), (330, "6"), (410, "3")]),
    ]
    content = pdf(lines)
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()


@pytest.mark.parametrize("paint", [b"3 Tr", b"1 g", b"1 1 1 rg", b"0 0 0 0 k"])
def test_uncertain_text_colour(paint):
    writer = PdfWriter(clone_from=io.BytesIO(pdf([HEAD, *BODY])))
    stream = DecodedStreamObject()
    data = writer.pages[0].get_contents().get_data()
    stream.set_data(data.replace(b"(19) Tj", b"q " + paint + b" (19) Tj Q"))
    writer.pages[0][NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    assert read(out.getvalue()) == PdfReader(out).pages[0].extract_text()


def test_number_at_the_end_of_every_stub():
    content = pdf([
        (680, [(40, "Town"), (250, "Cost"), (330, "Profit")]),
        (660, [(40, "East 24"), (250, "20"), (330, "4")]),
        (640, [(40, "West 16"), (250, "10"), (330, "6")]),
    ])
    assert read(content) == PdfReader(io.BytesIO(content)).pages[0].extract_text()
