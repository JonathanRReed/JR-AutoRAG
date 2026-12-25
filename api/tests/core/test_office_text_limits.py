"""The work and memory that reading one file may take. Every size here is small, so a missing limit fails and harms nothing."""

from __future__ import annotations

import io
import re
import time
import zipfile

import pytest
from pptx import Presentation

from app.core import office_text
from app.core.archive_safety import UnsafeArchiveError
from app.core.office_text import extract_eml_text, extract_html_text, extract_pptx_text, extract_xlsx_text

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RELS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WORD = b"=?utf-8?q?word?= "


def _zip(parts: dict[str, str | bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in parts.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _workbook(*sheets: str, strings: str = "", styles: str = "", main: str = MAIN, rels: str = RELS, names: int = 0) -> bytes:
    """A workbook from the rows of its sheets. ``names`` lists the first sheet that many times."""
    targets = [0] * names or list(range(len(sheets)))
    parts = {
        "[Content_Types].xml": '<Types><Default Extension="xml" ContentType="application/xml"/></Types>',
        "xl/workbook.xml": f'<workbook xmlns="{main}" xmlns:r="{rels}"><sheets>'
        + "".join(f'<sheet name="S{i + 1}" sheetId="{i + 1}" r:id="r{target}"/>' for i, target in enumerate(targets))
        + "</sheets></workbook>",
        "xl/_rels/workbook.xml.rels": "<Relationships>"
        + "".join(f'<Relationship Id="r{i}" Type="{rels}/worksheet" Target="worksheets/s{i}.xml"/>' for i in range(len(sheets)))
        + f'<Relationship Id="t" Type="{rels}/sharedStrings" Target="sharedStrings.xml"/></Relationships>',
        "xl/sharedStrings.xml": f'<sst xmlns="{main}">{strings}</sst>',
        "xl/styles.xml": f'<styleSheet xmlns="{main}">{styles}</styleSheet>',
    }
    for i, rows in enumerate(sheets):
        parts[f"xl/worksheets/s{i}.xml"] = f'<worksheet xmlns="{main}"><sheetData>{rows}</sheetData></worksheet>'
    return _zip(parts)


def _deck(shapes: str, copies: int = 1) -> bytes:
    buffer = io.BytesIO()
    deck = Presentation()
    deck.slides.add_slide(deck.slide_layouts[6])
    deck.save(buffer)
    with zipfile.ZipFile(buffer) as archive:
        parts = {info.filename: archive.read(info) for info in archive.infolist()}
    slide = parts["ppt/slides/slide1.xml"].decode()
    parts["ppt/slides/slide1.xml"] = slide.replace("</p:spTree>", shapes + "</p:spTree>")
    book = parts["ppt/presentation.xml"].decode()
    entry = re.search(r"<p:sldId [^>]*/>", book)[0]
    parts["ppt/presentation.xml"] = book.replace(entry, "".join(re.sub(r' id="\d+"', f' id="{256 + i}"', entry) for i in range(copies)))
    return _zip(parts)


def _table(rows: str) -> str:
    drawing = "http://schemas.openxmlformats.org/drawingml/2006"
    return (
        '<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="4" name="t"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>'
        '<p:xfrm><a:off x="0" y="0"/><a:ext cx="1" cy="1"/></p:xfrm><a:graphic>'
        f'<a:graphicData uri="{drawing}/table"><a:tbl><a:tblPr/><a:tblGrid/>{rows}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>'
    )


def _seconds(read, content: bytes) -> tuple[float, tuple[str, list[str]]]:
    started = time.process_time()
    result = read(content)
    return time.process_time() - started, result


# Email


@pytest.mark.parametrize(("mail", "note", "kept"), [
    (b"From: a@example.test\nSubject: Offer " + WORD * 900 + b"\n\nBody", "Subject header", "Subject: Offer word"),
    (b"From: a@example.test\nTo: " + b"b@example.test, " * 900 + b"\nSubject: x\n\nBody", "To header", "To: b@example.test, b@"),
    (b"From: a@example.test\nCc: " + b"b@example.test, " * 900 + b"\nSubject: x\n\nBody", "Cc header", "Cc: b@example.test, b@"),
    (b"From: Ann <a@example.test>, " + b"b@example.test, " * 900 + b"\nSubject: x\n\nBody", "From header", "From: Ann <a@example.test>"),
    (b"From: a@example.test\nContent-Type: text/plain; charset=utf-8" + b"; a=b" * 2500 + b"\n\nBody", "long header", "Body"),
    (b"From: a@example.test\nContent-Disposition: attachment; filename=" + b"a " * 6000 + b"\n\nBody", "long header", "From:"),
    (b"From: a@example.test\nContent-Type: message/rfc822\n\nSubject: Inner " + WORD * 900 + b"\n\nBody", "Subject header", "Subject: Inner word"),
], ids=["subject", "to", "cc", "from", "content type", "file name", "forwarded"])
def test_a_very_long_email_header_is_shortened_and_said_so(mail: bytes, note: str, kept: str) -> None:
    text, notes = extract_eml_text(mail)
    assert kept in text
    assert any(note in line and "shortened" in line for line in notes)
    assert max(map(len, text.splitlines())) <= office_text.MAX_EML_HEADER_CHARS + 10


def test_a_long_header_that_is_not_read_costs_nothing_and_says_nothing() -> None:
    mail = b"From: a@example.test\nX-Checked-By: " + b"a@example.test; " * 40_000 + b"\nSubject: x\n\nBody"
    seconds, (text, notes) = _seconds(extract_eml_text, mail)
    assert text.endswith("Body") and notes == [] and seconds < 1


@pytest.mark.parametrize("part", [
    b"Content-Type: text/plain; charset=utf-8; name=%d" + b"; a=b" * 1500 + b"\n\nx",
    b"Content-Type: text/plain\nContent-Disposition: attachment; filename=%d" + b"a" * 7500 + b"\n\nx",
    b"Content-Type: message/rfc822\n\nSubject: %d " + b"word " * 1500 + b"\n\nx",
], ids=["content types", "file names", "forwarded subjects"])
def test_all_headers_of_an_email_share_one_limit(part: bytes) -> None:
    parts = b"".join(b"--B\n" + part % i + b"\n" for i in range(40))
    mail = b"From: a@example.test\nContent-Type: multipart/mixed; boundary=B\n\n" + parts + b"--B--\n"
    with pytest.raises(ValueError, match="too many long headers"):
        extract_eml_text(mail)


def test_an_email_with_a_thousand_ordinary_parts_is_read() -> None:
    parts = b"".join(
        b"--B\nContent-Type: text/plain; charset=utf-8; name=\"note %d.txt\"\nContent-Transfer-Encoding: 7bit\n\npart %d\n" % (i, i)
        for i in range(1000)
    )
    text, notes = extract_eml_text(b"From: a@example.test\nContent-Type: multipart/mixed; boundary=B\n\n" + parts + b"--B--\n")
    assert notes[0] == "Attachment not read: note 0.txt" and notes[-1].endswith("more") and text.startswith("From:")


def test_an_email_that_makes_the_parser_repeat_itself_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    nested = b"From: a@example.test\nContent-Type: multipart/mixed; boundary=b0\n\n" + b"".join(
        b"--b%d\nContent-Type: multipart/mixed; boundary=b%d\n\n" % (i, i + 1) for i in range(100)
    )
    with pytest.raises(ValueError, match="nests its parts too deeply"):
        extract_eml_text(nested + b"--b100\n\nx")
    monkeypatch.setattr(office_text, "MAX_EML_LINES", 50, raising=False)
    with pytest.raises(ValueError, match="too many lines"):
        extract_eml_text(b"From: a@example.test\n\n" + b"\n" * 51)
    monkeypatch.setattr(office_text, "MAX_EML_HEADERS", 20, raising=False)
    with pytest.raises(ValueError, match="too many headers"):
        extract_eml_text(b"From: a@example.test\n" + b"X: a\n" * 20 + b"\nx")


@pytest.mark.parametrize("charset", ["punycode", "idna"])
def test_an_encoding_for_internet_names_is_not_used_for_a_page(charset: str) -> None:
    body = b"a" * 20_000 + b"-" + b"9" * 20_000
    seconds, (text, notes) = _seconds(extract_html_text, f"<meta charset={charset}>".encode() + body)
    assert text == body.decode() and notes == [f"Unknown charset {charset}; decoded as utf-8"] and seconds < 1


# Workbooks


def test_empty_cells_far_to_the_right_cost_nothing() -> None:
    rows = "".join(f'<row r="{i}"><c r="A{i}"><v>{i}</v></c><c r="XFD{i}"/></row>' for i in range(1, 10_001))
    seconds, (text, notes) = _seconds(extract_xlsx_text, _workbook(rows, rows))
    assert text.count("\n10000") == 2 and notes == []
    assert seconds < 3


def test_the_limit_on_work_counts_empty_cells_over_the_whole_workbook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(office_text, "MAX_XLSX_ELEMENTS", 1_000, raising=False)
    rows = "<row><c><v>7</v></c></row>" + "<row><c/><c/><c/><c/></row>" * 150
    text, notes = extract_xlsx_text(_workbook(rows, rows, rows))
    assert text == "Sheet: S1\n7\n\nSheet: S2\n7"
    assert notes == [
        "Workbook has more cells, with the empty ones, than the reader's limit; remaining cells were not read",
        "Sheet S3 was not read because the workbook exceeded the reader's limit",
    ]


def test_a_row_with_too_much_in_it_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(office_text, "MAX_XLSX_ROW_ELEMENTS", 500, raising=False)
    assert extract_xlsx_text(_workbook("<row>" + "<c/>" * 400 + "</row>"))[1] == ["Sheet S1 is empty"]
    for sheet in ("<row>" + "<c/>" * 501 + "</row>", "<x/>" * 501):
        with pytest.raises(UnsafeArchiveError, match="too much content"):
            extract_xlsx_text(_workbook(sheet))


def test_a_long_shared_string_is_cleaned_once() -> None:
    cells = ("<row>" + '<c t="s"><v>0</v></c>' * 100 + "</row>") * 300
    for string in (" " * 60_000, " " * 60_000 + "end"):
        seconds, (text, _) = _seconds(extract_xlsx_text, _workbook(cells, strings=f"<si><t>{string}</t></si>"))
        assert text == "Sheet: S1" and seconds < 2


def test_one_very_long_tag_or_number_format_does_not_slow_a_workbook_down() -> None:
    with pytest.raises(UnsafeArchiveError, match="too much content"):
        extract_xlsx_text(_workbook("<row " + " ".join(f'a{i}=""' for i in range(120_000)) + "/>"))
    styles = '<numFmts><numFmt numFmtId="170" formatCode="' + "[h" * 60_000 + '"/></numFmts><cellXfs><xf numFmtId="170"/></cellXfs>'
    seconds, (text, _) = _seconds(extract_xlsx_text, _workbook("<row><c><v>7</v></c></row>", styles=styles))
    assert text.startswith("Sheet: S1") and seconds < 1


def test_a_sheet_that_the_workbook_names_twice_is_read_once() -> None:
    text, notes = extract_xlsx_text(_workbook("<row><c><v>7</v></c></row>", names=3))
    assert text == "Sheet: S1\n7"
    assert notes == ["Sheet S2 could not be found in the file", "Sheet S3 could not be found in the file"]


def test_a_workbook_in_the_strict_format_is_read() -> None:
    book = _workbook(
        '<row><c t="s"><v>0</v></c><c s="1"><v>45000</v></c><c t="inlineStr"><is><r><t>in</t></r><r><t>line</t></r></is></c></row>',
        strings="<si><t>shared</t><rPh><t>aid</t></rPh></si>",
        styles='<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs>',
        main="http://purl.oclc.org/ooxml/spreadsheetml/main",
        rels="http://purl.oclc.org/ooxml/officeDocument/relationships",
    )
    assert extract_xlsx_text(book) == ("Sheet: S1\nshared | 2023-03-15 | inline", [])


# Slides


def test_a_table_with_many_rows_is_read_in_one_pass() -> None:
    row = "<a:tr><a:tc><a:txBody><a:bodyPr/><a:p><a:r><a:t>last</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"
    seconds, (text, _) = _seconds(extract_pptx_text, _deck(_table("<a:tr/>" * 6_000 + row)))
    assert text == "Slide 1\nlast" and seconds < 3


def test_a_shape_without_a_stated_form_does_not_cost_the_whole_deck() -> None:
    shape = (
        '<p:sp><p:nvSpPr><p:cNvPr id="9" name="a"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr/>'
        "<p:txBody><a:bodyPr/><a:p><a:r><a:t>words</a:t></a:r></a:p></p:txBody></p:sp>"
    )
    assert extract_pptx_text(_deck(shape)) == ("Slide 1\nwords", [])


def test_a_slide_that_is_named_many_times_is_read_once() -> None:
    row = "<a:tr><a:tc><a:txBody><a:bodyPr/><a:p><a:r><a:t>words</a:t></a:r></a:p></a:txBody></a:tc></a:tr>"
    text, notes = extract_pptx_text(_deck(_table(row), copies=3))
    assert text == "Slide 1\nwords"
    assert notes[0] == "Slide 2 is the same as an earlier one and was not read again" and len(notes) == 2


# Web pages


def test_a_picture_kept_inside_a_page_does_not_cost_the_text_or_the_hidden_mark() -> None:
    picture = b"data:image/png;base64," + b"A" * 300_000
    page = (
        b"<p>before<img src='" + picture + b"'>middle</p>"
        b"<p data-a='" + picture + b"' hidden>secret</p>"
        b"<p style='background:url(" + picture + b"); display:none'>unseen</p>"
        b"<p style='background:url(" + picture + b")'>after</p>"
    )
    text, notes = extract_html_text(page)
    assert text == "beforemiddle\nafter"
    assert notes == ["2 hidden parts of this page were left out", "1 image was not read"]


@pytest.mark.parametrize("tag", [b"<p %s>", b"</p %s>", b"<p style='%s'>"])
def test_a_tag_with_thousands_of_attributes_is_refused(tag: bytes) -> None:
    with pytest.raises(ValueError, match="tag that is too long"):
        extract_html_text(b"<p>before</p>" + tag % (b"a:b; " * 50_000) + b"after")
    page = b"From: a@example.test\nContent-Type: text/html\n\n" + tag % (b"a:b; " * 50_000) + b"after"
    assert "An HTML part of this email could not be read" in extract_eml_text(page)[1]


def test_a_page_that_never_closes_its_tags_is_refused() -> None:
    with pytest.raises(ValueError, match="nests its tags too deeply"):
        extract_html_text(b"<b>" * 200_001 + b"x")


def test_what_does_not_end_is_not_read_again_for_every_piece(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(office_text, "_HTML_FEED_CHUNK_CHARS", 64)
    for opening, closing in ((b"<!--", b"-->"), (b"<script>", b"</script>"), (b"<img alt='", b"'>"), (b"<?", b">")):
        seconds, (text, _) = _seconds(extract_html_text, b"<p>before " + opening + b"x " * 400_000 + closing + b"after")
        assert text == "before after" and seconds < 1
