"""The work and memory that reading one file may take. Every size here is small, so a missing limit fails and harms nothing."""

from __future__ import annotations

import io
import re
import time
import zipfile

import pytest
from pptx import Presentation
from pptx.slide import NotesSlide

from app.core import archive_safety, office_text
from app.core.archive_safety import UnsafeArchiveError
from app.core.office_text import _decode_raw_header, extract_eml_text, extract_html_text, extract_pptx_text, extract_xlsx_text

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
    (b"From: a@example.test\nSubject: Offer " + WORD * 6_000 + b"\n\nBody", "Subject header", "Subject: Offer word"),
    (b"From: a@example.test\nTo: " + WORD + b"b@example.test, " * 7_000 + b"\nSubject: x\n\nBody", "To header", "b@example.test, b@example.test"),
    (b"From: a@example.test\nCc: " + WORD + b"b@example.test, " * 7_000 + b"\nSubject: x\n\nBody", "Cc header", "b@example.test, b@example.test"),
    (b"From: Ann <a@example.test>, " + b"b@example.test, " * 900 + b"\nSubject: x\n\nBody", "From header", "From: Ann <a@example.test>"),
    (b"From: a@example.test\nContent-Type: text/plain; charset=utf-8" + b"; a=b" * 2500 + b"\n\nBody", "long header", "Body"),
    (b"From: a@example.test\nContent-Disposition: attachment; filename=" + b"a " * 6000 + b"\n\nBody", "long header", "From:"),
    (b"From: a@example.test\nContent-Type: message/rfc822\n\nSubject: Inner " + WORD * 6_000 + b"\n\nBody", "Subject header", "Subject: Inner word"),
], ids=["subject", "to", "cc", "from", "content type", "file name", "forwarded"])
def test_a_very_long_email_header_is_shortened_and_said_so(mail: bytes, note: str, kept: str) -> None:
    text, notes = extract_eml_text(mail)
    assert kept in text
    assert any(note in line and "shortened" in line for line in notes)
    longest = office_text.MAX_EML_PLAIN_HEADER_CHARS if note[:2] in {"Su", "To", "Cc"} else office_text.MAX_EML_HEADER_CHARS
    assert max(map(len, text.splitlines())) <= longest + 10


@pytest.mark.parametrize("name", ["Person %d", "=?utf-8?q?Ren=C3=A9?= %d"])
def test_a_mail_to_thousands_of_people_names_them_all(name: str) -> None:
    people = [(name % i + f" <person{i}@example.test>").encode() for i in range(1_800)]
    mail = b"From: a@example.test\nTo: " + b",\n ".join(people) + b"\nSubject: " + b"very " * 2_000 + b"long\n\nBody"
    seconds, (text, notes) = _seconds(extract_eml_text, mail)
    assert all(f"{name.replace('=?utf-8?q?Ren=C3=A9?=', 'René') % i} <person{i}@example.test>" in text for i in range(1_800))
    assert "very long" in text and notes == [] and seconds < 2


def test_a_list_of_people_is_not_cut_inside_an_address() -> None:
    people = b", ".join(b"Person %d <person%d@example.test>" % (i, i) for i in range(4_000))
    text, notes = extract_eml_text(b"From: a@example.test\nTo: " + people + b"\n\nBody")
    assert re.search(r"Person (\d+) <person\1@example\.test>$", text.splitlines()[1])
    assert notes == ["A very long To header of this email was shortened"]


def test_a_long_header_that_is_not_read_costs_nothing_and_says_nothing() -> None:
    mail = b"From: a@example.test\nX-Checked-By: " + b"a@example.test; " * 40_000 + b"\nSubject: x\n\nBody"
    seconds, (text, notes) = _seconds(extract_eml_text, mail)
    assert text.endswith("Body") and notes == [] and seconds < 1


def _mail_with(part: bytes, count: int) -> bytes:
    parts = b"".join(b"--B\n" + part % i + b"\n" for i in range(count))
    return b"From: a@example.test\nContent-Type: multipart/mixed; boundary=B\n\n" + parts + b"--B--\n"


@pytest.mark.parametrize("part", [
    b"Content-Type: text/plain; charset=utf-8; name=%d" + b"; a=b" * 1500 + b"\n\nx",
    b"Content-Type: text/plain\nContent-Disposition: attachment; filename=%d" + b"a" * 7500 + b"\n\nx",
], ids=["content types", "file names"])
def test_all_headers_of_an_email_share_one_limit(part: bytes) -> None:
    seconds, _ = _seconds(extract_eml_text, _mail_with(part, 40))
    assert seconds < 3
    with pytest.raises(ValueError, match="too many long headers"):
        extract_eml_text(_mail_with(part, 600))


def test_the_more_long_headers_an_email_has_the_shorter_they_are_cut() -> None:
    text, notes = extract_eml_text(_mail_with(b"Content-Type: message/rfc822\n\nFrom: %d =?utf-8?q?a?= " + b"word " * 1500 + b"\n\nbody", 400))
    senders = [line for line in text.splitlines() if line.startswith("From:")][1:]
    assert len(senders) == 400 and text.count("body") == 400
    assert len(senders[0]) > 7_000 and len(senders[-1]) <= 210
    assert "A very long From header of this email was shortened" in notes


def test_mail_forwarded_to_many_people_many_times_is_read() -> None:
    people = b", ".join(b"Person %d <person%d@example.test>" % (i, i) for i in range(130))
    text, _ = extract_eml_text(_mail_with(b"Content-Type: message/rfc822\n\nTo: first%d@example.test, " + people + b"\n\nbody", 60))
    assert text.count("body") == 60 and "Person 129" in text


def test_a_header_that_ends_the_standard_reader_does_not_cost_the_mail() -> None:
    for name in (b"Content-Disposition", b"To", b"Content-Type"):
        text, _ = extract_eml_text(b"From: a@example.test\n" + name + b": " + b"(" * 3_000 + b"\n\nbody")
        assert text.startswith("From: a@example.test")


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
    # What stands inside another element than the sheet is kept until that ends, so it counts together.
    for sheet in ("<row>" + "<c/>" * 501 + "</row>", "<x>" + "<y/>" * 501 + "</x>", "<x>" + "<row><c/></row>" * 300 + "</x>"):
        with pytest.raises(UnsafeArchiveError, match="too much content"):
            extract_xlsx_text(_workbook(sheet))


def test_what_stands_under_a_longer_namespace_counts_for_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(archive_safety, "MAX_XML_TREE_NODES", 2_000)

    def book(length: int) -> bytes:
        names = " ".join(f'p:a{i}=""' for i in range(1_000))
        return _changed(_workbook("<row/>"), **{"xl__sharedStrings.xml": f'<sst xmlns="{MAIN}" xmlns:p="{"u" * length}" {names}/>'})

    extract_xlsx_text(book(80))
    with pytest.raises(UnsafeArchiveError, match="too much content"):
        extract_xlsx_text(book(110))


def test_a_sheet_with_too_many_different_names_is_refused() -> None:
    def cells(count: int, cell: str) -> str:
        return "<row><c><v>7</v></c>" + "".join(cell.format(i) for i in range(count)) + "</row>"

    for cell in ('<c a{}=""/>', "<c{}/>"):
        assert extract_xlsx_text(_workbook(cells(9_000, cell)))[0] == "Sheet: S1\n7"
    for sheet in (cells(11_000, '<c a{}=""/>'), cells(11_000, "<c{}/>"), "<row " + " ".join(f'a{i}=""' for i in range(11_000)) + "/>"):
        with pytest.raises(UnsafeArchiveError, match="too much content"):
            extract_xlsx_text(_workbook(sheet))


def test_looking_for_a_long_namespace_takes_time_with_the_length_of_the_part() -> None:
    part = "<x><!--" + ("xmlns:" * 33 + " ") * 40_000 + "--></x>"
    seconds, _ = _seconds(extract_xlsx_text, _changed(_workbook("<row/>"), **{"docProps__app.xml": part}))
    assert seconds < 2


@pytest.mark.parametrize("encoding", ["koi8-r", "euc-kr", "gb2312", "big5", "shift_jis"])
def test_a_part_in_a_national_encoding_is_accepted(encoding: str) -> None:
    part = f'<?xml version="1.0" encoding="{encoding}"?><a>x</a>'
    assert extract_xlsx_text(_changed(_workbook("<row><c><v>7</v></c></row>"), **{"customXml__item1.xml": part}))[0] == "Sheet: S1\n7"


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


def _changed(content: bytes, **parts: str | bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        old = {info.filename: archive.read(info) for info in archive.infolist()}
    return _zip({**old, **{name.replace("__", "/"): data for name, data in parts.items()}})


def test_a_very_long_namespace_is_refused_wherever_it_stands() -> None:
    root = '<x xmlns{}="' + "u" * 60_000 + '"><a/></x>'
    for name in ("[Content_Types].xml", "xl__sharedStrings.xml", "xl__worksheets__s0.xml", "xl__worksheets___rels__s0.xml.rels", "docProps__app.xml"):
        for spaces, prefix in (("", ""), ("", ":p"), (" " * 900, ""), ("", ":" + "p" * 900)):
            with pytest.raises(UnsafeArchiveError, match="namespace that is too long"):
                extract_xlsx_text(_changed(_workbook("<row/>"), **{name: root.format(prefix + spaces)}))
    # Also when it begins at the end of one piece of the scan.
    late = "<x>" + " " * (archive_safety.XML_SCAN_CHUNK_BYTES - 20) + '<a xmlns="' + "u" * 400 + '"/></x>'
    with pytest.raises(UnsafeArchiveError, match="namespace that is too long"):
        extract_xlsx_text(_changed(_workbook("<row/>"), **{"docProps__app.xml": late}))


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_a_long_namespace_in_two_byte_text_is_refused_whatever_letters_stand_around_it(encoding: str) -> None:
    long = "u" * 400
    names = (f':a\u0120="{long}"', f'="{("u" * 100 + chr(0x122)) * 4}"', f'="{("u" * 100 + chr(0x13C)) * 4}"', f"='{('u' * 100 + chr(0x127)) * 4}'")
    for start in ("", "\n"):
        for name in names:
            part = f"{start}<x xmlns{name}/>".encode(encoding)
            with pytest.raises(UnsafeArchiveError, match="namespace that is too long"):
                extract_xlsx_text(_changed(_workbook("<row/>"), **{"xl__styles.xml": part}))
        # Also when it begins at the end of one piece of the scan.
        late = f"{start}<x>{' ' * (archive_safety.XML_SCAN_CHUNK_BYTES // 2 - 30)}<a xmlns{names[0]}/></x>".encode(encoding)
        with pytest.raises(UnsafeArchiveError, match="namespace that is too long"):
            extract_xlsx_text(_changed(_workbook("<row/>"), **{"xl__styles.xml": late}))
    honest = "<x>\u0120\u0122\u013c <!-- \u0127 --></x>".encode(encoding)
    assert extract_xlsx_text(_changed(_workbook("<row><c><v>7</v></c></row>"), **{"docProps__app.xml": honest}))[0] == "Sheet: S1\n7"


def test_a_part_in_an_encoding_that_hides_its_elements_is_refused() -> None:
    for start in ("<?xml version='1.0' encoding='UTF-7'?><x/>", "<?xml version='1.0'" + " " * 70_000 + "encoding='UTF-7'?><x/>", "+ADw-x/>"):
        with pytest.raises(UnsafeArchiveError, match="unusual text encoding"):
            extract_xlsx_text(_changed(_workbook("<row/>"), **{"xl__styles.xml": start}))
    for start in ("<?xml version='1.0' encoding='utf-8' standalone='yes'?><x/>", "\ufeff<x/>", "\n<x/>"):
        assert extract_xlsx_text(_changed(_workbook("<row/>"), **{"docProps__a.xml": start.encode("utf-16"), "docProps__b.xml": start}))


def test_parts_beside_a_sheet_count_and_are_read_once_however_they_are_spelled(monkeypatch: pytest.MonkeyPatch) -> None:
    rels = '<Relationships>' + "<a/>" * 3_000 + "".join(
        f'<Relationship Id="d{i}" Type="{RELS}/drawing" Target="../{"drawings/d.xml" if i % 2 else "Drawings/d.xml"}"/>' for i in range(200)
    ) + "</Relationships>"
    book = _changed(_workbook("<row/>"), **{"xl__worksheets___rels__s0.xml.rels": rels, "xl__drawings__d.xml": "<d><t>words</t></d>"})
    opened: list[str] = []
    real_open = zipfile.ZipFile.open
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda self, name, *a, **k: (opened.append(getattr(name, "filename", name)), real_open(self, name, *a, **k))[1])
    assert extract_xlsx_text(book)[1] == ["Sheet S1 has text boxes that were not read"]
    assert opened.count("xl/drawings/d.xml") == 2  # once for the check, once to read it
    monkeypatch.setattr(archive_safety, "MAX_XML_TREE_NODES", 2_000)
    with pytest.raises(UnsafeArchiveError, match="too much content"):
        extract_xlsx_text(book)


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


def test_an_empty_cell_of_a_slide_is_left_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    from pptx.oxml.table import CT_TableCell

    monkeypatch.setattr(CT_TableCell, "get_or_add_txBody", lambda _: pytest.fail("the slide was changed"))
    assert extract_pptx_text(_deck(_table("<a:tr>" + "<a:tc/>" * 3 + "</a:tr>")))[0] == "Slide 1"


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


def test_notes_that_all_slides_share_are_looked_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    deck = Presentation()
    for _ in range(3):
        deck.slides.add_slide(deck.slide_layouts[6]).notes_slide  # noqa: B018 (this makes the notes page)
    deck.save(buffer)
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
        rels = {n: archive.read(n) for n in archive.namelist() if n.startswith("ppt/slides/_rels/")}
    shared = {name: re.sub(rb"notesSlide\d+\.xml", b"notesSlide1.xml", data) for name, data in rels.items()}
    content = _changed(buffer.getvalue(), **shared)
    reads = []
    real = NotesSlide.notes_text_frame
    monkeypatch.setattr(NotesSlide, "notes_text_frame", property(lambda self: (reads.append(1), real.fget(self))[1]))
    extract_pptx_text(content)
    assert len(reads) == 1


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


def test_text_inside_nested_tables_is_tidied_once() -> None:
    text, _ = extract_html_text(b"<table><tr><td>" * 32 + b"a\n" * 5_000 + b"</td></tr></table>" * 32)
    assert text == ("a " * 5_000).strip()
    assert office_text._clean_inline(text) is text  # Each table around it cleans it again, so that must cost nothing.


def test_a_page_that_never_closes_its_tags_is_refused() -> None:
    with pytest.raises(ValueError, match="nests its tags too deeply"):
        extract_html_text(b"<b>" * 200_001 + b"x")


def test_a_page_with_very_many_tags_is_read_up_to_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(office_text, "MAX_HTML_TAGS", 100, raising=False)
    text, notes = extract_html_text(b"<p>first</p>" + b"<p></p>" * 60 + b"<p>last</p>")
    assert text == "first" and notes == [office_text.BUDGET_EXCEEDED_NOTE]


def test_what_does_not_end_is_not_read_again_for_every_piece(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(office_text, "_HTML_FEED_CHUNK_CHARS", 64)
    for opening, closing in ((b"<!--", b"-->"), (b"<script>", b"</script>"), (b"<img alt='", b"'>"), (b"<?", b">")):
        seconds, (text, _) = _seconds(extract_html_text, b"<p>before " + opening + b"x " * 400_000 + closing + b"after")
        assert text == "before after" and seconds < 1


@pytest.mark.parametrize(("folded", "read"), [
    ("Hello\n =?utf-8?q?Ren=C3=A9?=\n world", "Hello René world"),
    ("=?utf-8?q?Ren=C3=A9?=\r\n <r@example.test>", "René <r@example.test>"),
    ("Alice <a@example.test>,\n =?utf-8?b?UmVuw6k=?= <r@example.test>", "Alice <a@example.test>, René <r@example.test>"),
    ("=?utf-8?q?Ren=C3?=\n =?utf-8?q?=A9_and?= Bo", "René and Bo"),  # One letter over two words, with no space between them.
    ("=?utf-8?q?a?= =?iso-8859-1?q?=E9?=", "aé"),
    ("=?utf-8?q?What??= =?UTF-8*en?Q?_now=3F?=", "What? now?"),
    ("=?utf-8?q??=x", "x"), ("a =?utf-8?b?!?= b", "a b"), ("=?utf-8?q?open", "=?utf-8?q?open"), ("1 =? 2 ?= 3", "1 =? 2 ?= 3"),
    ("Ren\udcc3\udca9 Bo", "René Bo"),
])
def test_a_long_folded_header_reads_like_a_short_one(folded: str, read: str):
    assert _decode_raw_header(folded) == read
    if "\udcc3" not in folded:
        long = extract_eml_text(f"From: a@b.test\nSubject: {folded}\n {'x ' * 4_500}\n\nBody".encode())[0]
        assert f"Subject: {read} x x" in long


def test_a_header_of_many_short_lines_takes_no_long_time():
    one = b"=?a?q?a?=\r" + b"a\r" * 49_480 + b"\n"
    mail = b"From: a@b.test\n" + b"".join(b"To: %d\r" % i + one for i in range(20)) + b"\nBody"
    began = time.perf_counter()
    extract_eml_text(mail)
    assert time.perf_counter() - began < 1.5


def test_a_row_with_very_many_attributes_is_refused():
    cell = "<c " + " ".join(f'a{n}="12"' for n in range(500)) + "/>"
    with pytest.raises(UnsafeArchiveError, match="too much content"):
        extract_xlsx_text(_workbook(f"<row>{cell * 420}</row>"))
