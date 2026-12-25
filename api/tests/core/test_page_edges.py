"""Running heads leave the text of a PDF page, and nothing else does."""

import time

import pytest
from app.core.page_edges import EDGE_LIST_TITLE, EdgeFinder, set_edges_apart
from app.core.pdf_pages import PdfPage

UPRIGHT = [1, 0, 0, 1, 0, 0]


class Sheet:
    rotation = 0

    class cropbox:
        bottom, height = 0, 800


def page(number: int, *lines: tuple, text: str | None = None) -> PdfPage:
    """Each line is (distance from the top, text), and may have a place from the left and a letter size."""
    finder = EdgeFinder(Sheet())
    for down, words, *rest in lines:
        left, size = (*rest, 60, 10)[:2] if len(rest) != 1 else (rest[0], 10)
        finder(words, UPRIGHT, [1, 0, 0, 1, left, 800 - down], None, size)
    return PdfPage(number, text if text is not None else "\n".join(line[1] for line in lines), edge_lines=finder.lines())


def body(start: int = 100, count: int = 40, left: int = 60, words: str = "words of the text go on in line") -> list[tuple]:
    return [(start + 12 * i, f"{words} {i}", left) for i in range(count)]


def test_a_head_and_a_page_number_leave_the_text_and_the_head_is_listed_once():
    pages = [page(n, (40, f"Harbour report 2024 {n}"), *body(), (760, str(n))) for n in range(1, 5)]
    set_edges_apart(pages)
    assert all(p.text.startswith("words of the text go on in line 0") for p in pages)
    assert EDGE_LIST_TITLE not in pages[0].text
    text, listed = pages[-1].text.split(EDGE_LIST_TITLE)
    assert text.rstrip().endswith("line 39")
    assert listed.strip() == "Pages 1-4: Harbour report 2024 1"


def test_one_page_is_enough_when_free_space_sets_the_line_apart():
    one = page(1, (40, "CERN/DG/RB 2002-338"), *body())
    set_edges_apart([one])
    assert one.text.startswith("words of") and one.text.endswith("Page 1: CERN/DG/RB 2002-338")


@pytest.mark.parametrize("lines", [
    [*body(40)],  # The text itself starts at the top.
    [(40, "The harbour in winter", 60, 16), *body()],  # Larger than the text: a title.
    [(300, "A line in the middle of the page"), *body(330, 30)],
])
def test_text_and_titles_stay(lines):
    one = page(1, *lines)
    before = one.text
    set_edges_apart([one])
    assert one.text == before


def test_a_heading_a_table_row_and_a_list_item_stay_even_when_they_come_back_on_every_page():
    for line in ("## Prices", "| Item | Price |", "- Mooring", "1. Mooring"):
        plain = line.strip("#|- 1.").replace(" | ", " ")
        pages = [page(n, (40, plain), *body(), text="\n".join([line, *(b[1] for b in body())])) for n in range(1, 6)]
        set_edges_apart(pages)
        assert all(p.text.startswith(line) for p in pages)


def test_in_a_long_document_a_line_that_comes_back_on_no_other_page_stays():
    pages = [page(n, *([(40, "Index")] if n == 3 else []), *body()) for n in range(1, 6)]
    set_edges_apart(pages)
    assert pages[2].text.startswith("Index")
    # Nor does it count that the same words stand elsewhere on another page.
    pages = [page(n, (40 + 15 * n, "Prices"), *body(150)) for n in range(1, 4)]
    set_edges_apart(pages)
    assert all(p.text.startswith("Prices") for p in pages)


def test_the_end_of_a_column_and_the_labels_of_a_form_stay():
    column = page(1, *body(60, 57), *body(66, 52, 330, "the other column says"))
    form = page(1, *body(60, 50), (690, "Preparer"), (700, "Name and address of the firm", 250), (712, "Use only"),
                (715, "Phone number", 250), (726, "Self-employed"), (729, "Number", 250))
    for one in (column, form):
        before = one.text
        set_edges_apart([one])
        assert one.text == before


def test_a_line_that_the_reader_marked_or_joined_is_still_known():
    one = page(1, (40, "Porto Alegre, 23"), (40, "40", 500), *body(),
               text="\n".join(["40 **| Porto Alegre, 23**", *(b[1] for b in body())]))
    set_edges_apart([one])
    assert one.text.startswith("words of") and "Page 1: 40 **| Porto Alegre, 23**" in one.text


def test_an_odd_page_changes_nothing_and_thousands_of_pages_stay_quick():
    class Odd:
        rotation = 90
        cropbox = Sheet.cropbox

    assert EdgeFinder(object()).lines() == [] and EdgeFinder(Odd()).lines() == []
    finder = EdgeFinder(Sheet())
    for i in range(30):
        finder("w", UPRIGHT, [1, 0, 0, float("nan"), 50, float("inf") if i % 2 else 700 - i], None, float("nan"))
    assert finder.lines() == []

    pages = [PdfPage(n, "a\nb", edge_lines=[("Head", 0.05 if n < 1500 else 0.1)] * 20) for n in range(3000)]
    pages[-1].edge_lines += [("Head", 0.12)] * 20
    began = time.perf_counter()
    set_edges_apart(pages)
    assert time.perf_counter() - began < 5
