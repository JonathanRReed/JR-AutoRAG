"""Tables read again from the places of the words."""

from __future__ import annotations

import json
import random
import time
from collections import Counter

import pytest

from app.core.page_tables import (
    TableArea,
    Word,
    _bare,
    find_tables,
    parse_table_areas,
    parse_words,
    repair_page_tables,
    repair_tables,
)


def line(top: float, *pieces: tuple[float, str], size: float = 10.0) -> list[Word]:
    """Words on one line. Each piece starts at its place, a letter is half as wide as high, a space a quarter."""
    words = []
    for left, text in pieces:
        for word in text.split():
            words.append(Word(left, top, left + len(word) * size / 2, top + size, word))
            left += len(word) * size / 2 + size / 4
    return words


def area(words: list[Word], ruled: bool = False) -> TableArea:
    return TableArea(
        min(w.left for w in words), min(w.top for w in words), max(w.right for w in words), max(w.bottom for w in words),
        ruled,
    )


CLOSE = [
    *line(0, (0, "Data set"), (64, "n"), (92, "m"), (120, "Ratio")),
    *line(12, (0, "Cancer"), (60, "3.9k"), (84, "217"), (120, "1.14")),
    *line(24, (0, "Amazon"), (60, "500k"), (84, "10k"), (120, "1.76")),
    *line(36, (0, "Muscle"), (60, "220k"), (84, "22k"), (120, "2.47")),
]
JOINED = "| Data set | n | m Ratio |\n| --- | --- | --- |\n| Cancer | 3.9k 217 | 1.14 |\n| Amazon 500k 10k |  | 1.76 |\n| Muscle | 220k 22k | 2.47 |"


def test_columns_that_stand_close_together_are_told_apart():
    repaired = repair_tables(f"Before.\n\n{JOINED}\n\nAfter.", CLOSE, [area(CLOSE)])
    assert repaired.split("\n\n")[1].splitlines() == [
        "| Data set | n | m | Ratio |",
        "| --- | --- | --- | --- |",
        "| Cancer | 3.9k | 217 | 1.14 |",
        "| Amazon | 500k | 10k | 1.76 |",
        "| Muscle | 220k | 22k | 2.47 |",
    ]
    assert repaired.startswith("Before.\n\n|") and repaired.endswith("|\n\nAfter.")


def test_a_table_read_from_drawn_lines_stays():
    assert repair_tables(JOINED, CLOSE, [area(CLOSE, ruled=True)]) == JOINED


def test_a_table_the_reader_missed_is_put_together_from_its_pieces():
    words = [
        *line(0, (0, "Revenue rose in both of the periods that this report is about, as the figures show.")),
        *line(30, (0, "Q3"), (100, "$448"), (150, "$427")),
        *line(42, (0, "9 Months"), (100, "$1,298"), (150, "$1,263")),
        *line(54, (0, "Q3 last"), (100, "0.84"), (150, "0.74")),
    ]
    text = "Revenue rose in both of the periods that this report is about, as the figures show.\n\n**Q3** $448 $427\n\n9 Months $1,298\n\n$1,263 Q3 last\n\n0.84 0.74"
    assert repair_tables(text, words, []).split("\n\n") == [
        "Revenue rose in both of the periods that this report is about, as the figures show.",
        "| Q3 | $448 | $427 |\n| --- | --- | --- |\n| 9 Months | $1,298 | $1,263 |\n| Q3 last | 0.84 | 0.74 |",
    ]


def test_a_cell_over_several_lines_is_one_cell():
    words = []
    for k, (name, first, second) in enumerate(
        [("VA", "Light", "perception"), ("Pupils", "Slow", "reaction"), ("Fields", "Central", "scotoma")]
    ):
        words += line(k * 40, (0, name), (60, first), (160, "Normal")) + line(k * 40 + 11, (60, second), (160, "finding"))
    table = find_tables(words)[0][0]
    assert table == [
        ["VA", "Light perception", "Normal finding"],
        ["Pupils", "Slow reaction", "Normal finding"],
        ["Fields", "Central scotoma", "Normal finding"],
    ]


def test_numbers_under_each_other_stay_rows_when_groups_have_space_between_them():
    words = []
    for k, top in enumerate((0, 11, 30, 41, 60, 71)):
        words += line(top, (0, f"Row{k}"), (60, str(k * 11)), (120, str(k * 7)))
    assert len(find_tables(words)[0][0]) == 6


TEXT = "the study shows that people who walk to work every day feel better than those who drive a car"


@pytest.mark.parametrize("columns", [1, 2, 3])
def test_running_text_in_columns_is_no_table(columns):
    words = []
    for row in range(14):
        words += line(row * 12, *((k * 260, TEXT[(row * 3) % 20 : (row * 3) % 20 + 60]) for k in range(columns)))
    assert find_tables(words) == []


def test_lists_and_references_are_no_tables():
    bullets = [w for k in range(8) for w in line(k * 12, (0, "•"), (12, f"Choose one of the courses {k}"))]
    refs = [w for k in range(8) for w in line(k * 12, (0, f"[{k}]"), (30, TEXT[:50]), (320, f"[{k + 40}]"), (350, TEXT[:52]))]
    assert find_tables(bullets) == [] and find_tables(refs) == []


def test_a_table_beside_running_text_is_found_without_the_text():
    words = []
    for k in range(9):
        words += line(k * 12, (0, TEXT[:50]))
    for k in range(2, 7):
        words += line(k * 12, (300, f"Fall{k}"), (360, str(k * 3)), (400, str(k * 5)))
    found = find_tables(words)
    assert len(found) == 1 and found[0][0][0] == ["Fall2", "6", "10"]


def test_a_sentence_over_several_columns_is_not_cut():
    words = [
        *line(0, (0, "ENGL 616"), (80, "Teaching of Reading"), (220, "3")),
        *line(12, (0, "ENGL 617"), (80, "Teaching of Writing"), (220, "3")),
        *line(24, (0, "ENGL 618"), (80, "Teaching of Speaking"), (220, "3")),
        *line(36, (0, "Students take three credits of workshops"), (220, "9")),
        *line(48, (0, "ENGL 619"), (80, "Practice"), (220, "3")),
    ]
    row = find_tables(words)[0][0][3]
    assert sorted(cell for cell in row if cell) == ["9", "Students take three credits of workshops"]


def test_nothing_changes_when_the_words_do_not_match_the_text():
    other = JOINED.replace("217", "218")
    assert repair_tables(other, CLOSE, [area(CLOSE)]) == other
    assert repair_tables(JOINED, [], []) == JOINED
    code = "```\n" + JOINED + "\n```"
    assert repair_tables(code, CLOSE, []) == code


def test_a_sign_that_splits_cells_in_markdown_is_kept_as_a_sign():
    words = [w for k in range(4) for w in line(k * 12, (0, f"a|b{k}"), (60, str(k)), (100, str(k + 4)))]
    text = "\n\n".join(f"a|b{k} {k} {k + 4}" for k in range(4))
    assert repair_tables(text, words, []).splitlines()[0] == "| a\\|b0 | 0 | 4 |"


def test_no_letter_comes_or_goes_on_random_pages():
    chance = random.Random(7)
    for _ in range(150):
        words = [
            Word(x, y, x + chance.uniform(1, 60), y + chance.uniform(4, 14), chance.choice(["12", "Total", "a|b", "-", "é", "3.9k"]))
            for x, y in ((chance.uniform(0, 500), chance.choice(range(0, 400, 12))) for _ in range(chance.randrange(6, 90)))
        ]
        words.sort(key=lambda w: (w.top, w.left))
        cut = sorted(chance.sample(range(1, len(words)), 3))
        text = "\n\n".join(" ".join(w.text for w in words[a:b]) for a, b in zip([0, *cut], [*cut, len(words)], strict=True))
        assert Counter(_bare(repair_tables(text, words, [area(words[:9])]))) == Counter(_bare(text))


def test_a_crowded_page_is_left_alone_quickly():
    words = [Word(x * 3.0, y * 3.0, x * 3.0 + 2, y * 3.0 + 2, "1") for x in range(70) for y in range(70)]
    text = " ".join(w.text for w in words)
    start = time.monotonic()
    assert repair_tables(text, words, []) == text
    assert time.monotonic() - start < 2


def test_pages_after_the_time_is_up_stay_as_they_are():
    pages = {1: JOINED, 2: JOINED}
    given = {1: CLOSE, 2: CLOSE}, {1: [area(CLOSE)], 2: [area(CLOSE)]}
    assert repair_page_tables(pages, *given, until=0.0) == pages
    assert repair_page_tables(pages, *given, until=time.monotonic() + 60)[2] != JOINED


@pytest.mark.parametrize(
    "bad",
    [b"", b"not json", b"[]", b"{}", b'{"page":1}', b'{"page":1,"words":[{"text":"a"}]}', b'{"page":1,"words":[{"text":"a","bbox":[1,2,3]}]}',
     b'{"page":1,"words":[{"text":"a","bbox":[1,2,3,NaN]}]}', b'{"page":1,"words":[{"text":"a","bbox":[1,2,3,1e999]}]}',
     b'{"page":1,"words":[{"text":7,"bbox":[1,2,3,4]}]}', b"[" * 100_000],
)
def test_odd_places_are_left_out(bad):
    assert parse_words(bad) == {} and parse_table_areas(bad) == {}


def test_places_are_read():
    page = {"page": 3, "words": [{"text": "a", "bbox": [1, 2, 3, 4]}]}
    assert parse_words(json.dumps(page).encode()) == {3: [Word(1.0, 2.0, 3.0, 4.0, "a")]}
    table = {"blocks": [{"kind": "table", "method": "lattice", "region": {"page": 3, "rect": [1, 2, 3, 4]}}, {"kind": "para"}]}
    assert parse_table_areas(json.dumps(table).encode()) == {3: [TableArea(1.0, 2.0, 3.0, 4.0, True)]}
