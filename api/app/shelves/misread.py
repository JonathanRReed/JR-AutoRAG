"""What a program read from a picture, compared with what stands there: lines that are typed as well, and signs taken for others."""

from __future__ import annotations

import re
from collections.abc import Iterator
from difflib import SequenceMatcher
from itertools import pairwise

from .scanning import Line, Seen

# Lines that are typed as well


_WORD = re.compile(r"[^\W_]+")
# A number with all that belongs to it: -100 is not 100, and 1,000 is not 10.00.
_PART = re.compile(r"[-+(]*[$€£¥]?[-+]?\d(?:[\d.,:;/'-]*\d)?[%)]*|[^\W_]+")
_SHORT_PAGE = 600  # In letters. On a longer one, a line has to be the same to the letter.
_ALIKE = 0.85
_WORD_ALIKE = 0.75


class _Typed:
    def __init__(self, text: str) -> None:
        self.letters, starts, self._ends = "", [], set()
        self._words = _words_and_numbers(text)
        for word in self._words:
            starts.append(len(self.letters))
            self.letters += word
            self._ends.add(len(self.letters))
        self._starts = dict.fromkeys(starts)

    def holds(self, line: str) -> bool:
        """Whether these words stand together there. Letters can be misread, but another number is something new.

        Nor is a word more or less a misreading. With "not" in it, a line says the opposite.
        """
        read = _words_and_numbers(line)
        wanted = "".join(read)
        at = self.letters.find(wanted)
        while at >= 0:
            if at in self._starts and at + len(wanted) in self._ends:
                return True
            at = self.letters.find(wanted, at + 1)
        if len(self.letters) > _SHORT_PAGE or len(wanted) < 8:
            return False
        rows = (self._words[start:start + len(read)] for start in range(len(self._words) - len(read) + 1))
        return any(all(map(_misread, row, read)) and SequenceMatcher(None, "".join(row), wanted, autojunk=False).ratio() >= _ALIKE for row in rows)


def _words_and_numbers(text: str) -> list[str]:
    return _PART.findall(re.sub("[\u2010-\u2015\u2212]", "-", text.casefold()).replace("\u2019", "'"))


def _misread(typed: str, read: str) -> bool:
    """Whether this can be the same word with a letter or two taken for others. Short words are too much alike for that."""
    if typed == read:
        return True
    return (min(len(typed), len(read)) >= 4 and abs(len(typed) - len(read)) <= 1 and typed.isalpha() and read.isalpha()
            and SequenceMatcher(None, typed, read, autojunk=False).ratio() >= _WORD_ALIKE)


def beside(seen: Seen, typed: str) -> Seen:
    """What was read without the lines that are typed on the page, and without those that hold no letter and no digit."""
    page = _Typed(typed)
    parts: list[str] = []
    lines: list[Line] = []
    at = 0
    for line, after in pairwise([*seen.lines, Line(len(seen.text), 0, 0, 0, 0, 0)]):
        part = seen.text[line.start:after.start].strip("\n")
        if not re.search(r"[^\W_]|\u2588", part) or page.letters and _WORD.search(part) and page.holds(part):
            continue
        parts.append(part)
        lines.append(line._replace(start=at))
        at += len(part) + 1
    return seen._replace(text="\n".join(parts), lines=lines)


# Orders


_WORD_WITH_SIGNS = re.compile(r"(?<!\S)(?=\S*[^\W\d_])[\w|!]+")
_FOR_LETTERS = str.maketrans("10|!5", "lolis")


def as_meant(text: str) -> str:
    """The same words when digits and bars inside them are letters that were misread, and l and I were taken for each other."""

    def word(found: re.Match[str]) -> str:
        letters = found[0].translate(_FOR_LETTERS)
        letters = re.sub(r"(?<=[a-z])I(?![A-Z])", "l", letters)
        return re.sub(r"^l(?=[bcdfghjkmnpqrstvwxz])", "I", letters)

    return _WORD_WITH_SIGNS.sub(word, text)


# Personal data


# Each sign for one other, so that every place stays where it is.
_FOR_DIGITS = str.maketrans({sign: one for one, signs in {
    "0": "OoQD", "1": "lI|!i][", "2": "Zz", "4": "A", "5": "Ss$\u00a7", "6": "Gb", "8": "B", "9": "gq",
    "-": "\u2013\u2014\u2010\u2011\u2212_~\u00ac=", ".": ",;:\u00b7\u2022'\u2019\u2018`*", "(": "{", ")": "}"}.items() for sign in signs})
_SEPARATOR = "[-.]{0,2}"
_NUMBERS = [re.compile(f"(?=({pattern}))") for pattern in (
    rf"\d{{3}}{_SEPARATOR}\d{{2}}{_SEPARATOR}\d{{4}}",  # A social security number.
    rf"(?:\+?1{_SEPARATOR})?\(?\d{{3}}\)?{_SEPARATOR}\d{{3}}{_SEPARATOR}\d{{4}}",  # A phone number.
    r"[\d(<c\[]\d{3,4}[\d)>]?[-.]{0,2}\d{3}[-.]{0,2}\d{4}",  # The same, with its brackets read as other signs.
    rf"[3-6]\d{{3}}{_SEPARATOR}\d{{4}}{_SEPARATOR}\d{{4}}{_SEPARATOR}\d{{4}}|3[47]\d{{2}}{_SEPARATOR}\d{{6}}{_SEPARATOR}\d{{5}}",  # A card.
)]
_BIRTHDAY = re.compile(r"(?=(\d{1,2}[-./]\d{1,2}[-./](?:19|20)\d{2}))")
_BORN = re.compile(r"\b(?:b[o0]rn|b[il1]rth\w*|d[o0]b)\b", re.IGNORECASE)
_MAIL = re.compile(r"[\w.+-]{1,64}[ \t]?@[ \t]?[\w-]{1,64}(?:[ \t]?[.,][ \t]?[\w-]{1,64}){0,4}(?:[ \t]?[.,][ \t]?[a-z]{2,10}|[ \t](?:com|org|net|edu|gov|mil)\b)", re.IGNORECASE)
# An address on the net. It can be one for mail whose sign in the middle was misread.
_ADDRESS = re.compile(r"(?<!\S)(?:[\w-]+[._][^\s/]+[ \t])?(?!www|http)[^\s/]{4,}[., \t]+(?:com|org|net|edu|gov|mil)\b(?!/)", re.IGNORECASE)
_GROUPS = ([3, 2, 4], [3, 3, 4], [1, 3, 3, 4], [4, 3, 4], [5, 3, 4], [4, 4, 4, 4], [4, 6, 5])
_HARD = "-.()/"
_LONG_NUMBER = 7
_DATE_OR_MONEY = re.compile(r"[$\u20ac\u00a3]|\d{1,2}[/.-]\d{1,2}[/.-](?:\d\d){1,2}(?!\S)|(?:19|20)\d\d-(?:19|20)?\d\d(?!\S)")
_TOKEN = re.compile(r"\S+")


def mask_misread(text: str, doubtful: list[tuple[int, int]]) -> str:
    """Mask personal data also when letters stand for digits in it or blanks inside. ``doubtful``: where the reader was unsure.

    A long number or an address there is masked too, because nobody can say what it is.
    """
    spans = [*((start, end) for start, end, sure in _numbers(text) if sure), *(found.span() for found in _MAIL.finditer(text))]
    perhaps = [*((start, end) for start, end, sure in _numbers(text) if not sure), *_long_numbers(text), *(found.span() for found in _ADDRESS.finditer(text))]
    spans += [(start, end) for start, end in perhaps if any(first < end and start < last for first, last in doubtful)]
    signs = list(text)
    for start, end in spans:
        signs[start:end] = ["\u2588" if not sign.isspace() else sign for sign in signs[start:end]]
    return "".join(signs)


def _numbers(text: str) -> Iterator[tuple[int, int, bool]]:
    """Places, and whether that is surely one number."""
    form = text.translate(_FOR_DIGITS)
    places = [at for at, sign in enumerate(form) if sign not in " \t\xa0\u2009\u202f"]
    close = "".join(form[at] for at in places)
    for pattern in (*_NUMBERS, _BIRTHDAY):
        for found in pattern.finditer(close):
            first, last = found.start(1), found.end(1) - 1
            start, end = places[first], places[last] + 1
            if start and form[start - 1].isalnum() or end < len(form) and form[end].isalnum():
                continue
            digits = [at for at in places[first:last + 1] if form[at].isdigit()]
            if 2 * sum(text[at].isdigit() for at in digits) < len(digits):
                continue  # Rather a word.
            if pattern is _BIRTHDAY:
                if _BORN.search(text, max(0, start - 40), end + 20):
                    yield start, end, True
            elif [len(part) for part in re.findall(r"\d+", form[start:end])] in _GROUPS:  # Else they are numbers beside each other, or of another kind.
                yield start, end, any(sign in _HARD for sign in found[1]) or not all(text[at].isdigit() for at in digits)


def _long_numbers(text: str) -> Iterator[tuple[int, int]]:
    form = text.translate(_FOR_DIGITS)
    runs: list[list[int]] = []
    for word in _TOKEN.finditer(text):
        start, end = word.span()
        digits = [at for at in range(start, end) if form[at].isdigit()]
        if not any(text[at].isdigit() for at in digits) or 2 * sum(sign.isdigit() or sign in "-.()/+" for sign in form[start:end]) <= end - start:
            continue
        if runs and "\n" not in text[runs[-1][1]:start] and start - runs[-1][1] <= 2 and (form[runs[-1][1] - 1] in "-)" or form[start] in "-("):
            runs[-1][1] = end
        else:
            runs.append([start, end])
    for start, end in runs:
        if len(re.sub(r"[^\d./()+-]", "", form[start:end]).strip("./()-")) >= _LONG_NUMBER and not _DATE_OR_MONEY.match(text, start):
            yield start, end
