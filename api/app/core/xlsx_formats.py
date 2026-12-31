"""Read the parts of Excel number formats that change the meaning of a value."""

from __future__ import annotations

import datetime
import math
import operator
import re
import unicodedata
import xml.etree.ElementTree as ET
from decimal import Decimal
from typing import NamedTuple

# A semicolon inside a literal is printed, not a section break.
_TOKEN = re.compile(r'"[^"]*"|\\.|[_*].|\[[^]]*\]|[0#?,.]+|.', re.S)
_CONDITION = re.compile(r'\[(<=|>=|<>|=|<|>)([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)\]')
_COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "=": operator.eq, "<>": operator.ne}
_ELAPSED = re.compile(r"\[(?:hh?|mm?|ss?|ช|น|ท)\]", re.I)
_DATE = re.compile(r"(?:[ymdhsegbว ดปชนท年月日時时分秒년월일시분초]|am/pm|a/p|[12:/.,\-]|\.0+)+", re.I)
_PRINTED_MINUS = re.compile(r"^\s*[-−–]\s*|[-−–]\s*$")  # In quotes or escaped; a bare one is left out.
_NUMBER = re.compile(r"[#0?,]+(?:\.[#0?]*,*)?|\.[#0?]+,*")


class _Section(NamedTuple):
    prefix: str = ""
    suffix: str = ""
    grouped: bool = False
    places: int = 0
    date: str = ""
    hidden: bool = False
    condition: tuple[str, float] | None = None


Styles = dict[int, tuple[_Section, ...]]
_PLAIN = _Section()


def _section(tokens: list[str]) -> _Section:
    before, after = "", ""
    pattern = bare = ""
    condition = None
    percent = elapsed = split_number = False
    for token in tokens:
        start = token[0]
        if start in "_*":
            continue
        if start == "[":
            if match := _CONDITION.fullmatch(token):
                condition = match[1], float(match[2])
            elif _ELAPSED.fullmatch(token):
                elapsed = True
            elif token.startswith("[$"):
                token = token[2:-1].partition("-")[0]
                if pattern:
                    after += token
                else:
                    before += token
            continue
        if start == '"':
            token = token[1:-1]
        elif start == "\\":
            token = token[1:]
        else:
            bare += token
            if start in "0#?.@":
                if not pattern:
                    pattern = token
                    continue
                split_number = True
            if start == "%":
                percent = True
            if start in "()-+":
                continue
        if pattern:
            after += token
        else:
            before += token

    if elapsed:
        return _Section(date="elapsed", condition=condition)
    # Without a place for a digit, these letters can only be a date, whatever stands between them.
    if _DATE.fullmatch(bare) and any(c.isalpha() for c in bare) or not pattern and re.search("[ymdhs]", bare, re.I):
        clock = re.search("[hsชนท]", bare, re.I) and not re.search("[ydปว]", bare, re.I)
        return _Section(date="time" if clock else "date", condition=condition)
    if not pattern.strip("?"):
        # Accounting formats often print a dash and reserve two spaces for cents at zero.
        currency = before.strip().removesuffix("-").rstrip()
        if len(currency) == 1 and unicodedata.category(currency) == "Sc":
            return _Section(currency, condition=condition)
        if re.fullmatch("[A-Z]{3}", currency):
            return _Section(currency + " ", condition=condition)
        if not pattern or before.endswith("-"):
            return _Section(hidden=not (bare + before + after).strip(), condition=condition)
    if pattern == "@":
        return _Section(before, after, condition=condition)
    if split_number or not _NUMBER.fullmatch(pattern) or re.search(r'[a-zA-Z@"/\\\[\]]', bare):
        return _Section(condition=condition)
    # Commas between digits group thousands. Those after the last integer or fractional digit scale the value.
    integer, _, fraction = pattern.partition(".")
    digits = integer.rstrip(",")
    commas = len(integer) - len(digits) + len(fraction) - len(fraction.rstrip(","))
    if before.endswith("(") and after.startswith(")"):
        before, after = before[:-1], after[1:]
    return _Section(before.lstrip(), after.rstrip(), "," in digits, 2 * percent - 3 * commas, condition=condition)


def _sections(code: str) -> tuple[_Section, ...]:
    sections = []
    tokens: list[str] = []
    for token in _TOKEN.findall(code):
        if token == ";":
            sections.append(_section(tokens))
            tokens.clear()
        else:
            tokens.append(token)
    sections.append(_section(tokens))
    return tuple(sections) if len(sections) <= 4 else (_PLAIN,)


def styles(raw: bytes) -> Styles:
    from openpyxl.styles.numbers import BUILTIN_FORMATS

    codes = dict(BUILTIN_FORMATS)
    # Regional built-ins omitted from openpyxl, and the accounting format with cents.
    codes.update(dict.fromkeys((*range(27, 37), *range(50, 59), *range(71, 75), 77, 81), "yyyy-mm-dd"))
    codes.update(dict.fromkeys((32, 33, 75, 76, 78, 80), "hh:mm:ss"))
    codes[42] = codes[44] = '"$"#,##0'
    codes.update({61: codes[3], 62: codes[4], 67: codes[9], 68: codes[10], 79: codes[46]})
    root = ET.fromstring(raw)
    for fmt in root.iterfind("{*}numFmts/{*}numFmt"):
        code = fmt.get("formatCode") or ""
        codes[int(fmt.get("numFmtId", ""))] = code if len(code) <= 255 else "General"
    result = {}
    parsed = {}
    for i, xf in enumerate(root.iterfind("{*}cellXfs/{*}xf")):
        code = codes.get(int(xf.get("numFmtId") or 0))
        if code is not None and code != "General":
            if code not in parsed:
                parsed[code] = _sections(code)
            parts = parsed[code]
            if parts != (_PLAIN,):
                result[i] = parts
    return result


def section(parts: tuple[_Section, ...], number: float) -> _Section:
    if parts[0].condition or len(parts) > 1 and parts[1].condition:
        for index, part in enumerate(parts[:3]):
            if not part.condition:
                if index == 0 and number < 0:
                    continue
                return part
            op, threshold = part.condition
            if _COMPARE[op](number, threshold):
                return part
        return _PLAIN
    if number < 0 and len(parts) >= 2:
        return parts[1]
    if number == 0 and len(parts) >= 3:
        return parts[2]
    return parts[0]


def display(part: _Section, number: int | float, epoch: datetime.datetime):
    if part.date:
        from openpyxl.utils.datetime import CALENDAR_MAC_1904, from_excel

        try:
            value = from_excel(number, epoch, timedelta=part.date == "elapsed")
            if part.date == "date" and isinstance(value, datetime.time) and epoch == CALENDAR_MAC_1904:
                return datetime.datetime.combine(epoch, value)
            if part.date == "date" and 60 <= number < 61 and epoch != CALENDAR_MAC_1904:
                return value.isoformat().replace("1900-02-28", "1900-02-29").removesuffix("T00:00:00")
            return value
        except (OverflowError, ValueError):
            return number
    if not (part.prefix or part.suffix or part.grouped or part.places):
        return number
    if not part.places and isinstance(number, int):
        shown = f"{abs(number):,}" if part.grouped else str(abs(number))
    else:
        # Shift the decimal point without adding floating point digits or rounding to the shown places.
        if isinstance(number, float) and not math.isfinite(number):
            return number
        value = Decimal(repr(abs(number)))
        if part.places:
            sign, digits, exponent = value.as_tuple()
            value = Decimal((sign, digits, exponent + part.places))
        shown = format(value, ",f" if part.grouped else "f")
        if "." in shown:
            shown = shown.rstrip("0").rstrip(".")
    if number < 0:  # The format can print the sign itself. Some print it after the number.
        return "-" + _PRINTED_MINUS.sub("", part.prefix) + shown + _PRINTED_MINUS.sub("", part.suffix)
    return part.prefix + shown + part.suffix
