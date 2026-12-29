"""Where a quote may begin and end.

A few words less can turn a text into its opposite: "able to terminate" from "unable", "redundancies are planned" from "No
redundancies are planned", "500,000" from "1,500,000" or "US$500,000", "50 km" from "50 km/h". So a quote must not leave out what
belongs to its first or its last word. The rules are strict: when in doubt, the quote is refused and the words around it are shown.
"""

from __future__ import annotations

import re
import unicodedata

from ..core.words import _JOINED

_NO_WORD_ENDS = re.compile(f"[{_JOINED}]")
_NUMERALS = "0123456789〇零一二三四五六七八九十百千万億亿"
_REACH = 80
# "pre- and post-contractual": here the hyphen does not join the next word.
_HYPHEN_STAYS = re.compile(r"(?:and|or|to|und|oder|bis|sowie|et|ou|y|o)\b", re.IGNORECASE)

_FRACTION = "[¼-¾⅐-⅞]"
_NUMBER_WORD = (
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|half|ein|eine[mnrs]?|zwei|drei|vier|fünf|sechs|sieben|acht"
    r"|neun|zehn|elf|zwölf|zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig|hundert|tausend)")
_SYMBOL = "[$€£¥₹₽₩₺₪฿¢]"
_CODE = r"(?:EUR|USD|GBP|CHF|JPY|CNY|RMB|CAD|AUD|NZD|HKD|SGD|SEK|NOK|DKK|PLN|CZK|HUF|INR|BRL|MXN|ZAR|TRY)\b"
_MONEY = r"(?i:euros?|dollars?|pounds?|francs?|franken|yen|cents?|kronen|kroner)\b"
_MANY = (r"(?i:per\s?cent|percent(?:age)?|prozent(?:punkte?n?)?|pct|bps|basis|hundred|thousand|million(?:s|en)?|billion(?:s|en)?|trillions?"
         r"|milliarden?|hundert|tausend|mio|mrd|tsd|bn|dozen|dutzend)\b")
_TIME = (r"(?i:business|working|calendar|consecutive|(?:milli|micro|nano)?seconds?|minutes?|hours?|days?|weeks?|months?|quarters?|years?"
         r"|decades?|sekunden?|minuten?|stunden?|tag(?:e[ns]?)?|werktagen?|arbeitstagen?|wochen?|monat(?:e[ns]?|s)?|quartalen?|jahr(?:e[ns]?|s)?"
         r"|jours?|mois|ans?|días?|mes(?:es)?|años?)\b")
_MEASURE = (r"(?:[kMGTmcdnpµμ]?(?:m|g|l|L|s|W|V|A|Hz|Pa|J|N|B|mol|Wh|cal|eV|bar|bit)[²³]?|t|h|d|min|ha|dBA?|ppm|ppb|mph|kph|rpm|ft|lbs?|oz|mi"
            r"|yd|qm|[CFK]|(?i:square|cubic|degrees?|grad|inch(?:es)?|foot|feet|miles?|(?:kilo|centi|milli|quadrat|kubik)?(?:met(?:er|re)n?s?"
            r"|gram(?:m|s)?|lit(?:er|re)n?s?)|kilos?|tons?|tonnes?|tonnen?|acres?|hectares?|hektar|points?|punkten?))\b(?!²|³)")
_UNIT = f"(?:[%‰°]|{_SYMBOL}|{_CODE}|{_MONEY}|{_MANY}|{_TIME}|{_MEASURE}|[kMcdm]?m[²³])"
_COUNTED = rf"(?:\d|{_FRACTION}|{_NUMBER_WORD})"

_NOT = (r"(?:not|no|never|cannot|non|neither|nor|none|\w+n't|nicht|kein(?:e[mnrs]?)?|nie(?:mals)?|weder|noch\snicht|ne|pas|jamais|aucune?"
        r"|nunca|ningún|ninguna?|não|nem|niet|geen|nooit)")
_WITHOUT = r"(?:without|ohne|sans|sin|senza|sem|zonder|hardly|barely|kaum)"
_BETWEEN_NOT = r"(?:(?:be|been|being|have|has|had|yet|so|to|a|an|the|any|sein|zu|mehr|party|parties)[ \n]+){0,2}"
_OPENS = r"[\"'(\[*_]*"

_BEFORE = [re.compile(rf"(?:{before})\Z", flags) for before, flags in (
    # What stands before the quote, up to its first word.
    (rf"(?<![\w']){_NOT}{_OPENS}[ \n]+{_OPENS}{_BETWEEN_NOT}{_OPENS}", re.IGNORECASE),
    (rf"(?<![\w']){_WITHOUT}{_OPENS}[ \n]+{_OPENS}{_BETWEEN_NOT}{_OPENS}", re.IGNORECASE),
    (r"[不没沒未无無非勿否莫別别안못]|ไม่", 0),
)]
# A cell of a table or a list that says "no" is about its own row.
_OWN_LINE = re.compile(r"(?:^|\n|[|:\t;,][ ]?)[\"'(*]*(?:no|non|none|nein|never|nie|não|nem)[\"')*]*[ ]?\n[ ]?\Z", re.IGNORECASE)
_BEFORE_NUMBER = re.compile(
    rf"[-+±≥≤<>~≈×/^§#][ \n]?\Z|(?<!\d)(?<!\d[ \n])(?:{_SYMBOL}|\b{_CODE}|\b{_MONEY})[ \n]?\Z|\((?:{_SYMBOL}|{_CODE})?[ ]?-?\Z")
_IN_BRACKETS = re.compile(rf"(?:{_SYMBOL}|{_CODE})?[ ]?-?\d[\d.,' ]*(?:[ ]?(?:[%‰]|{_SYMBOL}|{_CODE}))?\)")
_AFTER = [re.compile(after, flags) for after, flags in (
    # What stands behind the quote, from its last word on.
    (rf"[\"')\]*_]*[ \n]+{_OPENS}(?:(?:at|in|on|under|by|to|for|with|auf|zu|unter|in|yet|also|auch|noch)[ \n]+)?{_NOT}(?![\w']|\.[ ]?\d)", re.IGNORECASE),
    (r"ない|ません|ぬ|ず|않|없|지[ ]?않", 0),
)]
_AFTER_NUMBER = re.compile(
    rf"[ \n]?{_UNIT}|[ \n]-?{_UNIT}|[ \n](?:\d+/\d|{_FRACTION})|[ \n]?-[ \n]?\d|-(?!\w)|[ \n]?[×x*^/±+][ \n]?\d|[⁺⁻⁰-⁹]|[.,]\n\d{{3}}(?!\d)|,\n\d"
    r"|[ \n](?:per|pro|je|p\.\s?a\.)(?!\w)")
_PER = re.compile(r"[ \n](?:per|pro|je|p\.\s?a\.)(?!\w)")
# Lines that a page break puts between two halves of a sentence.
_PAGE_LINE = r"[ \W]*(?:(?:page|seite|p\.|s\.)[ ]?)?\d{1,4}(?:[ ]?(?:of|von|/)[ ]?\d{1,4})?[ \W]*"


def cuts(text: str, at: int, *, parts: bool = True) -> bool:
    """Whether a word or a number goes on across this place of a folded text.

    With ``parts``, "exclusive" is a part of "non-exclusive" too, "can" of "can't" and "able" of "un-" and "able" in two lines.
    """
    if not 0 < at < len(text):
        return False
    before, after = text[at - 1], text[at]
    earlier, later = text[at - 2:at - 1] if at > 1 else "", text[at + 1:at + 2]
    if unicodedata.category(after)[0] == "M":
        return True
    if before.isalnum() and after.isalnum():
        if _NO_WORD_ENDS.match(before) or _NO_WORD_ENDS.match(after):
            return before in _NUMERALS and after in _NUMERALS
        return True
    if after.isdigit():
        if before in ".,:/'-" and (earlier.isdigit() or before in ".,-" and not earlier.isalnum()):
            return True  # 1,500 and 12.5 and 10-20, and also -5 and .5
        if before in " \n" and (earlier.isdigit() and _in_groups(text, at) or before == "\n" and _number_goes_on(text, at)):
            return True
    if before.isdigit():
        if after in "%‰" or after in ".,:/'-" and later.isdigit():
            return True
        if after in " \n" and later.isdigit() and _in_groups(text, at + 1):
            return True
        if after in ".," and later == "\n" and _number_goes_on(text, at + 2):
            return True
    return parts and _in_two_parts(text, at)


def _in_two_parts(text: str, at: int) -> bool:
    before, after = text[at - 1], text[at]
    earlier, later = text[at - 2:at - 1] if at > 1 else "", text[at + 1:at + 2]
    joins = "'-/&@_\\"
    if after in joins and before.isalnum() and later.isalnum() or before in joins and earlier.isalnum() and after.isalnum():
        return True
    if before == "." and earlier.isalnum() and after.isalpha() or after == "." and before.isalnum() and later.isalpha():
        return True  # example.com
    if after in "(" and before.isalnum() and later.isalnum() or before in "#§" and after.isalnum():
        return True  # tenant(s), 7(b)
    # A hyphen at the end of a line, or one with a blank behind it.
    if before in " \n" and earlier == "-" and after.isalpha() and at > 2 and text[at - 3].isalpha():
        return not _HYPHEN_STAYS.match(text, at)
    if before == "-" and earlier.isalpha() and after in " \n" and later.isalpha():
        return not _HYPHEN_STAYS.match(text, at + 1)
    return after == "-" and before.isalpha() and (later in " \n") and text[at + 2:at + 3].isalpha()


def _in_groups(text: str, at: int) -> bool:
    """Whether the blank before this place stands inside a number, as in 1 500 000."""
    return re.match(r"\d{3}(?!\d)", text[at:at + 4]) is not None and re.search(r"(?<!\d)\d{1,3}[ \n]\Z", text[max(0, at - 5):at]) is not None


def _number_goes_on(text: str, at: int) -> bool:
    """Whether a number that breaks at the end of a line goes on here: 1,/500,000 or 2,/5. "in 2023." and a new line 5 is none."""
    return re.search(r"\d,\n\Z", text[max(0, at - 3):at]) is not None and text[at:at + 1].isdigit() or (
        re.search(r"\d\.\n\Z", text[max(0, at - 3):at]) is not None and re.match(r"\d{3}(?!\d)", text[at:at + 4]) is not None)


def left_out(text: str, start: int, end: int) -> str | None:
    """What stands just outside this part of a folded text and belongs to its first or its last word. None when nothing does."""
    for lines in _lines_before(text, start):
        if cuts(text, start) or _belongs_before(lines, text, start, end):
            return _next_to(lines, r"\S+\s*\Z")
    for lines in _lines_after(text, end):
        if cuts(text, end) or _belongs_after(lines, text, start, end):
            return _next_to(lines, r"\s*\S+")
    return None


def goes_on(text: str, end: int) -> str:
    """What follows a quote that ends with a full stop or a comma of its own. "has paid." is none from "has paid in full"."""
    return _next_to(text[end:end + _REACH], r"\s*\S+")


def _next_to(text: str, pattern: str) -> str:
    found = re.search(pattern, text)
    return found.group().strip() if found else ""


def _lines_before(text: str, start: int) -> list[str]:
    """The text before a place. A second time without the lines of a page break, when the place is at the start of a line."""
    direct = text[max(0, start - _REACH):start]
    if not direct.endswith("\n"):
        return [direct]
    return [direct, *_without_page_lines(text, direct, r"\n(?P<line>[^\n]*)\n\Z", lambda rest: rest + "\n")]


def _lines_after(text: str, end: int) -> list[str]:
    direct = text[end:end + _REACH]
    if not direct.startswith("\n"):
        return [direct]
    return [direct, *_without_page_lines(text, direct, r"\A\n(?P<line>[^\n]*)(?=\n)", lambda rest: rest)]


def _without_page_lines(text: str, near: str, pattern: str, join) -> list[str]:  # type: ignore[no-untyped-def]
    skipped = near
    for _ in range(3):
        found = re.search(pattern, skipped)
        if found is None or not (re.fullmatch(_PAGE_LINE, found["line"], re.IGNORECASE) or _repeats(text, found["line"])):
            break
        skipped = join(skipped[:found.start()] + skipped[found.end():])
    return [skipped] if skipped != near else []


def _repeats(text: str, line: str) -> bool:
    """A line that stands on three pages is the head or the foot of a page."""
    return bool(line.strip()) and text.count(f"\n{line}\n") >= 3


def _belongs_before(before: str, text: str, start: int, end: int) -> bool:
    head = text[start:min(end, start + _REACH)]
    if not before or not head:
        return False
    if before[-1] in " \n" and cuts(before + head, len(before)):
        return True  # Only now that the page lines are gone.
    negated = next((found for rule in _BEFORE if (found := rule.search(before))), None)
    if negated and (head[0].isalnum() or head[0] in "\"'([*_") and not _OWN_LINE.search(before):
        return True
    counts = re.match(rf"\d|{_FRACTION}|(?:{_SYMBOL}|{_CODE})[ ]?\d", head) is not None
    if counts:
        bracket = before.rfind("(")
        if bracket >= 0 and re.fullmatch(rf"\((?:{_SYMBOL}|{_CODE})?[ ]?-?", before[bracket:]):
            return _IN_BRACKETS.match(before[bracket + 1:] + text[start:start + _REACH]) is not None or before.endswith("-")
        if _BEFORE_NUMBER.search(before):
            return True
    if re.match(rf"\d+/\d|{_FRACTION}", head) and re.search(r"\d[ \n]\Z", before):
        return True
    if re.match(_SYMBOL, head) and re.search(r"[^\W_]\Z|\d[ \n]\Z", before):
        return True
    return re.match(rf"[%‰°]|{_MANY}", head) is not None and re.search(rf"{_COUNTED}[ \n]?\Z", before, re.IGNORECASE) is not None


def _belongs_after(after: str, text: str, start: int, end: int) -> bool:
    tail = text[max(start, end - _REACH):end]
    if not after or not tail:
        return False
    if after[0] in " \n" and cuts(tail + after, len(tail)):
        return True
    if (tail[-1].isalnum() or tail[-1] in "\"')]*_") and any(rule.match(after) for rule in _AFTER):
        return True
    if re.search(rf"{_COUNTED}\Z", tail, re.IGNORECASE) and _AFTER_NUMBER.match(after):
        return True
    if re.search(r"\([-+]?[\d.,' ]+[%‰]?\Z", tail) and after[0] == ")":
        return True
    if re.search(rf"(?:{_SYMBOL}|(?<!\w){_CODE})\Z", tail) and re.match(r"[ ]?\d", after) and not re.search(rf"\d[ \n]?(?:{_SYMBOL}|{_CODE})\Z", tail):
        return True
    if tail[-1].isalpha() and re.match(_SYMBOL, after) or tail[-1] == "°" and after[0].isalpha():
        return True
    return re.search(rf"{_COUNTED}[ \n]?{_UNIT}\Z", tail) is not None and _PER.match(after) is not None
