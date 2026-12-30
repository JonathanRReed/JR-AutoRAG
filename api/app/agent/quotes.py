"""Look a quote up in a text, and say what stands there when it is not the same. By comparing letters, without a model."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from difflib import SequenceMatcher
from typing import NamedTuple

from .citations import PATTERN
from .edges import cuts, goes_on, left_out
from .fold import Folded, differences

_LEAST_LIKE = 0.5
MOST_PAIRS = 5000
_MOST_COMPARED = 50_000  # Pairs of equal words. Above it a comparison word by word takes seconds.
_GAP = re.compile(r"[ \n]?(?:\[ ?\.{3,} ?\]|\( ?\.{3,} ?\)|\.{3,}|\. \. \.(?: \.)?)[ \n]?")


class Match(NamedTuple):
    start: int
    end: int
    differences: list[str]  # Empty when the signs are the same.
    outside: str | None = None  # What stands just outside and belongs to the first or the last word. Such a quote is cut short.
    gaps: list[tuple[int, int]] | None = None  # What an ellipsis stands for. None when the quote has none.


class Near(NamedTuple):
    start: int
    end: int
    similarity: float
    differences: list[dict[str, str]]


# The parts of a quote that may be written in another way: a word that goes on in the next line, a number that does, 5 % and 5%.
_LOOSE = re.compile(
    r"(?P<broken>(?<=[^\W\d_])-[ \n](?=[^\W\d_]))|(?P<hyphen>(?<=[^\W\d_])-(?=[^\W\d_]))|(?P<percent>(?<=\d)[ \n]?(?=[%‰]))"
    r"|(?P<comma>(?<=\d),(?=\d{3}(?!\d)))|(?P<blank>[ \n])|(?P<letters>[^\W\d_]+)|(?P<sign>(?s:.))")


def _pattern(words: str, broken_lines: bool) -> str:
    """``words`` as a pattern for a folded text."""
    def loose(part: re.Match[str]) -> str:
        found = part.group()
        if part.lastgroup == "letters":
            return "(?:-\n)?".join(map(re.escape, found)) if broken_lines else re.escape(found)
        return {"broken": "(?:-[ \n]?)?", "hyphen": "-\n?", "percent": "[ \n]?", "comma": ",\n?", "blank": "[ \n]"}.get(
            part.lastgroup or "", re.escape(found))

    return _LOOSE.sub(loose, words)


_BROKEN = re.compile(r"(?<=[^\W\d_])-[ \n](?=[^\W\d_])")
_BETWEEN_WORDS = re.compile(r"(?<![^\W\d_]-)[ \n]|[ \n](?![^\W\d_])")
_MOST_WAYS = 16


def ways_to_write(words: str) -> list[str]:
    """These folded words for an index that holds whole words: one that goes on in the next line can stand in a text in one piece.

    When very many go on, only the words before that are given. They are enough to find the texts to look at.
    """
    ways = [""]
    for word in _BETWEEN_WORDS.split(words):
        pieces = _BROKEN.split(word)
        if len(ways) << len(pieces) - 1 > _MOST_WAYS:
            return ways if ways != [""] else [" ".join(pieces)]  # With no word before it, its pieces are all there is.
        for number, piece in enumerate(pieces):
            ways = [way + between + piece for way in ways for between in (("", " ") if number else (" ",))]
    return ways


def places(words: str, text: Folded, start: int, end: int, *, parts: bool = True, inside: bool = False,
           match_case: bool = True) -> Iterator[tuple[int, int]]:
    """Where these folded words stand between two places of the original, as places in the folded text."""
    pattern = re.compile(_pattern(words, "-\n" in text.text), 0 if match_case else re.IGNORECASE)
    at = 0
    while (match := pattern.search(text.text, at)) is not None:
        low, high = match.span()
        at = max(high, low + 1)
        if not inside and (cuts(text.text, low, parts=parts) or cuts(text.text, high, parts=parts)):
            at = low + 1
            continue
        first, last = text.span(low, high)
        if start <= first and last <= end:
            yield low, high


def look_for(quote: str, original: str, text: Folded, start: int, end: int) -> Match | None:
    """The whole quote between two places of the original."""
    match = look_closely(quote, original, text, start, end)
    return match if match is not None and match.outside is None and match.gaps is None else None


def look_closely(quote: str, original: str, text: Folded, start: int, end: int) -> Match | None:
    """As ``look_for``, and also a quote that must not count as found.

    ``outside`` is set when the quote leaves out what belongs to its first or last word at every place, or ends with a full stop
    where the text goes on. ``gaps`` is set when an ellipsis stands for words between its parts.
    """
    quote = quote.strip()
    if not any(sign.isalnum() for sign in quote):
        return None
    short = None
    for spelling, kinds, stops in _spellings(quote):
        first = None
        for place in places(Folded(spelling).text.strip(), text, start, end, inside=True):
            found = Match(*text.span(*place), [])
            outside = left_out(text.text, *place) or (goes_on(text.text, place[1]) if stops else None)
            same = not (kinds or stops) and original[found.start:found.end] == quote
            if outside is not None:
                short = short or found._replace(outside=outside)
            elif same:
                return found
            else:
                first = first or found
        if first is not None:
            written = original[first.start:first.end]
            return first._replace(differences=[*(differences(spelling, written) if spelling != written else []), *kinds])
    return short or _with_gaps(Folded(quote).text.strip(), text, start, end)


def _spellings(quote: str) -> Iterator[tuple[str, list[str], bool]]:
    """The quote as it is, then without what writers add: bold or italics, and last the full stop or comma of their own sentence."""
    yield quote, [], False
    plain = re.sub(r"(?<![\w*])(\*{1,3})(?=[^\s*])([^*]+?)(?<=[^\s*])\1(?![\w*])", r"\2", quote)
    kinds = ["emphasis"] if plain != quote else []
    if kinds:
        yield plain, kinds, False
    if plain[-1:] in (".", ",") and plain[-2:-1].isalnum():
        yield plain[:-1], kinds, True


def _with_gaps(words: str, text: Folded, start: int, end: int) -> Match | None:
    pieces = [piece for piece in _GAP.split(words) if any(sign.isalnum() for sign in piece)]
    if not pieces or pieces[0] == words:
        return None
    spans: list[tuple[int, int]] = []
    for piece in pieces:
        place = next(places(piece, text, spans[-1][1] if spans else start, end), None)
        if place is None:
            return None
        spans.append(text.span(*place))
    return Match(spans[0][0], spans[-1][1], [], gaps=[(before[1], after[0]) for before, after in zip(spans, spans[1:], strict=False)])


def nearest(quote: str, original: str, text: Folded, around: int) -> Near | None:
    """The run of words that shares most words with the quote, and where the two differ. None when less than half fits."""
    folded = Folded(quote)
    wanted = [word for word, *_ in folded.words]
    words = text.words
    size = min(len(wanted), len(words))
    if not size:
        return None
    needed, window = Counter(wanted), Counter[str]()
    shared, best, at = 0, -1, 0
    for place, (word, start, _) in enumerate(words):
        window[word] += 1
        shared += window[word] <= needed[word]
        if place >= size:
            gone = words[place - size][0]
            shared -= window[gone] <= needed[gone]
            window[gone] -= 1
        first = max(0, place - size + 1)
        if shared > best or shared == best and abs(words[first][1] - around) < abs(words[at][1] - around):
            best, at = shared, first
    if best < _LEAST_LIKE * len(wanted):
        return None

    def original_words(first: int, last: int) -> tuple[int, int]:
        return text.span(words[first][1], words[last - 1][2])

    spare = max(2, size // 5)
    low, high = max(0, at - spare), min(len(words), at + size + spare)
    region = [word for word, *_ in words[low:high]]
    held = Counter(region)
    if sum(count * held[word] for word, count in needed.items()) > _MOST_COMPARED:
        return Near(*original_words(at, at + size), round(best / len(wanted), 3), [])
    blocks = [block for block in SequenceMatcher(None, wanted, region, autojunk=False).get_matching_blocks() if block.size]
    first, last = low + blocks[0].b, low + blocks[-1].b + blocks[-1].size
    first, last = max(low, first - blocks[0].a), min(high, last + len(wanted) - blocks[-1].a - blocks[-1].size)
    compare = SequenceMatcher(None, wanted, [word for word, *_ in words[first:last]], autojunk=False)
    yours = [quote[slice(*folded.span(start, end))] for _, start, end in folded.words]
    found = [
        {"yours": " ".join(yours[a:b]), "original": original[slice(*original_words(first + c, first + d))] if d > c else ""}
        for kind, a, b, c, d in compare.get_opcodes() if kind != "equal"
    ]
    if not found:  # The words are the same, so capitals differ.
        theirs = [original[slice(*original_words(place, place + 1))] for place in range(first, last)]
        found = [{"yours": mine, "original": other} for mine, other in zip(yours, theirs, strict=False) if mine != other]
    return Near(*original_words(first, last), round(compare.ratio(), 3), found[:20])


# Quotes and citation ids in an answer

# An id, or something that was meant to be one: letters and digits in three parts.
_ID = rf"{PATTERN.pattern}|(?<![\w-])(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[0-9A-Za-z]{{12,}}+(?:[-‐‑–][0-9A-Za-z]{{1,12}}){{2}}(?![\w-])"
_IDS = re.compile(_ID)
_BETWEEN = re.compile(r"(?:[\[\]()\s,;]|\band\b|\bund\b)*")
_SOURCE = rf"[\[(]?(?:{_ID})(?:[\[\](),;\s]*+(?:{_ID})){{0,20}}+[\])]?"
_ID_INSIDE = re.compile(rf"[ \t]?({_SOURCE})([\"”“»«])(?=\s|$|[)\].,;:!?])")
# Markdown shows a line right below a block quote as a part of it, unless the line begins something else.
_BLOCK = re.compile(r"^[ \t]*>.*(?:\n(?![ \t]*(?:$|[-+*#|][ \t]|#{2,}|\d+[.)][ \t]|`{3}|~{3})).*)*", re.MULTILINE)
_BLOCK_SIGN = re.compile(r"^[ \t]*(?:>[ \t]?)+", re.MULTILINE)
_PARAGRAPH = re.compile(r"\n\s*\n")
_MARKS = "\"“”„«»"
_MARK = re.compile(f"[{_MARKS}]")
_MOST_MARKS = 20  # Side by side.
_WRITTEN_MARKS = re.compile(r"&(?:(quot|#34|#x22)|(ldquo|#8220|#x201c)|(rdquo|#8221|#x201d)|(bdquo|#8222|#x201e)|(laquo|#171|#xab)|(raquo|#187|#xbb)"
                            r"|(lsquo|rsquo|sbquo|apos|#39|#x27|#821[678]|#x201[89a]));", re.IGNORECASE)
_FOOTNOTE = re.compile(r"^ {0,3}\[\^([^\]\s]+)\]:[ \t]*(.*(?:\n(?:[ \t]{2,}.+|[ \t]*(?=\n[ \t]{2,}\S)))*)", re.MULTILINE)
_FOOTNOTE_SIGN = re.compile(r"\[\^([^\]\s]+)\]")
_LINK = re.compile(r"(?<=\])\((?:https?://|/)[^\s()]*\)|https?://[^\s<>\"”]+")
# What readers take for a quotation although its marks are none that are read here.
_LOOKS_QUOTED = [re.compile(pattern, flags) for pattern, flags in (
    (r"^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n(?P<text>.*?)(?:^[ \t]*(?P=fence)|\Z)", re.MULTILINE | re.DOTALL),
    (r"(?<!`)(?P<ticks>`++)(?P<text>[^`]+)(?P=ticks)", 0),
    (r"<(?P<tag>q|blockquote|quote|cite|em|i|code|pre|samp)\b[^>]*>(?P<text>.*?)(?:</(?P=tag)\s*>|\Z)", re.IGNORECASE | re.DOTALL),
    (r"(?<!\w)''(?P<text>[^\n]+?)''(?!\w)|(?<!`)``(?P<text2>[^\n`]+)''", 0),
    (r"(?<![\w'’])['‘‚‛](?=[^\s'’])(?P<text>(?:[^'’‘\n]|(?<=\w)['’](?=\w)|\n(?!\s*\n))*?)(?<=\S)['’‘](?!\w)", 0),
    (r"[‹›❮❯](?P<text>[^‹›❮❯]+)[‹›❮❯]", 0),
    (r"(?<![\w*])\*(?:\*\*)?(?=[^\s*])(?P<text>(?:[^*\n]|\n(?!\s*\n))+?)(?<=[^\s*])\*(?:\*\*)?(?![\w*])", 0),
    (r"(?<!\w)_(?:__)?(?=[^\s_])(?P<text>(?:[^_\n]|(?<=\w)_(?=\w)|\n(?!\s*\n))+?)(?<=[^\s_])_(?:__)?(?!\w)", 0),
    (r"(?:(?<=\n\n)|\A)(?: {4}|\t)[ \t]*(?![-*+•][ \t]|\d+[.)][ \t])(?P<text>.+(?:\n(?: {4}|\t).+)*)", 0),
)]
_LONE_MARK = re.compile(r"(?:[‘‚‛‹›❮❯「」『』《》〈〉〝〞＂＇❝❞❛❜‟″‶ʺ˝´`]|,,(?=\w)|<<(?=\s?\w)|(?<!\w)ʻ|\\\w*quote\w*\{)[^\n]*|(?<![\w'])'(?=[^\W\d_])[^\n]*")
_WORDS = re.compile(r"[^\W_]")


class Pair(NamedTuple):
    quote: str | None
    citation: str | None
    clear: bool = True  # False when it can't be told where the quote begins and ends, or whether it is one.


def pairs_in(answer: str) -> list[Pair]:
    """Each quote of an answer with each citation id behind it.

    A quote goes from its first to its last quotation mark, and marks inside it belong to it. The ids that follow in the same
    paragraph are its sources, also through a Markdown footnote. A block quote is a quote too. A quote without an id is in the
    list, and so is an id without a quote. All else that looks like a quotation is in it as unclear, so that no answer passes
    with a quote that nobody checked. Soon after ``MOST_PAIRS`` the list ends.
    """
    answer = _WRITTEN_MARKS.sub(lambda mark: "\"“”„«»'"[(mark.lastindex or 1) - 1], answer.replace("\r\n", "\n"))
    answer = _ID_INSIDE.sub(r"\2\1", _with_footnotes(answer))  # "The fee is 5 euros [id]" is a quote too.
    items: list[tuple[int, int, str, Pair]] = []
    seen = bytearray(len(answer))  # 1 for each sign that belongs to a quote or an id.

    def take(start: int, end: int, quote: str, clear: bool) -> None:
        seen[start:end] = b"\1" * (end - start)
        if quote.strip():
            items.append((start, end, "quote", Pair(quote.strip() if clear else quote.rstrip(" [("), None, clear)))

    def take_block(block: re.Match[str]) -> str:
        """Between the ids of a block quote each word is quoted, with or without marks."""
        # The signs at the start of its lines become blanks, so every place stays.
        text = _BLOCK_SIGN.sub(lambda sign: " " * len(sign.group()), block.group())
        at = 0
        for found in [*_IDS.finditer(text), None]:
            stop = found.start() if found else len(text)
            part = text[at:stop]
            marked = list(_marked(part, 0))
            rest = list(part)
            for start, end, _ in marked:
                rest[start:end] = " " * (end - start)
            if marked and _WORDS.search("".join(rest)):
                take(block.start() + at, block.start() + stop, _lines(part), False)
            elif not marked and _WORDS.search(part):
                # Behind the last id nothing says where the words are from.
                quote = re.sub(r"[\s\[(]+\Z", "", part) if found else part
                start = len(quote) - len(quote.lstrip(" \t\n])"))
                take(block.start() + at + start, block.start() + at + len(quote), _lines(quote[start:]), found is not None or at == 0)
            at = found.end() if found else at
        return "".join("." if seen[block.start() + place] and sign != "\n" else sign for place, sign in enumerate(text))

    text = _BLOCK.sub(take_block, answer)
    at = 0
    for found in [*_IDS.finditer(text), None]:
        stop = found.start() if found else len(text)
        for start, end, clear in _marked(text[at:stop], at):
            take(start, end, text[start + 1:end - 1] if clear else text[start:end], clear)
        if found:
            take(*found.span(), "", True)
            items.append((*found.span(), "id", Pair(None, found.group())))
            at = found.end()
    pairs = _paired(sorted(items, key=lambda item: item[0]), text)
    return pairs + _unread("".join("\0" if seen[place] and sign != "\n" else sign for place, sign in enumerate(text)))


def _lines(quote: str) -> str:
    return "\n".join(line.strip() for line in quote.strip().split("\n"))


def _with_footnotes(answer: str) -> str:
    """The ids of each Markdown footnote put where its sign stands. A footnote with a quote of its own is checked as it is."""
    if "[^" not in answer:
        return answer
    texts: dict[str, list[str]] = {}
    for note in _FOOTNOTE.finditer(answer):
        texts.setdefault(note[1], []).append(note[2])
    notes = {name: "\n".join(["", *parts]) for name, parts in texts.items()}
    sources = {name: (_IDS.findall(note), _MARK.search(note) is not None) for name, note in notes.items()}
    used: set[str] = set()
    at, parts, placed = 0, [], 0
    text = _FOOTNOTE.sub("", answer)
    for sign in _FOOTNOTE_SIGN.finditer(text):
        ids, has_marks = sources.get(sign[1], ([], False))
        behind_a_quote = re.search(rf"[{_MARKS}][.,;:!?)*_\s]*(?:\[\^[^\]\s]+\][\s,]*)*\Z", text[max(0, sign.start() - 200):sign.start()])
        if ids and (behind_a_quote or not has_marks):
            parts += [text[at:sign.start()], " ", *(f"[{one}]" for one in ids)]
            at = sign.end()
            used.add(sign[1])
            placed += len(ids)
            if placed > MOST_PAIRS:
                break
    kept = [_IDS.sub("", note) if name in used and not sources[name][1] else note for name, note in notes.items()]
    return "\n\n".join(["".join([*parts, text[at:]]), *kept])


def _unread(text: str) -> list[Pair]:
    """What still looks like a quotation when all that was read is gone."""
    text = _LINK.sub(lambda link: "\0" * len(link.group()), text)
    found: list[tuple[int, str]] = []
    for pattern in [*_LOOKS_QUOTED, _LONE_MARK]:
        def note(match: re.Match[str]) -> str:
            held = next((part for name, part in match.groupdict().items() if name.startswith("text") and part), None)
            if held is None:
                held = match.group() if pattern is _LONE_MARK else ""  # noqa: B023
            if _WORDS.search(held):
                found.append((match.start(), " ".join(re.sub("\0+", "...", match.group()).split())))
            return re.sub(r"[^\n]", "\0", match.group())

        text = pattern.sub(note, text)
    return [Pair(quote, None, False) for _, quote in sorted(found)]


def _paired(items: list[tuple[int, int, str, Pair]], text: str) -> list[Pair]:
    pairs: list[Pair] = []
    waiting: list[Pair] = []  # Quotes that no id has followed yet.
    sources: list[Pair] | None = None  # The quotes of the id just before.
    last = 0
    for start, end, kind, item in items:
        if len(pairs) > MOST_PAIRS:
            break
        gap = text[last:start]
        apart = _PARAGRAPH.search(gap) is not None
        if kind == "quote":
            if apart:
                pairs += waiting
                waiting = []
            waiting.append(item)
            sources = None
        else:
            if sources is None or apart or not _BETWEEN.fullmatch(gap):
                sources = [] if apart else waiting
                pairs += waiting if apart else []
                waiting = []
            pairs += [quote._replace(citation=item.citation) for quote in sources] or [item]
        last = end
    return pairs + waiting


def _marked(text: str, offset: int) -> Iterator[tuple[int, int, bool]]:
    """Each text between quotation marks with its marks, the outermost ones. False when a mark has no partner."""
    open_marks: list[str] = []
    begin = done = 0
    for match in _MARK.finditer(text):
        sign, at = match.group(), match.start()
        inner = open_marks[-1] if open_marks else ""
        if _closes(sign, inner, text, at):
            open_marks.pop()
            if not open_marks:
                yield offset + begin, offset + at + 1, True
                done = at + 1
        elif sign == "”" and inner or sign == '"' and _side(text, at) == "end":
            if not open_marks:
                yield offset + done, offset + at + 1, False
                done = at + 1
            # Inside a quote it is a sign like any other, such as the one for inches.
        else:
            if not open_marks:
                begin = at
            open_marks.append(sign)
    if open_marks:
        yield offset + begin, offset + len(text), False


def _closes(sign: str, inner: str, text: str, at: int) -> bool:
    if sign == '"':
        return inner == '"' and _side(text, at) != "begin"
    if sign in "«»":
        return inner in ("«", "»") and (inner != sign or _side(text, at) == "end")
    return sign == "“" and inner == "„" or sign == "”" and inner in ("“", "„", "”")


def _side(text: str, at: int) -> str:
    """Whether a mark stands where a quote begins or where one ends, by the signs beside it."""
    low, high = at - 1, at + 1
    while low >= max(0, at - _MOST_MARKS) and text[low] in _MARKS:
        low -= 1
    while high < min(len(text), at + _MOST_MARKS) and text[high] in _MARKS:
        high += 1
    before, after = text[low] if low >= 0 else " ", text[high] if high < len(text) else " "
    begins = (before.isspace() or before in "([{-–—/'‘*_:>") and not after.isspace()
    ends = (after.isspace() or after in ")]}.,;:!?-–—/'’*_") and not before.isspace()
    return "" if begins == ends else "begin" if begins else "end"
