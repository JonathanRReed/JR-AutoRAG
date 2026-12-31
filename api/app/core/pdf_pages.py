"""Read a PDF one page at a time, and know which pages were not read.

A file can hold typed pages, scanned pages and blank pages. Each page is judged by
itself, so a typed cover cannot hide the scans behind it.
"""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from .page_edges import EdgeFinder, EdgeLine
from .pdf_columns import column_edits

logger = logging.getLogger(__name__)

# About 630 x 630 pixels. Logos and icons are smaller; a scanned page is far larger.
LARGE_PICTURE_PIXELS = 400_000
_LONGEST_LABEL = 40
# Letters drawn as shapes leave a long page program and no text. Rules and boxes are short.
DRAWN_PAGE_BYTES = 4_000
# A rule, a frame or a box round the page takes a few strokes. More than this may be words drawn as shapes.
DECORATIVE_STROKES = 8
FULL_PAGE_CHARACTERS = 400
# Fewer letters than this may be a page number or specks, unless the reader was sure of them.
USABLE_WITHOUT_A_SCORE = 40
# Tesseract gives a score to every page. Below this its words are mostly wrong, as on a sideways or faint scan.
RELIABLE_OCR_CONFIDENCE = 0.5
# Darkline is surer of everything it reads, so its limit is higher. On 89 scanned practice pages 19 of 168 checks pass
# below it, and 178 of 309 from there on.
RELIABLE_CONFIDENCE = {"tesseract": RELIABLE_OCR_CONFIDENCE, "darkline-scan": 0.9}
# Commands packed into more bytes than this say something. An empty page packs into about eight.
EMPTY_PACKED_BYTES = 32
# Stop walking nested Form XObjects after this many unique forms per page.
MAX_FORM_VISITS = 64
# The text layer holds the author's own characters, so what it gives is exact.
TEXT_LAYER_CONFIDENCE = 0.95
UNREADABLE_PDF_WARNING = (
    "This PDF could not be read. It may be damaged or protected with a password."
)

PageState = Literal["text", "ocr", "blank", "picture", "unread"]
# Where a string, a comment or a picture written into the drawing commands begins.
_DATA_RE = re.compile(rb"[(%]|(?<![^\s\x00()<>\[\]{}%])BI(?=[\s\x00/])")
_STRING_PART_RE = re.compile(rb"\\.|[()]", re.DOTALL)
_INLINE_ID_RE = re.compile(rb"[\s()<>[\]{}/%]ID(?=[ \t\r\n\f])")
# Encoded picture data may end in ">" with "EI" right behind it.
_INLINE_EI_RE = re.compile(rb"[ \t\r\n\f>]EI(?=$|[ \t\r\n\f()<>[\]{}/%])")
_INLINE_WIDTH_RE = re.compile(rb"/(?:Width|W)\s+(\d+)\b")
_INLINE_HEIGHT_RE = re.compile(rb"/(?:Height|H)\s+(\d+)\b")
_PATH_RE = re.compile(rb"(?<![^\s\])>])(re|[lcvynsSF]|[fbB]\*?)(?![^\s\[(<%/])")
_TEXT_PART_RE = re.compile(rb"(?<![^\s\])>])(BT|ET)(?![^\s\[(<%/])")
_USES = (
    ("/XObject", re.compile(rb"/([^\s/<>\[\]()]+)\s+Do\b")),
    ("/Pattern", re.compile(rb"/([^\s/<>\[\]()]+)\s+(?:scn|SCN)\b")),
)
# Notes that show no text of their own on the page.
_NOT_PAINTED_NOTES = ("/Link", "/Popup")
_HIDDEN_NOTE = 0b100010  # the flags Hidden and NoView
# One answer below a short label. A column of numbers is not a single answer.
_FIELD_ANSWER = re.compile(
    r"^(?:[^\n]{1,80}:|[^\n]{0,60}\b(?:quantity|qty|number of|no\. of|count of|how many"
    r"|requested|needed|ordered|required)\b[^\n]{0,60})[ \t]*\n[ \t]*(\d+)[ \t]*$(?!\n[ \t]*\d+[ \t]*$)",
    re.MULTILINE | re.IGNORECASE,
)


@dataclass
class PdfPage:
    number: int
    text: str = ""
    picture_pixels: int = 0
    drawn: bool = False
    painted: bool = False  # Something more than a line or a frame is drawn, however little.
    failed: bool = False
    not_sent: bool = False  # Only a model on another computer could have read it, and that is not allowed.
    state: PageState = "text"
    confidence: float = TEXT_LAYER_CONFIDENCE
    engine: str = "pypdf"
    edge_lines: list[EdgeLine] = field(default_factory=list)  # Set apart from the text by free space.
    as_read: str = ""  # The text with those lines, when they were taken out of it.
    label: str = ""  # The number the file itself gives the page, such as "xii", when that is not its place in the file.
    field_answers: tuple[str, ...] = ()
    tables: list[tuple[str, str]] = field(default_factory=list)

    def keeps_answers(self, other: str) -> bool:
        """The same number may also occur in an order ID or date elsewhere on the page."""
        if not self.field_answers:
            return True
        missing = Counter(re.findall(r"\d+", self.text)) - Counter(re.findall(r"\d+", other))
        return not any(answer in missing for answer in self.field_answers)


def _field_answers(source: Any, text: str) -> tuple[str, ...]:
    answers = _FIELD_ANSWER.findall(text)
    if not answers:
        return ()
    # Use this extra evidence only for plain text. A white or invisible layer can differ from the printed page.
    try:
        for operands, op in source.get_contents().operations:
            if op in (b"gs", b"BDC", b"Do", b"sc", b"scn", b"k") or (op in (b"Tr", b"g", b"rg") and any(operands)):
                return ()
    except Exception:
        return ()
    return tuple(answers)


def readable_characters(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


_LOST_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f-\x9f\ue000-\uf8ff\ufffd]|\(cid:\d+\)")
_ALNUM_RE = re.compile(r"[^\W_]")


def is_garbled(text: str) -> bool:
    """A font without a character map gives symbols that nobody can read."""
    lost = sum(len(match[0]) for match in _LOST_RE.finditer(text))
    if lost:
        # Some controls count as whitespace in Python but represent lost characters here.
        visible = sum(1 for ch in text if not ch.isspace() or ch in "\v\x1c\x1d\x1e\x1f\x85")
        if lost / visible > 0.2:
            return True
    # Many different signs and not one letter or digit: the font gives the wrong ones.
    return not _ALNUM_RE.search(text) and len({ch for ch in text if not ch.isspace()}) >= 8


def text_score(text: str) -> float:
    """0 to 1: how much a page's text looks like a page of text."""
    readable = readable_characters(text)
    if not readable or is_garbled(text):
        return 0.0
    visible = sum(1 for ch in text if not ch.isspace())
    return 0.5 * min(readable / FULL_PAGE_CHARACTERS, 1.0) + 0.5 * readable / visible


def needs_ocr(page: PdfPage, *, threshold: float, min_characters: int) -> bool:
    if page.engine == "darkline" and not page.failed and not is_garbled(page.text) and readable_characters(page.text):
        return False
    if page.failed or is_garbled(page.text):
        return True
    readable = readable_characters(page.text)
    if not readable:
        return bool(page.picture_pixels or page.drawn or page.painted)
    if page.picture_pixels < LARGE_PICTURE_PIXELS and not page.drawn:
        return False
    score = text_score(page.text) * (0.5 if readable < min_characters else 1.0)
    return score < threshold or (page.picture_pixels >= LARGE_PICTURE_PIXELS and readable < FULL_PAGE_CHARACTERS)


def page_without_a_look(number: int, text: str = "", engine: str = "pypdf") -> PdfPage:
    """A page of a file that pypdf cannot open. Nobody knows what is drawn on it, so it may be a scan."""
    text = text if text.strip() else ""
    return PdfPage(number, text, picture_pixels=LARGE_PICTURE_PIXELS, failed=not text or is_garbled(text), engine=engine)


def look_at_pages(reader: Any) -> list[PdfPage]:
    pages: list[PdfPage] = []
    for number, source in enumerate(reader.pages, 1):
        page = PdfPage(number)
        try:
            finder = EdgeFinder(source)
            page.text = finder.read()
            page.edge_lines = finder.lines()
            page.field_answers = _field_answers(source, page.text)
        except Exception:
            logger.info("The text layer of PDF page %d could not be read", number, exc_info=True)
            page.failed = True
        if not page.failed and not is_garbled(page.text):
            try:
                page.tables = column_edits(finder, page.text)
            except Exception:
                logger.debug("No table positions for PDF page %d", number, exc_info=True)
        readable = readable_characters(page.text)
        if readable < FULL_PAGE_CHARACTERS:
            drawing = _what_is_drawn(source)
            page.picture_pixels = drawing.pixels
            # Commands that show text say nothing new once their letters are known.
            page.drawn = (drawing.shape_bytes if readable else drawing.total_bytes) >= DRAWN_PAGE_BYTES
            page.painted = drawing.strokes > DECORATIVE_STROKES or drawing.text_in_notes
        pages.append(page)
    for page, label in zip(pages, _page_labels(reader), strict=False):
        page.label = label if label != str(page.number) else ""
    return pages


def _page_labels(reader: Any) -> list[str]:
    try:
        return [str(label).strip()[:_LONGEST_LABEL] for label in reader.page_labels] if "/PageLabels" in reader.root_object else []
    except Exception:
        logger.info("The page labels of a PDF could not be read", exc_info=True)
        return []


def _page_resources(source: Any) -> Any:
    """A page may take its resources from the page tree above it."""
    node = source
    for _ in range(MAX_FORM_VISITS):  # a damaged tree can point back at itself
        if node.get("/Resources") is not None or node.get("/Parent") is None:
            return node.get("/Resources")
        node = node["/Parent"].get_object()
    raise ValueError("the page tree does not end")


def _what_is_drawn(source: Any) -> _Drawing:
    drawing = _Drawing()
    try:
        contents = source.get_contents()
        resources = _page_resources(source)
        drawing.add(contents.get_data() if contents is not None else b"", resources)
        if not _commands_are_whole(source):
            drawing.not_known()
        drawing.add_notes(source.get("/Annots"), resources)
    except Exception:
        # Not knowing is a reason to look at the page, not to call it blank.
        logger.info("The drawing commands of a PDF page could not be read", exc_info=True)
        drawing.not_known()
    return drawing


def _commands_are_whole(source: Any) -> bool:
    """False if a part of the page's commands is missing from the file or cannot be unpacked."""
    listed = source.get("/Contents")
    if listed is None or (_present(listed) is None and not hasattr(source.raw_get("/Contents"), "idnum")):
        return True  # no commands at all, or a plain "null"
    for item in listed if isinstance(listed, list) else [listed]:
        part = item.get_object()
        if not hasattr(part, "get_data"):
            return False
        if len(getattr(part, "_data", b"")) > EMPTY_PACKED_BYTES and not part.get_data():
            return False
    return True


def _present(item: Any) -> Any:
    """The object itself, or None for PDF's own "null" and for an object the file does not hold."""
    from pypdf.generic import NullObject  # pypdf is loaded only once a PDF is read

    found = item.get_object() if item is not None else None
    return None if isinstance(found, NullObject) else found


class _Drawing:
    """What a page draws, with the forms, patterns and notes it uses.

    Only what the page uses counts: many files list every picture of the
    document in the resources of each page.
    """

    def __init__(self) -> None:
        self.pixels = 0
        self.total_bytes = 0  # The drawing commands, without picture data.
        self.shape_bytes = 0  # The same without strings and text commands.
        self.strokes = 0
        self.text_in_notes = False
        self._seen: set[tuple[Any, ...]] = set()

    def not_known(self) -> None:
        """Something here could not be followed, so the page may hold a scan."""
        self.pixels = max(self.pixels, LARGE_PICTURE_PIXELS)

    def add(self, program: bytes, resources: Any) -> None:
        commands, pixels, picture_bytes, complete = _without_data(program)
        self.pixels += pixels
        if not complete:
            self.not_known()
        self.total_bytes += len(program) - picture_bytes
        self.shape_bytes += len(commands) - _text_bytes(commands)
        if self.total_bytes < DRAWN_PAGE_BYTES:  # A longer program counts by its length alone.
            self.strokes += _painted_strokes(commands)
        for kind, use in _USES:
            names = sorted(set(use.findall(commands)))
            listed = resources.get_object().get(kind) if names and resources is not None else None
            listed = listed.get_object() if listed is not None else {}
            for name in names:
                item = listed.get("/" + _plain_name(name))
                if item is None:
                    self.not_known()
                else:
                    self._follow(item, resources)

    def add_notes(self, notes: Any, resources: Any) -> None:
        """Stamps, form fields and other notes that are painted on top of the page."""
        for note in map(_present, _present(notes) or ()):
            if note is None or note.get("/Subtype") in _NOT_PAINTED_NOTES or int(note.get("/F", 0)) & _HIDDEN_NOTE:
                continue
            looks = _present(note.get("/AP"))
            look = looks.raw_get("/N") if looks is not None and "/N" in looks else None
            shown = _present(look)
            if shown is not None and not hasattr(shown, "get_data"):
                state = note.get("/AS")  # One look for each state, such as a ticked box.
                look = shown.raw_get(state) if state in shown else None
                shown = _present(look)
            if shown is not None:
                before = self.total_bytes - self.shape_bytes
                self._follow(look, resources)
                self.text_in_notes |= self.total_bytes - self.shape_bytes > before

    def _follow(self, reference: Any, resources: Any) -> None:
        item = reference.get_object()
        if item.get("/Subtype") == "/Image":
            self.pixels += int(item.get("/Width", 0)) * int(item.get("/Height", 0)) or LARGE_PICTURE_PIXELS
        elif hasattr(item, "get_data"):  # A form or a tile. A pattern without data is a colour gradient.
            key = _form_key(reference, item)
            if key in self._seen:
                return
            if len(self._seen) >= MAX_FORM_VISITS:
                self.not_known()
                return
            self._seen.add(key)
            self.add(item.get_data(), item.get("/Resources", resources))


def _plain_name(name: bytes) -> str:
    """"/Im#200" in the commands is the name "Im 0"."""
    raw = re.sub(rb"#([0-9A-Fa-f]{2})", lambda match: bytes([int(match[1], 16)]), name)
    try:
        return raw.decode()
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _text_bytes(commands: bytes) -> int:
    """The length of the parts that show text (BT ... ET)."""
    total, start = 0, None
    for match in _TEXT_PART_RE.finditer(commands):
        if match[1] == b"BT":
            start = match.start() if start is None else start
        elif start is not None:
            total, start = total + match.end() - start, None
    return total


def _painted_strokes(commands: bytes) -> int:
    """How many path segments a page paints. A path that only clips paints nothing."""
    painted = waiting = 0
    for match in _PATH_RE.finditer(commands):
        operator = match[1]
        if operator in (b"re", b"l", b"c", b"v", b"y"):
            waiting += 1
            continue
        if operator != b"n":
            painted += waiting
        waiting = 0
    return painted


def _form_key(raw_item: Any, item: Any) -> tuple[Any, ...]:
    ref = raw_item if hasattr(raw_item, "idnum") else getattr(item, "indirect_reference", None)
    if ref is not None and hasattr(ref, "idnum"):
        return ("ref", ref.idnum, getattr(ref, "generation", 0))
    return ("id", id(item))


def _string_end(program: bytes, start: int) -> int | None:
    depth = 0
    for match in _STRING_PART_RE.finditer(program, start):
        if match[0] == b"(":
            depth += 1
        elif match[0] == b")":
            depth -= 1
            if not depth:
                return match.end()
    return None


def _without_data(program: bytes) -> tuple[bytes, int, int, bool]:
    """The bare commands, the pixels and bytes of the pictures written into them, and whether all could be followed.

    A string or a picture without an end stops the reading: what follows may be anything.
    """
    kept: list[bytes] = []
    pixels = picture_bytes = pos = 0
    complete = True
    while found := _DATA_RE.search(program, pos):
        kept.append(program[pos:found.start()])
        if found[0] == b"%":
            line_end = re.compile(rb"[\r\n]").search(program, found.end())
            end = line_end.end() if line_end else len(program)
        elif found[0] == b"(":
            end = _string_end(program, found.start())
        else:
            head = _INLINE_ID_RE.search(program, found.end(), found.end() + 4096)
            header = program[found.end():head.start() + 1] if head else b""
            if b"/" not in header:  # not a picture after all
                kept.append(found[0])
                pos = found.end()
                continue
            data_end = _INLINE_EI_RE.search(program, head.end() + 1)
            end = data_end.end() if data_end else None
            if data_end:
                width, height = _INLINE_WIDTH_RE.search(header), _INLINE_HEIGHT_RE.search(header)
                pixels += (int(width[1]) * int(height[1]) if width and height else 0) or LARGE_PICTURE_PIXELS
                picture_bytes += max(0, data_end.start() - head.end() - 1)
        if end is None:
            complete, pos = False, len(program)
            break
        kept.append(b" ")
        pos = end
    kept.append(program[pos:])
    return b"".join(kept), pixels, picture_bytes, complete


# Letters drawn as one sign. pypdf gives the sign's name when the font has no character map for it.
_LETTERS_NAME_RE = re.compile(r"/(?:f_f_i|f_f_l|f_[fijlbhk])(?=[a-z])|(?<!\w)/T_h(?=[a-z])|(?<=[^\W\d_])/f_f(?![\w/])")
# Fewer different words with such names than this may just as well be paths or formulas.
_MIN_NAMED_WORDS = 3
_NAMED_TOKEN_RE = re.compile(r"(?<!\S)[^\s/]{0,60}/[fT]_[^\s]{1,120}")
_JOINED_SIGNS = {code: unicodedata.normalize("NFKC", chr(code)) for code in range(0xFB00, 0xFB07)}
_HYPHENS = "-\u2010\u00ad"
_WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
# The end of one line and the start of the next. Nothing that looks like an address, a path or code fits.
_SPLIT_LEFT_RE = re.compile(r"(?P<before>[(\[{\"'\u201c\u2018\u201e\u00ab\u00bf\u00a1]*(?:[^\W\d_]+['\u2019])?)(?P<parts>(?:[^\W\d_]+-)*)(?P<word>[^\W\d_]{2,})[-\u2010\u00ad]")
_SPLIT_RIGHT_RE = re.compile(r"(?P<word>[^\W\d_]+)(?P<rest>(?:['\u2019-][^\W\d_]+)*[-\u2010\u00ad]?(?:(?!:\d)[^\w\s/@\\-]+\d*)?(?:(?<=[\u2014\u2013]).*)?)")
_SPLIT_PLACE_RE = re.compile(r"(?<!\S)\S{1,60}[-\u2010\u00ad][ \t]*\r?\n[ \t]*\S+")
# Columns set apart by spaces, table lines, and "name = value".
_NOT_PROSE_RE = re.compile(r"\S(?:[ ]{3,}|\t+)\S|\||^\s*[\w.]+\s*=\s")
# "short- and long-term": the hyphen stands for the rest of the word.
_CONJUNCTIONS = frozenset({"and", "or", "to", "und", "oder", "bis", "et", "ou", "y", "o", "e", "en", "of"})
_KEEP_HYPHEN_AFTER = frozenset({"self", "well", "non", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"})
_KEEP_HYPHEN_BEFORE = frozenset({"associated", "based", "dependent", "driven", "free", "induced", "limited", "related", "reviewed", "specific", "tailed"})


def _joined_word(left: re.Match[str], right: re.Match[str], hyphen: str, words: set[str]) -> str | None:
    """The word that was split, with or without its hyphen, or None when this is not a split word."""
    parts, first, second, rest = left["parts"], left["word"], right["word"], right["rest"]
    tail = second.lower()
    whole, hyphenated = f"{parts}{first}{second}", f"{parts}{first}-{second}"
    # "state-of-the-" and "art": the rest of a compound may stand on either line.
    more = re.match(r"(?:-[^\W\d_]+)*", rest)[0]
    if hyphen == "\u00ad" or {whole.lower(), (whole + more).lower()} & words:
        return whole
    if {hyphenated.lower(), (hyphenated + more).lower()} & words:
        return hyphenated
    if tail in _CONJUNCTIONS and not more and not parts:
        return None
    if not second[0].islower():
        return whole if first in ("Mc", "Mac") else hyphenated if first[0].isupper() else None
    if (
        first.lower() in _KEEP_HYPHEN_AFTER
        or tail in _KEEP_HYPHEN_BEFORE
        or (len(tail) <= 3 and more)
        or (parts and (len(first) <= 3 or {first.lower(), tail} & words))
    ):
        return hyphenated
    return whole


def _join_split_words(text: str, words: set[str]) -> str:
    lines = text.split("\n")
    out: list[str] = []
    fenced = False
    n = 0
    while n < len(lines):
        line = lines[n]
        n += 1
        if line.lstrip().startswith("```"):
            fenced = not fenced
        for _ in range(3):  # A long word can be split more than once.
            cut = line.rstrip()
            if fenced or n >= len(lines) or not cut or cut[-1] not in _HYPHENS:
                break
            if _NOT_PROSE_RE.search(cut) or _NOT_PROSE_RE.search(lines[n]):
                break
            start = max(cut.rfind(" "), cut.rfind("\t")) + 1
            following = lines[n].strip()
            token = following.split(None, 1)[0] if following else ""
            if max(len(cut) - start, len(token)) > 60:
                break
            left, right = _SPLIT_LEFT_RE.fullmatch(cut, start), _SPLIT_RIGHT_RE.fullmatch(token)
            if not left or not right or (word := _joined_word(left, right, cut[-1], words)) is None:
                break
            # The rest of the next line stays a line of its own.
            line, lines[n] = f"{cut[:start]}{left['before']}{word}{right['rest']}", following[len(token):].lstrip()
            if lines[n]:
                break
            n += 1
        out.append(line)
    return "\n".join(out)


def tidy_text_layers(pages: list[PdfPage]) -> None:
    """Put back together what typesetting took apart, so that a search for the word finds it.

    A word split at the end of a line becomes one word again, and the line ends after it. Whether its
    hyphen belongs to it ("well-known") is looked up in the rest of the document first.
    """
    named = {token for page in pages if page.engine == "pypdf" for token in _NAMED_TOKEN_RE.findall(page.text)
             if _LETTERS_NAME_RE.search(token)}
    for page in pages:
        if page.engine == "pypdf" and len(named) >= _MIN_NAMED_WORDS:
            page.text = _NAMED_TOKEN_RE.sub(_letters_for_names, page.text)
        page.text = page.text.translate(_JOINED_SIGNS)
    # Words seen whole somewhere in the document. The two halves of a split word are not words.
    words = {word.lower() for page in pages for word in _WORD_RE.findall(_SPLIT_PLACE_RE.sub(" ", page.text))}
    for page in pages:
        page.text = _join_split_words(page.text, words)


def _letters_for_names(token: re.Match[str]) -> str:
    text = _LETTERS_NAME_RE.sub(lambda name: name[0][1:].replace("_", ""), token[0])
    # A path, an address or a formula has more of these signs than the names of the letters.
    return token[0] if re.search(r"[/_@\\=]|\w\.\w", text) else text


def read_pdf_pages(reader_cls: Any, content: bytes) -> list[PdfPage]:
    """The pages of a PDF, or none if the file cannot be opened."""
    if reader_cls is None:
        return []
    try:
        reader = reader_cls(io.BytesIO(content), strict=False)
        if getattr(reader, "is_encrypted", False) and not reader.decrypt(""):
            return []
        return look_at_pages(reader)
    except Exception as exc:
        logger.warning("PDF could not be opened by pypdf: %s", type(exc).__name__)
        return []


def page_ranges(numbers: Iterable[int]) -> str:
    """[2, 3, 4, 9] as "2-4, 9"."""
    spans: list[list[int]] = []
    for number in sorted(set(numbers)):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in spans)


def parse_page_ranges(spec: str) -> set[int]:
    """Parse "2-4, 9" back into {2, 3, 4, 9}."""
    numbers: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_str, end_str = token.split("-", 1)
            if start_str.strip().isdigit() and end_str.strip().isdigit():
                start, end = int(start_str.strip()), int(end_str.strip())
                if start <= end:
                    numbers.update(range(start, end + 1))
        elif token.isdigit():
            numbers.add(int(token))
    return numbers


def is_unread(page: PdfPage) -> bool:
    """Nothing could be read, or only words nobody should rely on. Such words stay searchable."""
    # "darkline,tesseract": the typed table of a page beside what was read from its picture.
    least = max(RELIABLE_CONFIDENCE.get(engine, 0.0) for engine in page.engine.split(","))
    guessed = page.state == "ocr" and page.confidence < least
    return page.state == "unread" or guessed


def reading_report(pages: list[PdfPage]) -> dict[str, str]:
    """What was read and what was not, for the document's metadata."""
    report = {"pages_total": str(len(pages))}
    for state, key in (("ocr", "pages_ocr"), ("unread", "pages_unread"), ("picture", "pages_without_words"), ("blank", "pages_blank")):
        numbers = [page.number for page in pages if (is_unread(page) if state == "unread" else page.state == state)]
        if numbers:
            report[key] = page_ranges(numbers)
    if any(page.state == "unread" and page.not_sent for page in pages):
        report["cloud_reading"] = "off"
    return report


def reading_warnings(metadata: dict[str, str]) -> list[str]:
    if metadata.get("extraction_method") == "pdf_failed" and metadata.get("pages_total") == "0":
        return [UNREADABLE_PDF_WARNING]
    unread = metadata.get("pages_unread")
    if not unread:
        return []
    one = unread.isdigit()
    warning = (
        f"{'Page' if one else 'Pages'} {unread} of {metadata.get('pages_total', '?')} "
        f"could not be fully read, so answers may miss what is on {'it' if one else 'them'}."
    )
    if metadata.get("cloud_reading") == "off":
        warning += " Cloud reading is off, so no page was sent to a model on another computer."
    return [warning]


def reading_confidence(pages: list[PdfPage]) -> float:
    """The mean over pages that hold something. An unread page counts as zero."""
    scores = [0.0 if is_unread(page) else page.confidence for page in pages if page.state not in ("blank", "picture")]
    return sum(scores) / len(scores) if scores else 0.0
