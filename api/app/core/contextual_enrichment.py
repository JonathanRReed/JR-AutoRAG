"""The title and the sections of a text, read from its own lines."""

from __future__ import annotations

from bisect import bisect_right
import re

# A numbered heading on a line of its own, as in "FEDERALIST No. 51",
# "Chapter 3", "Article IV. Definitions" or "Appendix A: Terms".
# ``kind`` is the part before the number; ``general`` is the X in "X No. 5".
_LETTER_KINDS = frozenset({"appendix", "annex", "part", "exhibit", "schedule"})
_NUMBERED_HEADING = re.compile(
    r"^[ \t]*(?P<mark>#{1,6}[ \t]+)?(?P<title>"
    r"(?P<kind>(?i:chapter|part|section|article|book|title|appendix|annex|schedule|exhibit|act|scene|lesson|module"
    r"|unit|letter|essay|paper|clause)|(?P<general>[A-Z][\w.&'’-]*(?:[ \t]+[\w.&'’-]+){0,4}?)[ \t]+N[oO]\.)"
    r"[ \t]+(?P<num>\d+(?:\.\d+)*|(?:[IVXLCDM]{2,}|[IVX])(?=\b)|(?P<letter>[A-Z])(?=[ \t]*(?:[.:–—-]|$|\r)))"
    r"(?:[ \t]*[.:–—-][ \t]*(?P<sep_title>[^\s.\r\n][^\r\n]{0,159})"
    r"|[ \t]+(?P<space_title>[A-Z][^\r\n]{0,159})"
    r"|[.:]?))[ \t\r]*$",
    re.MULTILINE,
)
_SENTENCE_END = (".", "!", "?", ":", ";", '"', "”", ")")
_ROMAN_PAGE = re.compile(
    r"^(?=[ivxlcdm]+$)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$",
    re.IGNORECASE,
)
# "Intro ...... 3" and "Intro    3": the end of a line in a table of contents.
_LEADER_TO_PAGE = re.compile(r"(?:(?:[.…·•][ \t]?){3,}[ \t]*|[ \t]{2,}|\t)(?:\d{1,4}|[ivxlcdm]+)$", re.IGNORECASE)


def _is_valid_heading_match(match: re.Match[str]) -> bool:
    """Check heading rules that depend on groups (single-letter kinds and sentence titles)."""
    if match["letter"] and match["letter"] not in "LCDM" and match["kind"].lower() not in _LETTER_KINDS:
        return False
    if len(match["num"]) > 1 and match["num"].isalpha() and not _ROMAN_PAGE.fullmatch(match["num"]):
        return False  # "Section LLC", "Paper LLM"
    subtitle = (match["sep_title"] or match["space_title"] or "").strip()
    if _LEADER_TO_PAGE.search(subtitle) or (subtitle.isdigit() and len(subtitle) < 4):
        return False  # "Chapter 1. Intro ...... 3" is a line of the contents, "Chapter 1 - 2" a page header.
    return not (subtitle.endswith(".") and len(subtitle.split()) > 4)


def _is_only_page_numbers(text: str) -> bool:
    """True for space, dot leaders and page numbers, as between the lines of a table of contents."""
    if len(text) > 2000:
        return False
    words = (word.strip(".…·•") for word in text.split())
    return all(not word or word.isdigit() or _ROMAN_PAGE.fullmatch(word) for word in words)


def _part_key(match: re.Match[str]) -> tuple[str, str]:
    return _same(match["kind"]), match["num"].upper()


def _contents_lines(headings: list[re.Match[str]], document_text: str) -> set[int]:
    """Where the entries of a table of contents start.

    They follow each other with no text between them, at least two are of the
    first one's kind ("Chapter 1", "Chapter 2"), and the first one comes again
    further on, where the document itself begins.
    """
    last_at = {_part_key(match): index for index, match in enumerate(headings)}
    found: set[int] = set()
    first = 0
    while first < len(headings):
        key = _part_key(headings[first])
        end = first + 1
        while (
            end < len(headings)
            and _part_key(headings[end]) != key
            and _is_only_page_numbers(document_text[headings[end - 1].end() : headings[end].start()])
        ):
            end += 1
        entries = headings[first:end]
        if last_at[key] >= end and sum(_part_key(entry)[0] == key[0] for entry in entries) > 1:
            found.update(entry.start() for entry in entries if not entry["mark"])
        first = end
    return found


def _ends_in_a_page_number(headings: list[re.Match[str]]) -> set[int]:
    """Where the lines start that are a heading with a page number behind it, as in a page header or a contents list.

    "Chapter 2. Methods 13" is one when "Chapter 2. Methods" or a bare "Chapter 2" is there too.
    With only the bare one, four digits are more likely a year: "Chapter 5. The Crisis of 1929".
    """
    subtitles: dict[tuple[str, str], set[str]] = {}
    for match in headings:
        subtitles.setdefault(_part_key(match), set()).add(_same(match["sep_title"] or match["space_title"] or ""))
    found: set[int] = set()
    for match in headings:
        name = re.fullmatch(r"(.+?)\s+(\d{1,4})", _same(match["sep_title"] or match["space_title"] or ""))
        known = subtitles[_part_key(match)]
        if name and not match["mark"] and (name[1] in known or ("" in known and len(name[2]) < 4)):
            found.add(match.start())
    return found


def _with_repeated_kind(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Drop "X No. 5" lines unless there are at least two different numbers with the same X."""
    numbers: dict[str, set[str]] = {}
    for match in matches:
        if match["general"]:
            numbers.setdefault(_same(match["general"]), set()).add(match["num"].upper())
    return [match for match in matches if not match["general"] or len(numbers[_same(match["general"])]) >= 2]


def _same(name: str) -> str:
    """A name as compared with another: neither spacing nor capitals count."""
    return " ".join(name.split()).casefold()


def _numbered_headings(document_text: str, hash_headings: bool) -> tuple[list[re.Match[str]], set[int]]:
    """Numbered headings, and where the lines start that only look like one.

    Those are wrapped sentences, tables of contents and one-off 'X No. N' lines.
    """
    document_text = document_text.replace("\f", "\n")  # A page may start with a heading.
    candidates: list[re.Match[str]] = []
    rejected: set[int] = set()
    prev_end = -2
    for match in _NUMBERED_HEADING.finditer(document_text):
        if match["mark"] and not hash_headings:
            continue
        if not match["mark"]:
            rejected.add(match.start())  # Until it passes every check below.
        if not _is_valid_heading_match(match):
            continue
        next_start = match.end() + 1
        if next_start < len(document_text):
            next_end = document_text.find("\n", next_start)
            next_line = document_text[next_start : None if next_end < 0 else next_end].strip()
            if next_line and next_line[0].islower() and not _is_only_page_numbers(next_line):
                continue
        line_end = match.start() - 1
        before = document_text[document_text.rfind("\n", 0, max(0, line_end)) + 1 : max(0, line_end)].strip()
        if (
            not before
            or len(before) < 40
            or before.endswith(_SENTENCE_END)
            or prev_end == line_end
            or _is_only_page_numbers(before)
        ):
            candidates.append(match)
            rejected.discard(match.start())
            prev_end = match.end()

    headings = _with_repeated_kind(candidates)
    contents = _contents_lines(headings, document_text) | _ends_in_a_page_number(headings)
    return _with_repeated_kind([match for match in headings if match.start() not in contents]), rejected | contents


class ContextualEnricher:
    """The title of a document, and the section a place in it belongs to."""

    def extract_document_title(
        self,
        document_text: str,
        filename: str = "",
        hash_headings: bool = True,
    ) -> str:
        """Extract document title from text or filename.

        Tries to find a title from:
        1. First heading in markdown/text
        2. Filename without extension

        A file with many numbered parts ("FEDERALIST No. 1" to "No. 85") is
        named after the file, because its first line names only the first part.

        ``hash_headings`` is False for the text of a Markdown upload. Its
        heading markers were removed when it was extracted, so a line that
        still starts with "# " is a comment inside a code block.
        """
        title = ""
        heading_match = re.search(r'^#[ \t]+(\S[^\r\n]*)\r?$', document_text, re.MULTILINE) if hash_headings else None
        if heading_match:
            title = heading_match.group(1).strip()
        else:
            first_line = document_text.split('\n', 1)[0].strip()
            if len(first_line) < 100 and not first_line.startswith("|") and (hash_headings or not re.match(r'^#{1,6}[ \t]+', first_line)):
                title = first_line

        if filename and (not title or self._names_one_part(title, document_text, hash_headings)):
            return re.sub(r'\.[^.]+$', '', filename).replace('_', ' ').replace('-', ' ')
        return title or "Untitled Document"

    @staticmethod
    def _names_one_part(title: str, document_text: str, hash_headings: bool) -> bool:
        """True when the title is one numbered part and the document has others like it."""
        part = _NUMBERED_HEADING.fullmatch(title)
        return (
            part is not None
            and _is_valid_heading_match(part)
            and any(
                _same(other["kind"]) == _same(part["kind"]) and _same(other["title"]) != _same(part["title"])
                for other in _numbered_headings(document_text, hash_headings)[0]
            )
        )

    def _index_headings(
        self,
        document_text: str,
        hash_headings: bool = True,
    ) -> tuple[list[int], list[str]]:
        """Where each section starts, and its name. Read once per document.

        ``hash_headings`` is False for the text of a Markdown upload, as in
        ``extract_document_title``. A line of capitals under a numbered
        heading is named after both: "FEDERALIST No. 51 > MADISON".
        """
        document_text = document_text.replace("\f", "\n")
        pattern = (
            r'^#+[ \t]+(\S[^\r\n]*)\r?$|^([A-Z][A-Z \t]{4,58}[A-Z])[ \t]*\r?$'
            if hash_headings
            else r'^()([A-Z][A-Z \t]{4,58}[A-Z])[ \t]*\r?$'
        )
        found, rejected = _numbered_headings(document_text, hash_headings)
        numbered = {match.start(): match for match in found}
        plain = {
            match.start(): match
            for match in re.finditer(pattern, document_text, re.MULTILINE)
            if match.start() not in rejected
        }
        starts: list[int] = []
        titles: list[str] = []
        # The numbered parts open here, the widest first: "Article I", then "Section 2".
        parts: list[re.Match[str]] = []
        for start in sorted({*numbered, *plain}):
            if start in numbered:
                heading = numbered[start]
                level = next((i for i, part in enumerate(parts) if _same(part["kind"]) == _same(heading["kind"])), None)
                if level is not None:
                    is_bare = not (heading["sep_title"] or heading["space_title"])
                    if _part_key(parts[level]) == _part_key(heading) and (
                        is_bare or _same(parts[level]["title"]) == _same(heading["title"])
                    ):
                        continue  # The part we are in, named again at the top of a page.
                    del parts[level:]
                parts.append(heading)
                title = heading["title"].strip()
            elif plain[start].group(1):
                title = plain[start].group(1).strip()
                parts = []
            else:
                capitals = " ".join(plain[start].group(2).split())
                title = f"{parts[-1]['title'].strip()} > {capitals}" if parts else capitals
            starts.append(start)
            titles.append(title)
        return starts, titles

    @staticmethod
    def extract_section_header(start: int, end: int, headings: tuple[list[int], list[str]]) -> str:
        """Name of the section that holds most of the characters from ``start`` to ``end``.

        Empty when the place is not known (``start`` below 0) or when most of
        it comes before the first heading.
        """
        if start < 0:
            return ""
        starts, titles = headings
        best, best_length = "", 0
        index = bisect_right(starts, start) - 1
        while index < len(starts) and (index < 0 or starts[index] < end):
            section_start = max(start, starts[index]) if index >= 0 else start
            section_end = min(end, starts[index + 1]) if index + 1 < len(starts) else end
            if section_end - section_start > best_length:
                best, best_length = titles[index] if index >= 0 else "", section_end - section_start
            index += 1
        return best
