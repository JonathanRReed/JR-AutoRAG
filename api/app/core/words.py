"""Cut a text into the words that keyword search and the checks of an answer compare, in every alphabet."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from typing import NamedTuple

_ASCII_WORDS = re.compile(r"[a-z0-9]+")
# Accents of Latin, Greek and Cyrillic letters, the short vowels of Arabic and Hebrew, and the Arabic stretch sign.
# People often leave them out when they type a question.
_LEFT_OUT = re.compile("[\u0300-\u036f\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u0610-\u061a\u0640\u064b-\u065f\u0670]")
# These are written without spaces between words, or (Korean) with endings joined to them: every two letters are a "word".
_JOINED = "\u0e00-\u0eff\u1000-\u109f\u1100-\u11ff\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"
_JOINED_LETTER = re.compile(f"[{_JOINED}]")
# A mark that names a source, in every form the checks of an answer know.
_CITATION = r"(?:\[(?:Source:\s?)?\d{1,9}\]|\((?:Doc|Source):[^)\n]{1,300}\)|\[ChunkID:[^\]\n]{1,300}\])"
_CITATIONS = rf"(?:[^\S\n]*+{_CITATION}[,;]?)"
# Chinese and Japanese put no space after the full stop, only a closing quote or a citation.
_CLOSERS = "\u300d\u300f\uff09\u3011\u201d\u2019"
_SENTENCE_END = (
    rf"[.!?\u061f\u06d4\u0964\u0965](?P<cited>(?>(?:{_CITATIONS}+(?=\s|\Z))?))(?P<gap>\s+)"
    rf"|[\u3002\uff01\uff1f](?![\u3002\uff01\uff1f])[{_CLOSERS}]*+(?P<cited_joined>(?>{_CITATIONS}*))(?!\[)(?P<gap_joined>\s*)"
)
_SENTENCE_ENDS = re.compile(_SENTENCE_END)
_SENTENCE_OR_LINE_ENDS = re.compile(rf"{_SENTENCE_END}|(?P<line>\n+)")
# "[1] The fee is 130 euros. [2] The office is closed." and "1. [1] The fee is 130 euros." name the source first.
_SOURCE_FIRST = re.compile(rf"\s*{_CITATION}|[-*#>(\s]*(?:\d{{1,3}}|[^\W\d_])[.](?=\s+{_CITATION})")


def sentence_parts(text: str, lines: bool = False) -> list[str]:
    """The sentences, and between each two of them what stood there. With ``lines``, a new line ends a sentence too.

    A citation after the full stop belongs to the sentence before it: "The fee is 130 euros. [1] The office is closed. [2]".
    """
    parts, start = [], 0
    for end in (_SENTENCE_OR_LINE_ENDS if lines else _SENTENCE_ENDS).finditer(text):
        kind = "line" if lines and end["line"] is not None else "gap" if end["gap"] is not None else "gap_joined"
        stop, after = end.span(kind)
        cited = "" if kind == "line" else end["cited" if kind == "gap" else "cited_joined"]
        if cited[:1].isspace() and (
                _SOURCE_FIRST.match(text, start) or _SOURCE_FIRST.match(text, max(start, text.rfind("\n", start, stop) + 1)) or text[after:after + 1].islower()):
            stop -= len(cited)
            after = stop + len(cited) - len(cited.lstrip())
        parts += [text[start:stop], text[stop:after]]
        start = after
    return [*parts, text[start:]]


def split_sentences(text: str, lines: bool = False) -> list[str]:
    return sentence_parts(text, lines)[::2]


def join_selected_sentences(selected: Iterable[tuple[int, str]]) -> str:
    """Restore source order and mark gaps between excerpts."""
    parts = []
    previous = None
    for index, sentence in sorted(selected, key=lambda item: item[0]):
        # Compression can receive a gap already marked during retrieval.
        if previous is not None and index > previous + 1 and not sentence.startswith("… "):
            parts.append("…")
        parts.append(sentence)
        previous = index
    return " ".join(parts)


@lru_cache(maxsize=1)
def _patterns() -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """Words, runs of joined letters in them, and words with soft hyphens.

    Vowel signs belong to the letter before, but Python's ``\\w`` leaves them out.
    """
    signs = "".join(chr(code) for code in range(0x0300, 0xfe30) if unicodedata.category(chr(code)) in ("Mn", "Mc"))
    letter = rf"(?:[^\W_]|[{signs}\u200c\u200d])"
    return (
        re.compile(rf"(?:[^\W_]|[{signs}])+"),
        re.compile(rf"[{_JOINED}]+|[^{_JOINED}]+"),
        re.compile(rf"(?<!{letter}){letter}+(?:\u00ad+{letter}+)+"),
    )


@lru_cache(maxsize=1)
def _signs() -> dict[int, str]:
    """Signs that hold letters or digits, such as ™, ¹, ª and ℃, stand apart from the word beside them. Digits become 0 to 9."""
    # Joiners and the mark that colours an emoji can't be seen. An apostrophe ends a word in each of its forms.
    table = {0x00ad: " ", 0x200c: "", 0x200d: "", **dict.fromkeys(range(0xfe00, 0xfe10), ""), 0x02bb: " ", 0x02bc: " "}
    for code in range(0x80, 0x20000):
        kind = unicodedata.category(chr(code))
        if kind == "Nd":
            table[code] = str(unicodedata.decimal(chr(code)))
        elif (plain := unicodedata.normalize("NFKD", chr(code))) != chr(code) and (
                kind in ("No", "So") or unicodedata.decomposition(chr(code)).startswith(("<super>", "<sub>"))):
            table[code] = f" {plain} "
    return table


def _plain(text: str) -> str:
    """Without capitals, accents and other forms of the same letter."""
    if text.isascii():
        return text.lower()
    plain = unicodedata.normalize("NFKD", text.translate(_signs())).casefold()
    return unicodedata.normalize("NFC", _LEFT_OUT.sub("", plain))


def words(text: str) -> list[str]:
    if text.isascii():
        return _ASCII_WORDS.findall(text.lower())
    found, parts, broken = _patterns()
    if "\u00ad" in text:
        # It shows where a word may break, but many PDFs use it as a real hyphen. So the word counts whole and in parts.
        text = broken.sub(lambda word: f"{word[0].replace(chr(0xad), '')} {word[0]}", text)
    return [word for run in found.findall(_plain(text)) for part in parts.findall(run) for word in _pairs(part)]


def _pairs(part: str) -> list[str]:
    if len(part) < 3 or not re.match(f"[{_JOINED}]", part):
        return [part]
    return [part[at:at + 2] for at in range(len(part) - 1)]


def says_something(word: str, shortest: int) -> bool:
    """Long enough to compare. Two letters are, in an alphabet that joins its words."""
    return len(word) >= shortest or (len(word) == 2 and _JOINED_LETTER.match(word) is not None)


def content_words(text: str, shortest: int = 3) -> list[str]:
    """The words without numbers and without the short ones."""
    return [word for word in words(text) if says_something(word, shortest) and not any(ch.isdigit() for ch in word)]


@lru_cache(maxsize=8)
def _compound(inside: str, after: str) -> re.Pattern[str]:
    letter = _patterns()[0].pattern
    return re.compile(rf"(?<!\w){letter}(?:[{re.escape(inside)}]{letter})*" + (f"{re.escape(after)}?" if after else ""))


def words_and_values(text: str, inside: str, after: str = "", shortest: int = 3) -> set[str]:
    """The words, and whole values such as "2024-05-01", "v2.1" and "50%", with the signs that may stand in or after one."""
    found: set[str] = set()
    for token in _compound(inside, after).findall(_apart(_plain(text))):
        parts = _patterns()[1].findall(token) if _JOINED_LETTER.search(token) else [token]
        for part in parts:
            if any(ch.isdigit() for ch in part):
                found.add(part.strip(inside) if len(parts) > 1 else part)
            else:
                found.update(word for word in _pairs(part) if says_something(word, shortest))
    return found


_BORDER = re.compile(rf"(?<=[{_JOINED}])(?=[+-]?\d|[^\W{_JOINED}])|(?<=[^\W{_JOINED}])(?=[{_JOINED}])")


def _apart(text: str) -> str:
    """With a space between letters that need none and a number or a word in other letters."""
    return text if text.isascii() else _BORDER.sub(" ", text)


_NUMBER_SIGNS = re.compile(r"(?<=\d)(?:(?P<group>\u066c|\uff0c(?=\d{3}(?!\d)))|(?P<point>[\u066b\uff0e])(?=\d))"
                           r"|(?<=\d)(?P<gap>\s?)[\u066a\uff05]|\uff0d(?=\d)")


def _ascii_sign(sign: re.Match[str]) -> str:
    return "," if sign["group"] else "." if sign["point"] else "-" if sign["gap"] is None else f"{sign['gap']}%"


def plain_numbers(text: str) -> str:
    """The text with the digits 0 to 9 and the signs , . - % in its numbers, and each apart from letters that need no space."""
    if text.isascii():
        return text
    return _apart(_NUMBER_SIGNS.sub(_ascii_sign, "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in text)))


def count_words(text: str) -> int:
    """About how many words a sentence has. Two joined letters count as one."""
    return max(len(text.split()), len(_JOINED_LETTER.findall(text)) // 2)


def is_other_alphabet(text: str) -> bool:
    """Whether most letters are none of the Latin alphabet."""
    letters = [ch for ch in text if ch.isalpha()]
    return 2 * sum(ord(ch) > 0x24f and not 0x1e00 <= ord(ch) < 0x1f00 for ch in letters) > len(letters)


# Vietnamese "không" is "not", except in "hàng không" (aviation) and "phòng không" (air defence). A shop, a customer or a
# goods word ends in "hàng" too, and "phòng" alone is a room.
_SHOPS = "".join(rf"|(?<=\b{word} hàng )" for word in ("cửa", "nhà", "khách", "ngân", "đơn", "mặt", "giao", "bán", "nhận", "kiện", "lô"))
_AIR_DEFENCE = "".join(rf"(?<!\b{word} phòng )" for word in ("thống", "lượng", "lửa", "súng", "pháo", "đội", "địa", "vị", "chủng", "quân"))
# Words that turn a statement around, in the languages the checks are measured in. English has its own list in each check.
# Chosen on public texts that stand in all these languages and in English (XQuAD, FLORES-200).
_NOT = re.compile(r"\b(?:" + "|".join((
    r"(?:nicht|nichts|kein(?:e[mnrs]?|erlei|eswegs)?|(?-i:nie|NIE|^Nie)|niemals|niemand(?:e[mns])?|ohne|weder)",  # German
    r"(?:nunca|jamás|ningun[ao]s?|ningún|nadie|tampoco)",  # Spanish
    r"(?:fără|nimeni|nimic|niciodată)",  # Romanian
    r"(?:değil\w*|yok(?:tur|tu)?(?! e[dt])|hiç(?:bir)?|asla)",  # Turkish
    r"(?:не(?! менее| более)|нет|ни|никогда|нельзя|без|никто|ничего|невозможно)",  # Russian
    r"(?:δεν|(?<!\b[οη] )(?<!\b(?:οι|το|τα) )δε|μην?|όχι|χωρίς|ούτε|κανένα[ςν]?|καμία|καμιά)",  # Greek
    r"[وف]?(?:لا(?! (?:[يت]زال|سيما|بد))|لم|لن|ليس(?:ت|وا)?|بدون|دون)",  # Arabic
    r"(?:(?<!hay )(?:(?<!hàng )" + _SHOPS + ")" + _AIR_DEFENCE + r"không(?! (?:gian|khí|quân|chỉ|lâu sau))|chưa|chẳng(?! hạn)|đừng)",  # Vietnamese
)) + r")\b", re.IGNORECASE)
_NOT_HINDI_THAI = re.compile(
    r"(?<!\S)(?:नहीं|नही|न|ना|बिना)(?=[\s।,.!?]|$)"
    "|(?<!หรือ)ไม่(?!นาน|กี่|ว่า|เพียงแต่)|มิได้|ไร้(?!สาย)")

_KANA = re.compile("[\u3040-\u30ff]")  # Japanese has its own words with the letters below.
_NOT_CHINESE = re.compile(
    "(?<!不得)(?<![差对對必])不(?!同(?!意)|一(?!定)|公(?!开|開|布|佈)|[仅僅但断斷少过過久管论論列错錯幸至平等锈鏽丹]|服从|服從|得不|动产|動產)"
    "|(?<![淹沉埋出])[没沒](?![收落])|未(?![来來])|[无無](?![论論线線数數限辜]|人[机機驾駕潜潛]|[锡錫])|[并並]非|绝非|絕非")
# Short words and endings that mean something else in other languages count only beside a clue to their own.
_NOT_BESIDE = {
    "es": (re.compile(r"\b(?:que|[Ll]os|[Ll]as|[Ee]l|del|una|por)(?= [a-záéíóúñ])"), re.compile(r"(?:\b(?:sin|SIN)|^\W*Sin(?! [A-Z][a-z]))\b(?!\(| (?i:embargo|d(?:a|al|all\w*|ai|agli)|[a-z])\b)")),  # Spanish
    "ro": (re.compile(r"[ăîșşțţ]|\b(?:este|sunt|pentru)\b"), re.compile(r"\b(?:[Nn]u|NU|[Nn]ici(?:un|o|odată)?)\b|\b[Nn]-(?:a|o|au|ar|am|ai)\b")),  # Romanian
    # The ability endings identify Turkish even in sentences without distinctive letters.
    "tr": (re.compile(r"[ğışĞİŞ]|\b(?:bir|ve|[Bb]u|için|[a-zçğıöşü]{2,}(?:amaz|emez|abilir|ebilir)(?:ler|lar)?)\b"), re.compile(  # Turkish puts "not" inside the verb.
        r"(?<!olup )\b(?=\w{2,}m[aeıiuü])(?!(?-i:[A-ZÇĞİÖŞÜ](?:[a-zçğıöşü]+m[ae]z|[A-ZÇĞİÖŞÜ]+M[AE]Z)\b))"
        r"(?!namaz|damad|\w*(?:komedi|sermaye|hükmed)|temas|paslanmaz|[iİ]nanılmaz)(?:\w{2,}m(?:[ae](?:d[ıi](?!yor|r\b)|m[ıi]ş|m[ae]k|m[ae]s|z(?:\b|s|d|l[ae]r)|s[ae]\b|y[ae](?:c|n))|[ıiuü]yor)"
        r"|(?:ol|yap|et|kal|gel|git|al|ver|gör|bil|ed[ie]l|yapıl)m[ae]d[ae]n\b(?! önce))", re.IGNORECASE)),
}

_ALWAYS, _CHINESE, _JAPANESE = "always", "zh", "ja"
_LEADING_MARKS = re.compile(rf"^(?:{_CITATION}|\d+[.)](?=\s)|[-*…•|>“«\"\s])+")
# Portuguese "no" precedes a noun. One shared word like Spanish "os" or English "em" is insufficient.
_AFTER_NO = re.compile(r" (?!em\b|os\b|na\b|ao\b)[a-záéíóúãõç]{3,}\b")
_TITLE = re.compile(r" [A-Z][a-z]+'s [A-Z]")
# Clues for shared words such as French "pas" (Dutch "step") and Italian "non".
# Some words, like "não", identify their language on their own.
_CLUES = {
    "fr": frozenset("le la les des une un du dans au aux que pour sur et est sont il ne à avec qui ce elle ont mais plus".split()),
    "it": frozenset("il lo gli di nel nella per che una del della con da si sono è al alla e ha più degli dei questa essere anche possono dalla dagli".split()),
    "pt": frozenset("os uma não ao aos em na nas pelo pela com também são foi pode podem estão".split()),
    "nl": frozenset("het de een zijn er op van voor heeft te met om niet".split()),
    "sv": frozenset("ett den det och att är får för inte av till på som kan ska".split()),
}
_NEGATIVES = re.compile(
    r"\b(?:"
    r"(?P<fr>(?<!\bfaux )(?<!\bun )(?<!\bfranchir le )(?<!\bmarquer le )pas(?! (?:seulement|de deux|à pas)\b)"
    r"|sans(?![- ]s[eé]rif\b)|aucune?s?|jamais|rien)"
    r"|(?P<it>non(?!-| (?:solo|soltanto|profit|stop)\b)|nessun[oa]?|senza|niente|nulla)"
    r"|(?P<pt>não(?! (?:só|apenas)\b)|nenhumas?|nenhuns?|ninguém|sem)"
    r"|(?P<nl>niet(?! alleen\b)|geen|nooit|niets|zonder|niemand)"
    r"|(?P<sv>inte(?! (?:bara|enbart)\b)|ej|ingen|inget|inga|aldrig|utan(?! (?:också|även)\b))"
    r")\b")
# Look for endings directly in the kana. Skip adjectives, invitations, "might" and "must".
_NOT_JAPANESE = re.compile(
    r"(?<!かもしれ)(?<!なければなら)(?<!なくてはなら)(?<!あぶ)(?<!きた)(?<!おさ)(?<![少危幼汚切])な(?:い(?!か[?？])|かった)"
    r"|(?<!かもしれ)(?<!なければなり)(?<!なくてはなり)ません(?!か)")
_CONCORD = frozenset("nessuno nessuna nessun niente nulla ninguém nenhuma nenhum nenhuns nenhumas".split())
_VIETNAMESE_LETTER = re.compile("[ĐđƠơƯưẠ-ỹ]")


class Nots(NamedTuple):
    """Which words for "not" a sentence may hold, and whose short ones the rest of it speaks for."""
    found: frozenset[str]
    clues: frozenset[str]
    repeated: frozenset[str] = frozenset()

    def agree(self, other: "Nots") -> bool:
        """Compare negations using clues from these two sentences alone."""
        clues = self.clues | other.clues
        if _JAPANESE in clues:
            clues -= {_CHINESE}
        if "vi" in clues:
            clues -= {"it", "pt"}  # Vietnamese "não" means brain and "núi non" means mountains.
        if self.repeated.isdisjoint(clues) != other.repeated.isdisjoint(clues):
            return False
        return self.found.isdisjoint(clues) == other.found.isdisjoint(clues)


def find_nots(text: str, english: re.Pattern[str]) -> Nots:
    """Collect possible negations and language clues separately for each sentence."""
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if text and not text[0].isalpha():
        text = _LEADING_MARKS.sub("", text)
    if text.isupper() or text.istitle() and text.count(" ") >= 2:
        text = text.lower()
    plain = text if text.isascii() else _LEFT_OUT.sub("", text)
    found = {key for key, (_, word) in _NOT_BESIDE.items() if word.search(text)}
    clues = {key for key, (clue, _) in _NOT_BESIDE.items() if clue.search(text)}
    clues.add(_ALWAYS)
    if not text.isascii() and _VIETNAMESE_LETTER.search(text):
        clues.add("vi")
    lower = text.lower()
    tokens = set(lower.split())
    clues.update(key for key, hints in _CLUES.items() if not hints.isdisjoint(tokens))
    text = text.replace("\u2019", "'")
    if " n'" in text or text.startswith("n'"):
        clues.add("fr")
    if text.startswith("l'"):
        clues.add("it")
    if _NOT.search(plain) or (not text.isascii() and _NOT_HINDI_THAI.search(text)):
        found.add(_ALWAYS)
    portuguese = None
    for match in english.finditer(text):
        if match[0].lower() == "no":
            if match.start() and text[match.start() - 1] in '"“«':
                if _TITLE.match(text, match.end()):
                    continue
                found.add(_ALWAYS)
                break
            if portuguese is None:
                portuguese = "ão" in lower or len(tokens & _CLUES["pt"]) + ("o" in tokens) >= 2
            if portuguese and _AFTER_NO.match(lower, match.end()):
                continue
        found.add(_ALWAYS)
        break
    repeated = set()
    if not text.isascii() and _KANA.search(text):
        text = re.sub(r"『[^『』]*』|ない(?:わけでは|ことは|では|といけ)ない", " ", text)
        clues.add(_JAPANESE)
        if matches := _NOT_JAPANESE.findall(text):
            found.add(_JAPANESE)
            if len(matches) > 1:
                repeated.add(_JAPANESE)
    else:
        clues.add(_CHINESE)
        if not text.isascii() and _JOINED_LETTER.search(text) and _NOT_CHINESE.search(plain):
            found.add(_CHINESE)
    for match in _NEGATIVES.finditer(lower):
        # A capital in the middle of a sentence may be a name. Keep uppercase emphasis.
        if match.start() and text[match.start():match.end()].istitle():
            continue
        key = match.lastgroup
        if key is not None:
            # Negative concord expresses one negative. Swedish "inte ... utan" means "not ... but".
            if key in found and match[0] not in _CONCORD and match[0] != "utan":
                repeated.add(key)
            found.add(key)
    return Nots(frozenset(found), frozenset(clues), frozenset(repeated))
