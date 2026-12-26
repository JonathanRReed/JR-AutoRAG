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
_NOT = re.compile("|".join((
    r"\b(?:nicht|nichts|kein(?:e[mnrs]?|erlei|eswegs)?|nie|niemals|niemand(?:e[mns])?|ohne|weder)\b",  # German
    r"\b(?:nunca|jamás|ningun[ao]s?|ningún|nadie|tampoco)\b",  # Spanish
    r"\b(?:fără|nimeni|nimic|niciodată)\b",  # Romanian
    r"\b(?:değil\w*|yok(?:tur|tu)?(?! e[dt])|hiç(?:bir)?|asla)\b",  # Turkish
    r"\b(?:не(?! менее| более)|нет|ни|никогда|нельзя|без|никто|ничего|невозможно)\b",  # Russian
    r"\b(?:δεν|(?<!\b[οη] )(?<!\b(?:οι|το|τα) )δε|μην?|όχι|χωρίς|ούτε|κανένα[ςν]?|καμία|καμιά)\b",  # Greek
    r"\b[وف]?(?:لا(?! (?:[يت]زال|سيما|بد))|لم|لن|ليس(?:ت|وا)?|بدون|دون)\b",  # Arabic
    r"(?<!\S)(?:नहीं|नही|न|ना|बिना)(?=[\s।,.!?]|$)",  # Hindi
    "(?<!หรือ)ไม่(?!นาน|กี่|ว่า|เพียงแต่)|มิได้|ไร้(?!สาย)",  # Thai
    r"\b(?:(?<!hay )(?:(?<!hàng )" + _SHOPS + ")" + _AIR_DEFENCE + r"không(?! (?:gian|khí|quân|chỉ|lâu sau))|chưa|chẳng(?! hạn)|đừng)\b",  # Vietnamese
)), re.IGNORECASE)
_KANA = re.compile("[\u3040-\u30ff]")  # Japanese has its own words with the letters below.
_NOT_CHINESE = re.compile(
    "(?<!不得)(?<![差对對必])不(?!同(?!意)|一(?!定)|公(?!开|開|布|佈)|[仅僅但断斷少过過久管论論列错錯幸至平等锈鏽丹]|服从|服從|得不|动产|動產)"
    "|(?<![淹沉埋出])[没沒](?![收落])|未(?![来來])|[无無](?![论論线線数數限辜]|人[机機驾駕潜潛]|[锡錫])|[并並]非|绝非|絕非")
# Short words and endings that mean something else in other languages count only beside a clue to their own.
_NOT_BESIDE = (
    (re.compile(r"\b(?:que|[Ll]os|[Ll]as|[Ee]l|del|una|por)(?= [a-záéíóúñ])"), re.compile(r"(?:\b(?:sin|SIN)|^\W*Sin(?! [A-Z][a-z]))\b(?!\(| (?i:embargo|d(?:a|al|all\w*|ai|agli)|[a-z])\b)")),  # Spanish
    (re.compile(r"[ăîșşțţ]|\b(?:este|sunt|pentru)\b"), re.compile(r"\b(?:[Nn]u|NU|[Nn]ici(?:un|o|odată)?)\b|\b[Nn]-(?:a|o|au|ar|am|ai)\b")),  # Romanian
    (re.compile(r"[ğışĞİŞ]|\b(?:bir|ve|[Bb]u|için|[a-zçğıöşü]{2,}(?:amaz|emez|abilir|ebilir)(?:ler|lar)?)\b"), re.compile(  # Turkish puts "not" inside the verb.
        r"(?<!olup )\b(?!namaz|damad|\w*(?:komedi|sermaye|hükmed)|temas|paslanmaz|[iİ]nanılmaz)(?:\w{2,}m(?:[ae](?:d[ıi](?!yor|r\b)|m[ıi]ş|m[ae]k|m[ae]s|z(?:\b|s|d|l[ae]r)|s[ae]\b|y[ae](?:c|n))|[ıiuü]yor)"
        r"|(?:ol|yap|et|kal|gel|git|al|ver|gör|bil|ed[ie]l|yapıl)m[ae]d[ae]n\b(?! önce))", re.IGNORECASE)),
)


_ALWAYS, _CHINESE, _JAPANESE = -1, -2, -3  # "Not" whatever stands around it; unless Japanese does; Japanese does.


# Require two different, uncapitalized clues in one sentence. English words, names
# and titles cannot supply a missing clue in the other sentence.
_CLUES = {
    "fr": frozenset((
        "affirmé ainsi années ans après au aussi autorités autres aux avaient avait avant avec avoir billets cela celui "
        "certains ces cet cette chaque comme contre dans de depuis des deux devait disant du durant déclaré désormais "
        "elle elles enfants ensuite entre entrée est et faire fait fois fonctionne gens hauts il ils jour jours le lequel "
        "les leur leurs lors lorsqu lorsque lui mais moins musée même ne nombreuses ont ou ouverte ouvre où parle partie "
        "personnes peut peuvent plupart plusieurs presque proposé période quand quelques qui reste récemment selon "
        "seulement sont sous souvent système tant tous très un une vers ville visiteurs votre vous vraiment à également "
        "étaient était été être "
    ).split()),
    "it": frozenset((
        "affermato alcune alcuni alla alle altre altri altro anche ancora anni apre attività attraverso aveva avrebbe "
        "bisogno caso che ci città contro corso cui dal dall dalla degli dei del dell della delle detto di dichiarato "
        "dopo dovuto durante erano essere fatto figlio fino fosse gente giorno gli hanno il inoltre intero loro maggiore "
        "mai molti molto mondiale mondo museo negli nei nel nell nella nello nonostante nostro nuove nuovi oggi ora paese "
        "parla parte perché periodo persone più poche possono potere primo proprio punti può quale qualsiasi quando "
        "quanto quella quello questa queste questi questo regione rispetto ristorante sarebbe scienza secolo secondo "
        "sempre senza sono spesso stata stati stato stava stesso storia sua sul sulla sulle suo tra tre tutta tutti tutto "
        "ultimo un una vengono viaggio viene visitatori volte è "
    ).split()),
    "nl": frozenset((
        "aan aantal alleen andere avond bezoekers bij daarom dat de deze dus een eerste enkele gaan gaat gebeurt gebied "
        "gebieden gebruikt geen geloven geweest goed grote hebben heeft het hij hun jaar jaren je kinderen kleine kreeg "
        "kunnen kunt ligt maar maken manier meer meest meeste moet moeten mogelijk mogen naar nemen niet omdat onder ook "
        "parkeren plaats plek punten reizen staat stad tegen terwijl tijd tijdens toegang toen tussen twee tweede uit "
        "vaak vandaag veel verschillende volgende voor vooraf waar waardoor waarvan wanneer waren weinig werd werden "
        "werkt wonen worden wordt zal ze zegt zei zelfs zich zijn zoals zonder zou één "
    ).split()),
    "sv": frozenset((
        "alla alltid andra annars används att av bara beror betyder blev blivit bättre både börja började dag de delar "
        "denna deras dess dessa det detta där därför efter eftersom egna eller enligt ett exempel faktiskt finns flera "
        "flesta fortfarande från får fått för före förlorade förra första genom gjorde går gården gör göra hade han har "
        "hela här idag inget innan inom inte kallade kallas kan komma kommer kort kunde liksom länder längre medan medför "
        "mellan mycket människor många måste nya när nästan någon något några och också ofta olika om plats på sa sade "
        "sagt samma samtidigt senare senaste sitt skulle som staden står största säga säger säljer sätt så sådan tid "
        "tidigare tillbaka tillgång tror trots två ungefär utan uttalande vad vi viktigaste viktigt vilka vilken vilket "
        "vissa värld världen vår än är även år öppnar över "
    ).split()),
}
_NEGATIVES = re.compile(
    r"\b(?:(?P<fr>pas(?! seulement\b)|sans(?![- ]s[eé]rif\b)|aucune?s?|jamais|rien)"
    r"|(?P<it>(?<!(?i:núi) )non(?![-‐‑]| (?:solo|soltanto|profit|stop)\b)|nessun[oa]?|senza|niente|nulla)"
    r"|(?P<nl>niet(?! alleen\b)|geen|nooit|niets|zonder|niemand)"
    r"|(?P<sv>inte(?! (?:bara|enbart)\b)|ej|ingen|inget|inga|aldrig|utan(?! (?:också|även)\b)))\b")
_NOT_JAPANESE = re.compile(
    r"(?<!かもしれ)(?<!なければなら)(?<!なくてはなら)(?<!あぶ)(?<!きた)(?<!おさ)(?<![少危幼汚切])な(?:い(?!か[?？])|かった)"
    r"|(?<!かもしれ)(?<!なければなり)(?<!なくてはなり)ません(?!か)")
_OLD_WORDS = frozenset("the are were this that with from for und das ist los las el para por bir için ve este sunt pentru".split())
_WORD = re.compile(r"\b[^\W\d_]+\b")
_QUOTED = re.compile(r'"[^"\n]*"|“[^“”]*”|«[^«»]*»|『[^『』]*』')


def _markers(text: str, kana: bool) -> tuple[str, ...]:
    if kana:
        if "ない" not in text and "なかった" not in text and "ません" not in text:
            return ()
        text = re.sub(r"ない(?:わけでは|ことは|では|といけ)ない", "", _QUOTED.sub("", text))
        match = _NOT_JAPANESE.search(text)
        if match:
            return ("ja", "ja") if _NOT_JAPANESE.search(text, match.end()) else ("ja",)
        return ()
    found = []
    superlative = "jamais" in text and re.search(r"\b(?:le|la|les) (?:plus|moins)\b", text, re.I)
    for match in _NEGATIVES.finditer(text):
        if match[0] == "jamais" and superlative:
            continue
        if found and match[0] in {"nessuno", "nessuna", "nessun", "niente", "nulla", "utan"}:
            continue
        if match.lastgroup:
            found.append(match.lastgroup)
            if len(found) == 2:
                break
    return tuple(found)


def _languages(text: str) -> set[str]:
    tokens = set(_WORD.findall(_QUOTED.sub("", text)))
    if any(word.lower() in _OLD_WORDS for word in tokens):
        return {"old"}
    return {key for key, hints in _CLUES.items() if len(tokens & hints) >= 2}


class Nots(NamedTuple):
    """Which words for "not" a sentence may hold, and whose short ones the rest of it speaks for."""
    found: frozenset[int]
    clues: frozenset[int]
    text: str = ""
    markers: tuple[str, ...] = ()

    def agree(self, other: "Nots") -> bool:
        """Whether both say "not" or neither does. Only these two sentences decide what their short words mean."""
        clues = self.clues | other.clues
        if _JAPANESE in clues:
            clues -= {_CHINESE}
        left, right = self.found.isdisjoint(clues), other.found.isdisjoint(clues)
        if not left or not right or self.markers == other.markers:
            return left == right
        if _JAPANESE in clues:
            language = "ja"
        else:
            languages = _languages(self.text) | _languages(other.text)
            if "old" in languages:
                return True
            languages.intersection_update(self.markers + other.markers)
            if len(languages) != 1:
                return True
            language = languages.pop()
        a, b = self.markers.count(language), other.markers.count(language)
        if a == b or not (a and b):
            return a == b
        # A shorter answer may quote just one of two negative clauses.
        x, y = self.text.rstrip(" .。"), other.text.rstrip(" .。")
        return x in y or y in x


def find_nots(text: str, english: re.Pattern[str]) -> Nots:
    """Collect language clues and possible negatives in a single sentence."""
    text = " ".join(unicodedata.normalize("NFC", text).split())
    plain = text if text.isascii() else _LEFT_OUT.sub("", text)
    found = {number for number, (_, word) in enumerate(_NOT_BESIDE) if word.search(text)}
    if english.search(text.replace("\u2019", "'")) or _NOT.search(plain):
        found.add(_ALWAYS)
    if not text.isascii() and _JOINED_LETTER.search(plain) and _NOT_CHINESE.search(plain):
        found.add(_CHINESE)
    clues = {number for number, (clue, _) in enumerate(_NOT_BESIDE) if clue.search(text)}
    kana = _KANA.search(text) is not None
    markers = () if _ALWAYS in found else _markers(text, kana)
    return Nots(frozenset(found), frozenset(clues | {_ALWAYS, _JAPANESE if kana else _CHINESE}), text, markers)
