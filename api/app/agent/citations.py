"""Short citation ids: which index, which document, which version of its text, and from where to where.

All names are made with a secret of the index. Without it nobody can test whether a guessed text gives the same letters.

``k3fa7q2m9x4t6b8c2d5e-1a4-9c``: four letters name the index, eight the document, six the version of the text, two are a
check against typing errors. Then the start and the length. Nothing is stored for them, so they need no upkeep.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import NamedTuple

_LETTERS = "0123456789abcdefghjkmnpqrstvwxyz"  # Without i, l, o and u, which are easy to misread.
_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"
_INDEX, _DOCUMENT, _VERSION, _CHECK = 4, 8, 6, 2
_LENGTH = _INDEX + _DOCUMENT + _VERSION + _CHECK
PATTERN = re.compile(rf"(?<![0-9A-Za-z-])[0-9A-Za-z]{{{_LENGTH}}}-[0-9A-Za-z]{{1,7}}-[0-9A-Za-z]{{1,7}}(?![0-9A-Za-z-])")


class Citation(NamedTuple):
    index: str
    document: str
    version: str
    start: int
    end: int

    def __str__(self) -> str:
        names, place = self.index + self.document + self.version, f"-{_base36(self.start)}-{_base36(self.end - self.start)}"
        return names + _short(names + place, _CHECK) + place


def _short(text: str, letters: int) -> str:
    number = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> (64 - 5 * letters)
    return "".join(_LETTERS[(number >> 5 * place) & 31] for place in reversed(range(letters)))


def version_name(version: str) -> str:
    return _short(version, _VERSION)


class Seal:
    """Gives the names and versions that may be shown. The secret itself never leaves this object."""

    def __init__(self, secret: bytes) -> None:
        self._secret = secret
        self.index = _short(self.of("index"), _INDEX)

    def __repr__(self) -> str:
        return "Seal()"

    def of(self, *parts: str) -> str:
        """64 letters that only this index can make from these parts."""
        text = "".join(f"{len(part)}:{part}" for part in parts)
        return hmac.new(self._secret, text.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()

    def document(self, document_id: str) -> str:
        return _short(self.of("document", document_id), _DOCUMENT)

    def version(self, document: str, text_sha256: str) -> str:
        """The version of one document, by its name here. The same text in another document has another version."""
        return self.of("text", document, text_sha256)


def _base36(number: int) -> str:
    digits = ""
    while number:
        number, digit = divmod(number, 36)
        digits = _DIGITS[digit] + digits
    return digits or "0"


def looks_like_one(text: str) -> bool:
    return PATTERN.fullmatch(text.strip().strip("[]")) is not None


def parse(text: str) -> Citation | None:
    """The citation, or None when it is none or has a typing error."""
    text = text.strip().strip("[]").lower()
    if not PATTERN.fullmatch(text):
        return None
    names, start, length = text.split("-")
    names = names.translate(str.maketrans("oil", "011"))
    first = int(start, 36)
    citation = Citation(names[:_INDEX], names[_INDEX:_INDEX + _DOCUMENT], names[_INDEX + _DOCUMENT:-_CHECK], first, first + int(length, 36))
    return citation if str(citation).split("-")[0] == names else None
