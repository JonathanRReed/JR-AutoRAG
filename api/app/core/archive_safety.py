"""Bounded validation for archive-based document formats."""

from __future__ import annotations

import codecs
import io
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable
from pathlib import PurePosixPath

MAX_ARCHIVE_MEMBERS = 2048
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_MEMBER_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200
# XML that the readers hold in memory as a tree. Its cost follows the number of elements
# and attributes, not the bytes. Worksheets are read row by row and have their own cell
# limit, and pivot caches and the calculation chain are not read, so they don't count.
MAX_XML_TREE_BYTES = 32 * 1024 * 1024
MAX_XML_TREE_NODES = 800_000
# A long formatted report has many more elements than a slide deck.
MAX_DOCX_TREE_BYTES = 64 * 1024 * 1024
MAX_DOCX_TREE_NODES = 2_000_000
XLSX_NOT_KEPT = ("xl/worksheets/", "xl/pivotcache/", "xl/calcchain.xml")
XML_SCAN_CHUNK_BYTES = 64 * 1024
MAX_CONTENT_TYPES_BYTES = 1024 * 1024
# One tag with its attributes, or one text, in a worksheet. The longest cell takes about 230 KB.
MAX_STREAMED_TAG_BYTES = 1024 * 1024
FORBIDDEN_XML_MARKERS = (b"<!DOCTYPE", b"<!ENTITY")
# Shared strings are kept in memory. No worksheet has this element, so a part that does
# counts in full, wherever the archive puts it.
_SHARED_STRING = re.compile(rb"<(?:[^<>\s/]+:)?SI[\s/>]")
# A reader repeats the namespace in the name of every element, so a long one makes a small file huge.
# The longest of Microsoft's has 80 characters. Written in capitals, as the scan does.
_LONG_NAMESPACE = re.compile(
    rb"""(?<=\s)XMLNS(?::[^\s=<>"']{200}|(?::[^\s=<>"']{0,199})?(?:\s{100}|\s{0,99}=(?:\s{100}|\s{0,99}(?:"[^"<]{200}|'[^'<]{200}))))"""
)
# One of half that length is read, but what stands in the same part then counts for more.
_LONGER_NAMESPACE = re.compile(rb"""(?<=\s)XMLNS(?::[^\s=<>"']{0,199})?\s{0,99}=\s{0,99}(?:"[^"<]{100}|'[^'<]{100})""")
LONGER_NAMESPACE_WEIGHT = 3
_LONG_NAMESPACE_CARRY = 700  # More than the pattern can span, for one that stands across two pieces.
# In other encodings the scan below would not see the elements. Office writes UTF-8 or UTF-16.
_XML_START = re.compile(rb"""[\s\xef\xbb\xbf\xff\xfe]*(?:<\?XML([^>]*)\?>|<(?!\?XML))""")
_XML_ENCODING = re.compile(rb"""ENCODING\s*=\s*["']([^"']*)""")
_READABLE_ENCODING = re.compile(
    rb"UTF-?8|UTF-?16([LB]E)?|UTF-?32([LB]E)?|(US-)?ASCII|ISO-8859-\d+|WINDOWS-125\d"
    rb"|KOI8-[RU]|EUC-(KR|JP|CN)|GB(2312|K|18030)|BIG5|SHIFT_JIS"
)
_OLE2_MAGIC = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"
_OLE2_ENCRYPTION_MARKERS = (
    b"EncryptedPackage",
    "EncryptedPackage".encode("utf-16le"),
    b"EncryptionInfo",
    "EncryptionInfo".encode("utf-16le"),
)


class UnsafeArchiveError(ValueError):
    """Raised when an uploaded archive exceeds safe processing limits."""


def normalize_archive_member_name(filename: str, *, format_label: str = "Archive") -> str:
    """Normalize archive member paths so backslashes and redundant slashes compare equal."""
    path = PurePosixPath(filename.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise UnsafeArchiveError(
            f"{format_label} archive contains an unsafe member path."
        )
    normalized = str(path)
    return "" if normalized == "." else normalized


def _is_readable_xml(start: bytes) -> bool:
    """Whether a part starts as XML does, in an encoding whose signs the scan can count."""
    if (first := _XML_START.match(start)) is None:
        return not start.strip()
    stated = _XML_ENCODING.search(first[1] or b"")
    return stated is None or _READABLE_ENCODING.fullmatch(stated[1]) is not None


def _wide_encoding(start: bytes) -> str | None:
    """The encoding of a part that spends two or four bytes on every sign, told as XML readers tell it."""
    if start.startswith((codecs.BOM_UTF32_LE, b"<\0\0\0")):
        return "utf-32-le"
    if start.startswith((codecs.BOM_UTF32_BE, b"\0\0\0<")):
        return "utf-32-be"
    if start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16-le" if start.startswith(codecs.BOM_UTF16_LE) else "utf-16-be"
    return "utf-16-be" if start[:1] == b"\0" else "utf-16-le" if start[1:2] == b"\0" else None


def _one_byte_signs(start: bytes) -> Callable[[bytes], bytes]:
    """How to turn the pieces of a part into text where a sign such as ``<`` is always that one byte.

    In UTF-16 half of an ordinary letter can look like a quote or a space, so dropping the zero bytes is not enough.
    """
    if (encoding := _wide_encoding(start)) is None:
        return lambda piece: piece.replace(b"\x00", b"")
    decoder = codecs.getincrementaldecoder(encoding)("replace")
    return lambda piece: decoder.decode(piece).encode("utf-8", "replace").replace(b"\x00", b"")


def _scan_archive_member(
    member_file,
    *,
    format_label: str,
    declared_size: int,
    compress_size: int,
    total_read: int,
    scan_xml: bool,
    streamed: bool = False,
) -> tuple[int, int]:
    """Read one member in small pieces and refuse it when it breaks a limit.

    Returns its real size and the number of XML elements and attributes that will be
    held in memory: none for a ``streamed`` part.
    """
    carry = b""
    member_read = nodes = since_tag = 0
    weight = 1
    plainly: Callable[[bytes], bytes] | None = None
    while chunk := member_file.read(XML_SCAN_CHUNK_BYTES):
        member_read += len(chunk)
        if member_read > MAX_ARCHIVE_MEMBER_BYTES:
            raise UnsafeArchiveError(
                f"{format_label} archive member exceeds the uncompressed size limit."
            )
        if total_read + member_read > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise UnsafeArchiveError(
                f"{format_label} archive exceeds the total uncompressed size limit."
            )
        if member_read / max(compress_size, 1) > MAX_ARCHIVE_COMPRESSION_RATIO:
            raise UnsafeArchiveError(
                f"{format_label} archive member exceeds the safe compression ratio."
            )
        if scan_xml:
            plainly = plainly or _one_byte_signs(chunk)
            plain = plainly(chunk)
            nodes += plain.count(b"<") - plain.count(b"</") + plain.count(b"=")
            scanned = carry + plain.upper()
            if member_read == len(chunk) and not _is_readable_xml(scanned):
                raise UnsafeArchiveError(f"{format_label} archive has a part in an unusual text encoding.")
            if _LONG_NAMESPACE.search(scanned):
                raise UnsafeArchiveError(f"{format_label} archive has a namespace that is too long to read safely.")
            if weight == 1 and _LONGER_NAMESPACE.search(scanned):
                weight = LONGER_NAMESPACE_WEIGHT
            if any(marker in scanned for marker in FORBIDDEN_XML_MARKERS):
                raise UnsafeArchiveError(
                    f"{format_label} archive contains a forbidden XML declaration."
                )
            streamed = streamed and not _SHARED_STRING.search(scanned)
            since_tag = len(plain) - at if (at := plain.rfind(b"<")) >= 0 else since_tag + len(plain)
            if streamed and since_tag > MAX_STREAMED_TAG_BYTES:
                raise UnsafeArchiveError(
                    f"{format_label} file has too much content to read safely. Split it and add the parts."
                )
            carry = scanned[-_LONG_NAMESPACE_CARRY:]
    if member_read != declared_size:
        raise UnsafeArchiveError(
            f"{format_label} archive member size does not match its header."
        )
    return member_read, 0 if streamed else nodes * weight


def _part_kinds(archive: zipfile.ZipFile, members: list[tuple[zipfile.ZipInfo, str]]) -> dict[str, str] | None:
    """What the file says each of its parts is, or None when that cannot be told."""
    names = [name.lower() for _, name in members]
    member = next((m for m, name in members if name.lower() == "[content_types].xml"), None)
    if member is None:
        return None
    with archive.open(member) as file:  # The size in the header may be a lie.
        raw = file.read(MAX_CONTENT_TYPES_BYTES + 1)
    plain = _one_byte_signs(raw)(raw)
    if len(raw) > MAX_CONTENT_TYPES_BYTES or b"<!" in plain.replace(b"<!--", b"") or _LONG_NAMESPACE.search(plain.upper()):
        return None
    try:
        root = ET.fromstring(raw)
    except (ET.ParseError, ValueError, LookupError):
        return None
    by_ending, by_name = {}, {}
    for part in root:
        kind = (part.get("ContentType") or "").lower()
        if name := part.get("PartName"):
            known, key = by_name, str(PurePosixPath(name.replace("\\", "/").lstrip("/"))).lower()
        elif key := (part.get("Extension") or "").lower():
            known = by_ending
        else:
            continue
        if known.setdefault(key, kind) != kind:
            return None  # Two answers for one part. Readers differ in which of them they take.
    return {name: by_name.get(name) or by_ending.get(name.rpartition(".")[2], "") for name in names}


def _is_xml(name: str, kinds: dict[str, str] | None) -> bool:
    """Whether a part is read as XML: by its name, or because the file says so. When that cannot be told, yes."""
    if name.endswith((".xml", ".rels")) or kinds is None:
        return True
    return "xml" in re.split(r"[+/;]", kinds[name]) and not kinds[name].startswith("image/")


def _word_main_part(archive: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo], usual: str) -> str:
    """Use the document named by the package, or the usual name if the link is missing."""
    if root := members.get("_rels/.rels"):
        try:
            links = ET.fromstring(archive.read(root))
        except (ET.ParseError, ValueError, LookupError):
            return usual
        for link in links:
            if not link.get("Type", "").endswith("/officeDocument") or link.get("TargetMode", "").strip().lower() == "external":
                continue
            target = str(PurePosixPath(link.get("Target", "").replace("\\", "/").lstrip("/")))
            if target.lower().endswith(".xml") and target in members:
                return target
    return usual


def validate_ooxml_archive(
    content: bytes,
    *,
    format_label: str,
    required_member: str,
    tree_limits: tuple[int, int] | None = None,
    not_kept: tuple[str, ...] = (),
) -> str:
    """Check the entire archive before reading relationships. Return the name of the main part."""
    if not content:
        raise UnsafeArchiveError(f"{format_label} archive is empty.")
    if content.startswith(_OLE2_MAGIC):
        if any(marker in content for marker in _OLE2_ENCRYPTION_MARKERS):
            raise UnsafeArchiveError(
                f"Encrypted or password-protected {format_label} files are not supported."
            )
        raise UnsafeArchiveError(
            f"{format_label} archive is malformed or an unsupported legacy format."
        )

    normalized_required = normalize_archive_member_name(required_member, format_label=format_label)

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise UnsafeArchiveError(
                    f"{format_label} archive contains too many members "
                    f"({len(members)} > {MAX_ARCHIVE_MEMBERS})."
                )

            names: dict[str, zipfile.ZipInfo] = {}
            normalized_members: list[tuple[zipfile.ZipInfo, str]] = []
            total_uncompressed = 0
            for member in members:
                normalized = normalize_archive_member_name(member.filename, format_label=format_label)
                if normalized in names:
                    raise UnsafeArchiveError(
                        f"{format_label} archive contains duplicate member names."
                    )
                names[normalized] = member
                normalized_members.append((member, normalized))
                if member.flag_bits & 0x1:
                    raise UnsafeArchiveError(
                        f"Encrypted {format_label} archive members are not supported."
                    )
                if member.file_size < 0 or member.compress_size < 0 or member.compress_size > len(content):
                    raise UnsafeArchiveError(
                        f"{format_label} archive contains invalid member sizes."
                    )
                if member.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                    raise UnsafeArchiveError(
                        f"{format_label} archive member exceeds the uncompressed size limit."
                    )
                total_uncompressed += member.file_size
                if total_uncompressed > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise UnsafeArchiveError(
                        f"{format_label} archive exceeds the total uncompressed size limit."
                    )

                if member.file_size:
                    ratio = member.file_size / max(member.compress_size, 1)
                    if ratio > MAX_ARCHIVE_COMPRESSION_RATIO:
                        raise UnsafeArchiveError(
                            f"{format_label} archive member exceeds the safe compression ratio."
                        )

            max_bytes, max_nodes = tree_limits or (MAX_XML_TREE_BYTES, MAX_XML_TREE_NODES)
            total_read = tree_bytes = tree_nodes = 0
            kinds = _part_kinds(archive, normalized_members)
            # The workbook itself is kept in memory, also when it is put where parts are not counted.
            if kinds is None or any("main+xml" in kind and name.startswith(not_kept) for name, kind in kinds.items()):
                not_kept = ()
            for member, normalized in normalized_members:
                lower = normalized.lower()
                is_xml = _is_xml(lower, kinds)
                with archive.open(member) as member_file:
                    size, nodes = _scan_archive_member(
                        member_file,
                        format_label=format_label,
                        declared_size=member.file_size,
                        compress_size=member.compress_size,
                        total_read=total_read,
                        scan_xml=is_xml,
                        streamed=bool(not_kept) and lower.startswith(not_kept) and "/_rels/" not in lower,
                    )
                total_read += size
                if nodes:
                    tree_bytes += size
                    tree_nodes += nodes
                    if tree_bytes > max_bytes or tree_nodes > max_nodes:
                        raise UnsafeArchiveError(
                            f"{format_label} file has too much content to read safely. Split it and add the parts."
                        )
            if format_label == "DOCX":
                normalized_required = _word_main_part(archive, names, normalized_required)
            if normalized_required not in names:
                raise UnsafeArchiveError(f"{format_label} archive is missing {required_member}.")
            return names[normalized_required].filename
    except UnsafeArchiveError:
        raise
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, RuntimeError) as exc:
        raise UnsafeArchiveError(
            f"{format_label} archive is malformed or unreadable."
        ) from exc


def validate_docx_archive(content: bytes) -> str:
    """Check the archive and return the main Word document part."""
    return validate_ooxml_archive(
        content,
        format_label="DOCX",
        required_member="word/document.xml",
        tree_limits=(MAX_DOCX_TREE_BYTES, MAX_DOCX_TREE_NODES),
    )


def validate_xlsx_archive(content: bytes) -> None:
    """Reject malformed or resource-intensive XLSX containers before parsing."""
    validate_ooxml_archive(
        content,
        format_label="XLSX",
        required_member="xl/workbook.xml",
        not_kept=XLSX_NOT_KEPT,
    )


def validate_pptx_archive(content: bytes) -> None:
    """Reject malformed or resource-intensive PPTX containers before parsing."""
    validate_ooxml_archive(
        content,
        format_label="PPTX",
        required_member="ppt/presentation.xml",
    )


__all__ = [
    "MAX_DOCX_TREE_NODES",
    "MAX_XML_TREE_BYTES",
    "MAX_XML_TREE_NODES",
    "XLSX_NOT_KEPT",
    "UnsafeArchiveError",
    "normalize_archive_member_name",
    "validate_docx_archive",
    "validate_ooxml_archive",
    "validate_pptx_archive",
    "validate_xlsx_archive",
]
