"""Bounded validation for archive-based document formats."""

from __future__ import annotations

import io
import zipfile
import zlib
from pathlib import PurePosixPath

MAX_ARCHIVE_MEMBERS = 2048
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MEMBER_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200
MAX_OOXML_RELS_BYTES = 2 * 1024 * 1024
MAX_PPTX_XML_PART_BYTES = 2 * 1024 * 1024
MAX_PPTX_TOTAL_XML_BYTES = 5 * 1024 * 1024
MAX_XLSX_SHARED_STRINGS_BYTES = 6 * 1024 * 1024
MAX_XLSX_STYLES_BYTES = 1 * 1024 * 1024
MAX_XLSX_WORKBOOK_BYTES = 2 * 1024 * 1024
MAX_DOCX_TOTAL_XML_BYTES = 5 * 1024 * 1024
XML_SCAN_CHUNK_BYTES = 64 * 1024
FORBIDDEN_XML_MARKERS = (b"<!DOCTYPE", b"<!ENTITY")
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


def _member_xml_limits(
    format_label: str,
    normalized_name: str,
) -> tuple[int | None, str | None, int | None, str | None]:
    """Return (member_limit, member_error, tracked_total_limit, tracked_total_error)."""
    lower = normalized_name.lower()
    if lower.endswith(".rels"):
        return (
            MAX_OOXML_RELS_BYTES,
            f"{format_label} archive relationships part exceeds the size limit.",
            None,
            None,
        )
    if not lower.endswith(".xml"):
        return None, None, None, None
    if format_label == "PPTX":
        return (
            MAX_PPTX_XML_PART_BYTES,
            "PPTX XML part exceeds the size limit.",
            MAX_PPTX_TOTAL_XML_BYTES,
            "PPTX XML exceeds the total size limit.",
        )
    if format_label == "DOCX":
        return (
            MAX_DOCX_TOTAL_XML_BYTES,
            "DOCX XML part exceeds the size limit.",
            MAX_DOCX_TOTAL_XML_BYTES,
            "DOCX XML exceeds the total size limit.",
        )
    if format_label == "XLSX":
        if lower == "xl/sharedstrings.xml":
            return (
                MAX_XLSX_SHARED_STRINGS_BYTES,
                "XLSX sharedStrings.xml exceeds the uncompressed size limit.",
                None,
                None,
            )
        if lower == "xl/styles.xml":
            return (
                MAX_XLSX_STYLES_BYTES,
                "XLSX styles.xml exceeds the uncompressed size limit.",
                None,
                None,
            )
        if lower == "xl/workbook.xml":
            return (
                MAX_XLSX_WORKBOOK_BYTES,
                "XLSX workbook.xml exceeds the uncompressed size limit.",
                None,
                None,
            )
    return None, None, None, None


def _scan_archive_member(
    member_file,
    *,
    format_label: str,
    declared_size: int,
    compress_size: int,
    total_read: int,
    scan_xml: bool,
    member_limit: int | None = None,
    member_limit_error: str | None = None,
    tracked_total: int = 0,
    tracked_total_limit: int | None = None,
    tracked_total_error: str | None = None,
) -> tuple[int, int]:
    """Stream an archive member in bounded chunks, enforcing real size, ratio, and XML safety."""
    carry = b""
    carry_size = max(len(marker) for marker in FORBIDDEN_XML_MARKERS) - 1
    member_read = 0
    effective_member_limit = MAX_ARCHIVE_MEMBER_BYTES
    if member_limit is not None:
        effective_member_limit = min(effective_member_limit, member_limit)
    denom = max(compress_size, 1)
    while chunk := member_file.read(XML_SCAN_CHUNK_BYTES):
        chunk_len = len(chunk)
        member_read += chunk_len
        total_read += chunk_len
        tracked_total += chunk_len
        if member_limit is not None and member_read > member_limit:
            raise UnsafeArchiveError(
                member_limit_error
                or f"{format_label} archive member exceeds the uncompressed size limit."
            )
        if member_read > effective_member_limit:
            raise UnsafeArchiveError(
                f"{format_label} archive member exceeds the uncompressed size limit."
            )
        if tracked_total_limit is not None and tracked_total > tracked_total_limit:
            raise UnsafeArchiveError(
                tracked_total_error
                or f"{format_label} archive exceeds the XML size limit."
            )
        if total_read > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise UnsafeArchiveError(
                f"{format_label} archive exceeds the total uncompressed size limit."
            )
        if member_read / denom > MAX_ARCHIVE_COMPRESSION_RATIO:
            raise UnsafeArchiveError(
                f"{format_label} archive member exceeds the safe compression ratio."
            )
        if scan_xml:
            # Stripping NUL bytes detects UTF-16/UTF-32 encoded DOCTYPE/ENTITY declarations too.
            scanned = carry + chunk.replace(b"\x00", b"").upper()
            if any(marker in scanned for marker in FORBIDDEN_XML_MARKERS):
                raise UnsafeArchiveError(
                    f"{format_label} archive contains a forbidden XML declaration."
                )
            carry = scanned[-carry_size:]
    if member_read != declared_size:
        raise UnsafeArchiveError(
            f"{format_label} archive member size does not match its header."
        )
    return total_read, tracked_total


def validate_ooxml_archive(
    content: bytes,
    *,
    format_label: str,
    required_member: str,
) -> None:
    """Reject malformed, encrypted, or resource-intensive OOXML containers before parsing."""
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

            names: set[str] = set()
            normalized_members: list[tuple[zipfile.ZipInfo, str]] = []
            total_uncompressed = 0
            tracked_xml_declared = 0
            for member in members:
                normalized = normalize_archive_member_name(member.filename, format_label=format_label)
                if normalized in names:
                    raise UnsafeArchiveError(
                        f"{format_label} archive contains duplicate member names."
                    )
                names.add(normalized)
                normalized_members.append((member, normalized))
                if member.flag_bits & 0x1:
                    raise UnsafeArchiveError(
                        f"Encrypted {format_label} archive members are not supported."
                    )
                if member.file_size < 0 or member.compress_size < 0 or member.compress_size > len(content):
                    raise UnsafeArchiveError(
                        f"{format_label} archive contains invalid member sizes."
                    )
                member_limit, member_error, total_limit, total_error = _member_xml_limits(
                    format_label, normalized
                )
                if member_limit is not None and member.file_size > member_limit:
                    raise UnsafeArchiveError(
                        member_error
                        or f"{format_label} archive member exceeds the uncompressed size limit."
                    )
                if member.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                    raise UnsafeArchiveError(
                        f"{format_label} archive member exceeds the uncompressed size limit."
                    )
                if total_limit is not None:
                    tracked_xml_declared += member.file_size
                    if tracked_xml_declared > total_limit:
                        raise UnsafeArchiveError(
                            total_error or f"{format_label} archive exceeds the XML size limit."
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

            if normalized_required not in names:
                raise UnsafeArchiveError(
                    f"{format_label} archive is missing {required_member}."
                )

            total_read = 0
            tracked_xml_read = 0
            for member, normalized in normalized_members:
                lower = normalized.lower()
                is_xml_like = lower.endswith((".xml", ".rels"))
                member_limit, member_error, total_limit, total_error = _member_xml_limits(
                    format_label, normalized
                )
                with archive.open(member) as member_file:
                    total_read, updated_tracked = _scan_archive_member(
                        member_file,
                        format_label=format_label,
                        declared_size=member.file_size,
                        compress_size=member.compress_size,
                        total_read=total_read,
                        scan_xml=is_xml_like,
                        member_limit=member_limit,
                        member_limit_error=member_error,
                        tracked_total=tracked_xml_read if total_limit is not None else 0,
                        tracked_total_limit=total_limit,
                        tracked_total_error=total_error,
                    )
                if total_limit is not None:
                    tracked_xml_read = updated_tracked
    except UnsafeArchiveError:
        raise
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, RuntimeError) as exc:
        raise UnsafeArchiveError(
            f"{format_label} archive is malformed or unreadable."
        ) from exc


def validate_docx_archive(content: bytes) -> None:
    """Reject malformed or resource-intensive DOCX containers before parsing."""
    validate_ooxml_archive(
        content,
        format_label="DOCX",
        required_member="word/document.xml",
    )


def validate_xlsx_archive(content: bytes) -> None:
    """Reject malformed or resource-intensive XLSX containers before parsing."""
    validate_ooxml_archive(
        content,
        format_label="XLSX",
        required_member="xl/workbook.xml",
    )


def validate_pptx_archive(content: bytes) -> None:
    """Reject malformed or resource-intensive PPTX containers before parsing."""
    validate_ooxml_archive(
        content,
        format_label="PPTX",
        required_member="ppt/presentation.xml",
    )


__all__ = [
    "MAX_DOCX_TOTAL_XML_BYTES",
    "MAX_OOXML_RELS_BYTES",
    "MAX_PPTX_TOTAL_XML_BYTES",
    "MAX_PPTX_XML_PART_BYTES",
    "MAX_XLSX_SHARED_STRINGS_BYTES",
    "MAX_XLSX_STYLES_BYTES",
    "MAX_XLSX_WORKBOOK_BYTES",
    "UnsafeArchiveError",
    "normalize_archive_member_name",
    "validate_docx_archive",
    "validate_ooxml_archive",
    "validate_pptx_archive",
    "validate_xlsx_archive",
]
