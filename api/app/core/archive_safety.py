"""Bounded validation for archive-based document formats."""

from __future__ import annotations

import io
import zipfile
import zlib
from pathlib import PurePosixPath

MAX_ARCHIVE_MEMBERS = 2048
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_MEMBER_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200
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


def _scan_xml_member(xml_file, *, format_label: str, total_read: int) -> int:
    """Scan an XML member for forbidden declarations while enforcing byte limits."""
    carry = b""
    carry_size = max(len(marker) for marker in FORBIDDEN_XML_MARKERS) - 1
    member_read = 0
    while chunk := xml_file.read(XML_SCAN_CHUNK_BYTES):
        member_read += len(chunk)
        total_read += len(chunk)
        if member_read > MAX_ARCHIVE_MEMBER_BYTES:
            raise UnsafeArchiveError(
                f"{format_label} archive member exceeds the uncompressed size limit."
            )
        if total_read > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise UnsafeArchiveError(
                f"{format_label} archive exceeds the total uncompressed size limit."
            )
        # Stripping NUL bytes detects UTF-16/UTF-32 encoded DOCTYPE/ENTITY declarations too.
        scanned = carry + chunk.replace(b"\x00", b"").upper()
        if any(marker in scanned for marker in FORBIDDEN_XML_MARKERS):
            raise UnsafeArchiveError(
                f"{format_label} archive contains a forbidden XML declaration."
            )
        carry = scanned[-carry_size:]
    return total_read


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

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise UnsafeArchiveError(
                    f"{format_label} archive contains too many members "
                    f"({len(members)} > {MAX_ARCHIVE_MEMBERS})."
                )

            names: set[str] = set()
            total_uncompressed = 0
            for member in members:
                path = PurePosixPath(member.filename.replace("\\", "/"))
                if path.is_absolute() or ".." in path.parts:
                    raise UnsafeArchiveError(
                        f"{format_label} archive contains an unsafe member path."
                    )
                if member.filename in names:
                    raise UnsafeArchiveError(
                        f"{format_label} archive contains duplicate member names."
                    )
                names.add(member.filename)
                if member.flag_bits & 0x1:
                    raise UnsafeArchiveError(
                        f"Encrypted {format_label} archive members are not supported."
                    )
                if member.file_size < 0 or member.compress_size < 0:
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

            if required_member not in names:
                raise UnsafeArchiveError(
                    f"{format_label} archive is missing {required_member}."
                )

            total_read = 0
            for member in members:
                if not member.filename.lower().endswith((".xml", ".rels")):
                    continue
                with archive.open(member) as xml_file:
                    total_read = _scan_xml_member(
                        xml_file,
                        format_label=format_label,
                        total_read=total_read,
                    )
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
    "UnsafeArchiveError",
    "validate_docx_archive",
    "validate_ooxml_archive",
    "validate_pptx_archive",
    "validate_xlsx_archive",
]
