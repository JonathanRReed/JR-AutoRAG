"""Which disk a file is on, so that one disk is never taken for another put in its place."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import uuid
from pathlib import Path

DATA = "data"  # The disk that holds the app's own data. It is there whenever the app is.
SHARE = "share:"  # A network drive, or a folder that a container gets from its host.
_FSID_IS_AN_ID = {"ext2", "ext3", "ext4", "btrfs", "f2fs", "zfs"}  # Others only give the device number.

MOUNTS = Path("/proc/self/mountinfo")

_data_disks: dict[Path, str | None] = {}


def disk_of(path: Path, data_dir: Path) -> str | None:
    """A name that stays with the disk wherever it is connected, or None when it has none.

    Raises OSError when the path can't be reached.
    """
    disk = _own_name(path)
    if disk is not None and disk.startswith(SHARE):
        return disk
    if path.stat().st_dev == data_dir.stat().st_dev:
        now = _own_name(data_dir)
        if _data_disks.setdefault(data_dir, now) == now:
            return DATA
    return disk


def can_miss_files(disk: str | None) -> bool:
    """Whether a file that can't be found there may still exist. A server may hide its files for a moment."""
    return disk is None or disk.startswith(SHARE)


def _own_name(path: Path) -> str | None:
    if sys.platform == "darwin":
        return _on_macos(path)
    if sys.platform == "linux":
        return _on_linux(path)
    return f"disk:{path.stat().st_dev:x}" if sys.platform == "win32" else None


def _on_macos(path: Path) -> str | None:
    libc = ctypes.CDLL(None, use_errno=True)
    info = ctypes.create_string_buffer(4096)  # struct statfs
    if (getattr(libc, "statfs$INODE64", None) or libc.statfs)(os.fsencode(path), info) != 0:
        raise OSError(ctypes.get_errno(), "statfs", str(path))
    flags, = struct.unpack_from("I", info, 64)
    kind, mounted_on, source = (ctypes.string_at(ctypes.addressof(info) + at) for at in (72, 88, 1112))
    if not flags & 0x1000:  # MNT_LOCAL
        return f"{SHARE}{os.fsdecode(kind)} {os.fsdecode(source)}"
    wanted = struct.pack("HHIIIII", 5, 0, 0, 0x80000000 | 0x00040000, 0, 0, 0)  # ATTR_VOL_INFO | ATTR_VOL_UUID
    found = ctypes.create_string_buffer(20)
    if libc.getattrlist(mounted_on, wanted, found, ctypes.c_size_t(20), 0) != 0 or not any(found.raw[4:]):
        return None
    return f"disk:{uuid.UUID(bytes=found.raw[4:])}"


def _on_linux(path: Path) -> str | None:
    here, best = str(path.resolve(strict=True)), None
    for line in MOUNTS.read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        before, after = line.split(" - ", 1)
        mounted_on = _unescape(before.split(" ")[4])
        # A later line covers an earlier one at the same place.
        if (here + "/").startswith(mounted_on.rstrip("/") + "/") and (best is None or len(mounted_on) >= len(best[0])):
            best = (mounted_on, *map(_unescape, after.split(" ")[:2]))
    if best is None:
        return None
    _, kind, source = best
    if kind in _FSID_IS_AN_ID:
        return f"disk:{os.statvfs(here).f_fsid:x}"
    if not source.startswith("/dev/"):
        return f"{SHARE}{kind} {source}"
    try:
        links = list(Path("/dev/disk/by-uuid").iterdir())
        return next((f"disk:{link.name}" for link in links if os.path.samefile(link, source)), None)
    except OSError:  # In a container.
        return None


def _unescape(text: str) -> str:
    for code, sign in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        text = text.replace(code, sign)
    return text
