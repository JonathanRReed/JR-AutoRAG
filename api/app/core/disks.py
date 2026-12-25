"""Which disk a file is on, so that one disk is never taken for another put in its place."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import uuid
from pathlib import Path
from typing import Any

DATA = "data"  # The disk that holds the app's own data. It is there whenever the app is.
SHARE = "share:"  # A network drive, or a folder that a container gets from its host.
_FSID_IS_AN_ID = {"ext2", "ext3", "ext4", "btrfs", "zfs"}  # Others only give the device number.

MOUNTS = Path("/proc/self/mountinfo")

_STATFS = 2168  # bytes of struct statfs on macOS
_data_disks: dict[Path, str | None] = {}


def disk_of(path: Path, data_dir: Path) -> str | None:
    """A name that stays with the disk wherever it is connected, or None when it has none.

    Raises OSError when the path can't be reached.
    """
    disk, part = _own_name(path)
    if disk is None or not disk.startswith(SHARE):
        if path.stat().st_dev == data_dir.stat().st_dev:
            now, _ = _own_name(data_dir)
            if _data_disks.setdefault(data_dir, now) == now:
                disk = DATA
    return disk and disk + part


def mount_of(path: Path) -> tuple[int, str]:
    """The same for all folders for which ``disk_of`` gives the same name, and quick to find out."""
    device = path.stat().st_dev
    if sys.platform != "linux":
        return device, ""
    # A container can get two folders of one disk. Only the mount tells them apart.
    folder = os.open(path, os.O_PATH)
    try:
        lines = Path(f"/proc/self/fdinfo/{folder}").read_text(encoding="ascii").splitlines()
    finally:
        os.close(folder)
    return device, next((line for line in lines if line.startswith("mnt_id:")), "")


def _own_name(path: Path) -> tuple[str | None, str]:
    """The name of the disk, and which part of it can be reached here when that is not all of it."""
    if sys.platform == "darwin":
        return _on_macos(path), ""
    if sys.platform == "linux":
        return _on_linux(path)
    return f"disk:{path.stat().st_dev:x}" if sys.platform == "win32" else None, ""


def _on_macos(path: Path) -> str | None:
    info = ctypes.create_string_buffer(_STATFS)
    if _libc_call("statfs")(os.fsencode(path), info) != 0:
        raise OSError(ctypes.get_errno(), "statfs", str(path))
    local, kind, mounted_on, source = _mount(info, 0)
    if not local:
        return f"{SHARE}{os.fsdecode(kind)} {os.fsdecode(source)}"
    disk = _macos_uuid(mounted_on)
    if disk is None:
        return None
    # A clone of a disk has the same ID. While both are connected it can't be told which one this is.
    room = _libc_call("getfsstat")(None, 0, 2) + 8  # MNT_NOWAIT
    table = ctypes.create_string_buffer(room * _STATFS)
    for number in range(_libc_call("getfsstat")(table, len(table), 2)):
        _, other_kind, other, source = _mount(table, number * _STATFS)
        if other_kind == kind and other != mounted_on and b"@" not in source and _macos_uuid(other) == disk:  # "@": a snapshot
            return None
    return f"disk:{disk}"


def _libc_call(name: str) -> Any:
    libc = ctypes.CDLL(None, use_errno=True)
    return getattr(libc, f"{name}$INODE64", None) or getattr(libc, name)


def _mount(table: Any, at: int) -> tuple[bool, bytes, bytes, bytes]:
    """Whether it is local, its kind, where it is mounted and from what."""
    flags, = struct.unpack_from("I", table, at + 64)
    kind, mounted_on, source = (ctypes.string_at(ctypes.addressof(table) + at + field) for field in (72, 88, 1112))
    return bool(flags & 0x1000), kind, mounted_on, source  # MNT_LOCAL


def _macos_uuid(mounted_on: bytes) -> uuid.UUID | None:
    wanted = struct.pack("HHIIIII", 5, 0, 0, 0x80000000 | 0x00040000, 0, 0, 0)  # ATTR_VOL_INFO | ATTR_VOL_UUID
    found = ctypes.create_string_buffer(20)
    if _libc_call("getattrlist")(mounted_on, wanted, found, ctypes.c_size_t(20), 0) != 0 or not any(found.raw[4:]):
        return None
    return uuid.UUID(bytes=found.raw[4:])


def _on_linux(path: Path) -> tuple[str | None, str]:
    here, best, mounts = str(path.resolve(strict=True)), None, []
    for line in MOUNTS.read_text(encoding="utf-8", errors="surrogateescape").split("\n"):
        before, _, after = line.partition(" - ")
        try:
            part, mounted_on = map(_unescape, before.split(" ")[3:5])
            kind, source = map(_unescape, after.split(" ")[:2])
        except ValueError:
            continue
        mounts.append((mounted_on, part, kind, source))
        # A later line covers an earlier one at the same place.
        if (here + "/").startswith(mounted_on.rstrip("/") + "/") and (best is None or len(mounted_on) >= len(best[0])):
            best = mounts[-1]
    if best is None:
        return None, ""
    _, part, kind, source = best
    part = "" if part == "/" else f" {part}"  # A container gets only this folder of the disk.
    if kind in _FSID_IS_AN_ID:
        disk = os.statvfs(here).f_fsid
        for mounted_on, _, other_kind, other in mounts:  # A clone, as on macOS.
            if other_kind == kind and other != source and _fsid(mounted_on) == disk:
                return None, part
        return f"disk:{disk:x}", part
    if not source.startswith("/dev/"):
        return f"{SHARE}{kind} {source}", part
    try:
        links = list(Path("/dev/disk/by-uuid").iterdir())
        return next((f"disk:{link.name}" for link in links if os.path.samefile(link, source)), None), part
    except OSError:  # In a container.
        return None, part


def _fsid(mounted_on: str) -> int | None:
    try:
        return os.statvfs(mounted_on).f_fsid
    except OSError:
        return None


def _unescape(text: str) -> str:
    for code, sign in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        text = text.replace(code, sign)
    return text
