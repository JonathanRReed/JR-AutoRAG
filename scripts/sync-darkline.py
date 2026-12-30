#!/usr/bin/env python3
"""Download and verify darkline 1.5.14 into the app's data/tools folder. With --scans also its models for scanned pages."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DARKLINE_MODULE_PATH = ROOT_DIR / "api" / "app" / "core" / "darkline.py"
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
CHUNK_BYTES = 65_536


def _load_darkline_module():
    spec = importlib.util.spec_from_file_location("jr_darkline_spec", DARKLINE_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {DARKLINE_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _target_data_dir() -> Path:
    env = os.environ.get("JR_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser().absolute()
    return ROOT_DIR / "data"


def _download_with_sha256(url: str, destination: Path) -> str:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS URL: {url}")
    digest = hashlib.sha256()
    total = 0
    req = urllib.request.Request(url, headers={"User-Agent": "JR-AutoRAG-pdf-sync/1"})
    with urllib.request.urlopen(req, timeout=120) as response, destination.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES:
                raise RuntimeError(f"Download exceeded {MAX_ARCHIVE_BYTES} bytes")
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def _extract_darkline_binary(archive_path: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        chosen = None
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts:
                continue
            if name.name == "darkline":
                chosen = member
                break
        if chosen is None:
            raise RuntimeError("Archive did not contain a darkline binary")
        source = archive.extractfile(chosen)
        if source is None:
            raise RuntimeError("Could not read darkline binary from archive")
        with source, destination.open("wb") as out:
            while chunk := source.read(CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
    return digest.hexdigest()


def sync_darkline(*, system: str | None = None, machine: str | None = None, data_dir: Path | None = None) -> int:
    darkline = _load_darkline_module()
    sys_name = (system or platform.system()).lower()
    if sys_name == "windows":
        print("Darkline is not on Windows yet. JR AutoRAG will keep using its built-in PDF reader.")
        return 0

    release = darkline.current_release(system=system, machine=machine)
    if release is None:
        print(
            f"No prebuilt darkline {darkline.DARKLINE_VERSION} binary for "
            f"{system or platform.system()} {machine or platform.machine()}. "
            "JR AutoRAG will keep using its built-in PDF reader.",
            file=sys.stderr,
        )
        return 1

    target_dir = (data_dir or _target_data_dir()) / "tools"
    target_path = target_dir / "darkline"

    if target_path.is_file() and darkline.sha256_file(target_path) == release.binary_sha256:
        mode = target_path.stat().st_mode
        if not (mode & stat.S_IXUSR):
            target_path.chmod(mode | 0o755)
        print(f"Darkline {darkline.DARKLINE_VERSION} ({release.target}) is already installed at {target_path}.")
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jr-darkline-sync-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        archive_path = tmp_root / release.filename
        print(f"Downloading darkline {darkline.DARKLINE_VERSION} ({release.target})...")
        archive_hash = _download_with_sha256(release.url, archive_path)
        if archive_hash != release.archive_sha256:
            print(
                f"Checksum mismatch for {release.filename}: expected {release.archive_sha256}, got {archive_hash}.",
                file=sys.stderr,
            )
            return 1

        extracted = tmp_root / "darkline"
        binary_hash = _extract_darkline_binary(archive_path, extracted)
        if binary_hash != release.binary_sha256:
            print(
                f"Checksum mismatch for extracted darkline binary: expected {release.binary_sha256}, got {binary_hash}.",
                file=sys.stderr,
            )
            return 1

        extracted.chmod(0o755)
        staged = target_dir / f".darkline.{os.getpid()}.tmp"
        try:
            shutil.copy2(extracted, staged)
            staged.chmod(0o755)
            os.replace(staged, target_path)
        finally:
            staged.unlink(missing_ok=True)

    print(f"Installed darkline {darkline.DARKLINE_VERSION} ({release.target}) to {target_path}.")
    return 0


def sync_scan_models(*, data_dir: Path | None = None) -> int:
    """The models that read scanned pages, 46 MB, each checked against its pinned SHA-256."""
    darkline = _load_darkline_module()
    folder = darkline.scan_models_folder((data_dir or _target_data_dir()) / "tools")
    for name, (model, settings) in darkline.SCAN_MODELS.items():
        for ending, checksum in ((".onnx", model), (".yml", settings)):  # Python 3.9, which macOS brings, runs this.
            target = folder / name / f"inference{ending}"
            if target.is_file() and darkline.sha256_file(target) == checksum:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            staged = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            try:
                print(f"Downloading {name}{ending}...")
                found = _download_with_sha256(f"{darkline.SCAN_MODELS_BASE}{name}{ending}", staged)
                if found != checksum:
                    print(f"Checksum mismatch for {name}{ending}: expected {checksum}, got {found}.", file=sys.stderr)
                    return 1
                os.replace(staged, target)
            finally:
                staged.unlink(missing_ok=True)
    print(f"The models for scanned pages are in {folder}. Choose Darkline for scanned pages in Settings to use them, or build a shelf with --scans.")
    return 0


def main() -> int:
    try:
        code = sync_darkline()
        if code == 0 and "--scans" in sys.argv[1:] and platform.system().lower() != "windows":
            code = sync_scan_models()
        return code
    except Exception as exc:
        print(f"Failed to install darkline: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
