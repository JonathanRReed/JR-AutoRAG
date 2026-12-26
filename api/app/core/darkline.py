"""Optional darkline PDF reader for typed pages.

Runs darkline 1.5.14 once per PDF in a clean environment with time and size
limits, checks its page markers against the reported page list, unescapes its
Markdown signs, and falls back quietly to our built-in reader on any fault.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import selectors
import signal
import subprocess
import tempfile
import time
import unicodedata
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DARKLINE_VERSION = "1.5.14"
DARKLINE_RELEASE_BASE = f"https://github.com/anomalyco/darkline/releases/download/v{DARKLINE_VERSION}/"
DARKLINE_PATH_ENV = "AUTORAG_DARKLINE_PATH"
DARKLINE_MAX_TIMEOUT_SECONDS = 120.0
DARKLINE_DEFAULT_TIMEOUT_SECONDS = 30.0
DARKLINE_MAX_OUTPUT_BYTES = 16 * 1024 * 1024
# Running heads and page numbers are stripped on purpose; 0.70 keeps real pages
# (lowest clean ratio 0.854 in sample PDFs, 0.798 in a large scanned book) while
# rejecting pages where darkline dropped real body text (0.000 to 0.085).
DARKLINE_MIN_LETTER_RATIO = 0.70
# On pages darkline flags in unmapped_pages, require stronger letter and word agreement with our text layer.
DARKLINE_UNMAPPED_MIN_RATIO = 0.85

_READ_ARGUMENTS = (
    "export", "--to", "md", "--ocr", "off", "--images", "none", "--page-markers", "--no-cache", "--json",
)
# Where the words and the tables stand. So many pages at a time: the places take 25 times the room of the text.
# darkline gives tables for an unbroken run of pages only, so both are asked for from the first to the last page.
_WORDS_ARGUMENTS = ("words", "--ocr", "off", "--json", "--pages")
_AREAS_ARGUMENTS = ("export", "--to", "json", "--ocr", "off", "--images", "none", "--no-cache", "--pages")
_BATCH_ARGUMENTS = ("batch", "--jobs", "3", "--threads", "3")
_PAGE_TEXT, _PAGE_WORDS, _PAGE_AREAS = 1, 2, 3  # The commands of a batch, by the number it gives them.
_BATCH_FRAME_BYTES = 256  # What a batch puts around each answer: number, exit code, time.
_PAGES_AT_A_TIME = 40
_MOST_SECONDS_FOR_TABLES = 10.0

_READ_CHUNK_BYTES = 65_536
_PAGE_MARKER_RE = re.compile(r"^<!-- page (\d{1,7})(: [^\r\n]*)? -->$", re.MULTILINE)
_INLINE_PAGE_MARKER_RE = re.compile(r"(?<!\\)<!--\s*page\s+\d+\b", re.IGNORECASE)
_BACKSLASH_ESCAPE_RE = re.compile(r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~])")
_HEADING_RE = re.compile(r"#{1,6}[ \t]+\S")
# "9\u1d57\u02b0 January": nobody searches for it that way. A raised number such as 10\u2075 means something else and stays.
_RAISED_ENDING_RE = re.compile(r"(?<=\d)(?:\u02e2\u1d57|\u207f\u1d48|\u02b3\u1d48|\u1d57\u02b0)")
_ESCAPED_HASH_RE = re.compile(r"[ \t]*\\#{1,6}[ \t]")
# The forms a page number has. Anything else, such as "$1", "10 kg" or "USD 5", may be a value and stays in the text.
_PAGE_OF_RE = re.compile(
    r"\bpage\s*\d{1,5}\s*(?:of|/)\s*\d{1,5}\b|^[\s|]*(?:page\s*\d{1,5}|\d{1,5}\s+of\s+\d{1,5})[\s|]*$", re.IGNORECASE
)
_ONLY_A_NUMBER_RE = re.compile(r"[\s|]*(?:([-\u2013\u2014])\s*(\d{1,5})\s*\1|\[(\d{1,5})\]|(\d{1,5}))[\s|]*")
_HEAD_WORD = r"(?:[(\[]?[^\W\d_]{4,}[)\]]?|\((?:19|20)\d\d\))"  # Not "USD", "kg" or "May".
_NUMBER_THEN_HEAD_RE = re.compile(rf"\s*(\d{{1,5}})(?:\s*\||\s)\s*(?={_HEAD_WORD}\s)")
_HEAD_THEN_NUMBER_RE = re.compile(rf"(?:^|\s){_HEAD_WORD}(?:\s*\||\s)\s*(\d{{1,5}})$")
_BETWEEN_DASHES_RE = re.compile(r"\s*([-\u2013\u2014])\s*\d{1,5}\s*\1\s*")
# A word before a number that says what is counted, and that is not the page.
_COUNTED_THING_RE = re.compile(
    r"\b(?:invoice|receipt|order|ticket|case|claim|policy|account|item|exhibit|form|number|nummer|rechnung|file|batch|lot"
    r"|unit|room|apartment|table|figure|section|chapter|question|employee|patient|customer|client)\s*\d+\s*$", re.IGNORECASE
)
# A page number stands in one of this many lines at the top or the bottom.
_LINES_AT_AN_END = 3
_LONGEST_HEAD_END = 200
# Fewer pages than this can hold "Section 3" and "Section 4" by chance.
_PAGES_WITH_HEAD = 3
# How many letters `lines_left_out` may search through for one document, which takes a few seconds.
_MOST_LETTERS_SEARCHED = 2_000_000_000
# Three neighbouring pages with more words than this are no real pages. They are not compared.
_MOST_WORDS_COMPARED = 50_000
# pypdf emits font glyph names like /seven.tab, /f_i, /C176, or /BY/CX/CV when a font lacks a ToUnicode map.
_PYPDF_GLYPH_NAME_RE = re.compile(
    r"(?<!:/)/[A-Za-z]+(?:\.(?:tab|oldstyle|osf|tnum|pnum|sc|sup|inf|lf|alt|numr|dnom)|_(?:[a-z]+_)*[a-z]+)"
    r"|(?<![:/\w])/[CGg]\d{1,4}"
    r"|(?<![:/\w])(?:/[A-Z][A-Z0-9]){2,}(?![a-z])"
)


@dataclass(frozen=True)
class DarklineRelease:
    target: str
    filename: str
    archive_sha256: str
    binary_sha256: str

    @property
    def url(self) -> str:
        return f"{DARKLINE_RELEASE_BASE}{self.filename}"


DARKLINE_RELEASES: dict[tuple[str, str], DarklineRelease] = {
    ("darwin", "arm64"): DarklineRelease(
        target="darwin-arm64",
        filename=f"darkline-{DARKLINE_VERSION}-darwin-arm64.tar.gz",
        archive_sha256="53b37c602855d1f30fa9e5609ca071585e79c7f618d490506b74f7529bf8d8eb",
        binary_sha256="ea725473ffa755b1e84c60805a4070d3765cc50d18c79844d841d5def2627d91",
    ),
    ("darwin", "x86_64"): DarklineRelease(
        target="darwin-x64",
        filename=f"darkline-{DARKLINE_VERSION}-darwin-x64.tar.gz",
        archive_sha256="d418ae70fa9b518d1c0d2b6781ce605153fc74a7e5876226f4ce9f99fecd302c",
        binary_sha256="a1eb9b781a56d7525cf645f83d91fea347fce9e24680d99fbb36a5a8b86ee6a3",
    ),
    ("linux", "aarch64"): DarklineRelease(
        target="linux-arm64-musl",
        filename=f"darkline-{DARKLINE_VERSION}-linux-arm64-musl.tar.gz",
        archive_sha256="11065690dcfe75e8a207832fc81f8b0998353f06da470e13f193d6648a54b8d1",
        binary_sha256="fbd56ca9dc9ab8f459c10aed668bdec62bf7ed00863a159519ccd560dfc47e56",
    ),
    ("linux", "x86_64"): DarklineRelease(
        target="linux-x64-musl",
        filename=f"darkline-{DARKLINE_VERSION}-linux-x64-musl.tar.gz",
        archive_sha256="6e01f6f3318f253895048f1d0120629500c69a27a3d677fd1b8fb3a19796a92a",
        binary_sha256="e09727bab735ac62331aa7f2c44fe6a90c9ef0852692b28d76c9b60e60ca3865",
    ),
}

# PaddlePaddle's text recognition, Apache-2.0, as the makers of darkline publish it. 46 MB. Name: checksums of the model
# and of its settings. darkline finds them as NAME/inference.onnx and NAME/inference.yml.
SCAN_MODELS_VERSION = "ocr-models-source-1.0.0"
SCAN_MODELS_BASE = f"https://github.com/anomalyco/darkline/releases/download/{SCAN_MODELS_VERSION}/"
SCAN_MODELS = {
    "PP-OCRv6_small_det": ("d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e", "193f435274bf9f0b5f71a929bbfbcf148282df7e633b34e7c373e8f44741b516"),
    "PP-OCRv6_small_rec": ("5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634", "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1"),
    "arabic_PP-OCRv5_mobile_rec": ("799113ebf267fbe742deb99eb36e8d42c9ddc5291ceacf92add41b4d52a59110", "21368419e6c016c31db55d316d59e11c128e1913e6e6fe10287084710043d3a6"),
    "PP-LCNet_x1_0_doc_ori": ("af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92", "9e195eb729a8173588cd0e8a852c8b373aa606e79e77b4ac7d8346f5426caf26"),
}
# The first call recognises the words and says how sure it is of each. The second makes the text of the page from what the
# first one left in the folder they share.
_SCAN_WORDS_ARGUMENTS = ("ocr", "--json", "--force", "--engine", "paddle")
_SCAN_TEXT_ARGUMENTS = (
    "export", "--to", "md", "--ocr", "force", "--engine", "paddle", "--images", "none", "--page-markers", "--json",
)

_ARCH_ALIASES = {
    "arm64": "arm64",
    "aarch64": "aarch64",
    "x86_64": "x86_64",
    "amd64": "x86_64",
}

# Verified (path, inode, size, mtime_ns, ctime_ns, expected_sha256) -> bool, checked once per file identity.
_CHECKSUM_CACHE: dict[tuple[str, int, int, int, int, str], bool] = {}
_LOGGED_ISSUES: set[str] = set()


def reset_darkline_cache() -> None:
    """Clear cached binary verification results (for tests)."""
    _CHECKSUM_CACHE.clear()
    _LOGGED_ISSUES.clear()


def current_release(
    *,
    system: str | None = None,
    machine: str | None = None,
) -> DarklineRelease | None:
    """Return the pinned 1.5.14 release for this OS and CPU, or None if unsupported."""
    sys_name = (system or platform.system()).lower()
    raw_arch = (machine or platform.machine()).lower()
    arch = _ARCH_ALIASES.get(raw_arch, raw_arch)
    if sys_name == "darwin" and arch == "aarch64":
        arch = "arm64"
    elif sys_name == "linux" and arch == "arm64":
        arch = "aarch64"
    return DARKLINE_RELEASES.get((sys_name, arch))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_READ_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def default_darkline_path() -> Path:
    if __package__:
        from .paths import data_path

        return data_path("tools", "darkline")
    env = os.environ.get("JR_DATA_DIR")
    base = Path(env).expanduser().absolute() if env else Path.cwd() / "data"
    return base / "tools" / "darkline"


def _log_once(key: str, message: str, *args: object) -> None:
    if key in _LOGGED_ISSUES:
        return
    _LOGGED_ISSUES.add(key)
    logger.warning(message, *args)


def _verify_managed_binary(path: Path, expected_sha256: str) -> bool:
    return os.access(path, os.X_OK) and _has_checksum(path, expected_sha256, "the built-in PDF reader")


def _has_checksum(path: Path, expected_sha256: str, instead: str) -> bool:
    try:
        resolved = path.resolve(strict=True)
        stat_result = resolved.stat()
    except OSError:
        return False
    if not resolved.is_file():
        return False
    cache_key = (
        str(resolved),
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
        expected_sha256,
    )
    cached = _CHECKSUM_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        actual = sha256_file(resolved)
    except OSError:
        _CHECKSUM_CACHE[cache_key] = False
        return False
    ok = actual == expected_sha256
    _CHECKSUM_CACHE[cache_key] = ok
    if not ok:
        _log_once(
            f"bad_checksum:{resolved}:{stat_result.st_mtime_ns}",
            "Darkline at %s did not match the expected %s checksum; using %s",
            resolved,
            DARKLINE_VERSION,
            instead,
        )
    return ok


def resolve_darkline_binary() -> Path | None:
    """Return the runnable absolute path to darkline, or None when unavailable."""
    override = os.environ.get(DARKLINE_PATH_ENV, "").strip()
    if override:
        candidate = Path(override).expanduser()
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            _log_once(
                f"override_missing:{override}",
                "%s points to a missing file; using the built-in PDF reader",
                DARKLINE_PATH_ENV,
            )
            return None
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            _log_once(
                f"override_unrunnable:{resolved}",
                "%s is not an executable file; using the built-in PDF reader",
                DARKLINE_PATH_ENV,
            )
            return None
        return resolved

    if platform.system().lower() == "windows":
        return None
    release = current_release()
    if release is None:
        return None
    managed = default_darkline_path()
    if not managed.exists():
        return None
    if not _verify_managed_binary(managed, release.binary_sha256):
        return None
    return managed.resolve()


def scan_models_folder(tools: Path | None = None) -> Path:
    return (tools or default_darkline_path().parent) / f"darkline-{SCAN_MODELS_VERSION}"


def scan_reader_installed() -> bool:
    """True when darkline and its models for scanned pages are here and are the ones we know."""
    folder = scan_models_folder()
    return resolve_darkline_binary() is not None and all(
        _has_checksum(folder / name / file, checksum, "Tesseract for scanned pages")
        for name, checksums in SCAN_MODELS.items()
        for file, checksum in zip(("inference.onnx", "inference.yml"), checksums, strict=True)
    )


def read_scan_with_darkline(pdf_path: Path, page: int, *, timeout: float) -> tuple[str, float]:
    """The text of one scanned page as Markdown, and how sure the reader is of it (0 to 1). Raises when it could not be read."""
    binary = resolve_darkline_binary()
    if binary is None:
        raise RuntimeError("darkline is not installed")
    until = time.monotonic() + timeout
    models = ("--models", str(scan_models_folder().resolve()), "--pages", str(page))
    with tempfile.TemporaryDirectory(prefix="jr-darkline-") as folder:

        def run(arguments: tuple[str, ...]) -> bytes:
            raw = _run_darkline_process(
                binary,
                pdf_path,
                timeout=max(0.0, until - time.monotonic()),
                max_output_bytes=DARKLINE_MAX_OUTPUT_BYTES,
                arguments=(*arguments, *models),
                instead="using Tesseract for this page",
                folder=folder,
            )
            if raw is None:
                raise TimeoutError("darkline page timeout") if time.monotonic() >= until else RuntimeError("darkline failed")
            return raw

        sure = _certainty(run(_SCAN_WORDS_ARGUMENTS))
        pages = parse_darkline_json(run(_SCAN_TEXT_ARGUMENTS), unmapped_out=set())
    if pages is None:
        raise RuntimeError("darkline gave no usable output")
    return pages.get(page, ""), sure


def _certainty(raw: bytes) -> float:
    """The mean certainty of the words, by their letters."""
    words = [word for line in json.loads(raw)["lines"] for word in line["words"]]
    letters = sum(len(word["text"]) for word in words)
    return sum(len(word["text"]) * float(word["confidence"]) for word in words) / letters if letters else 0.0


def _clean_env(work_dir: str) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": work_dir,
        "TMPDIR": work_dir,
        "XDG_CACHE_HOME": work_dir,
        "XDG_CONFIG_HOME": work_dir,
        "XDG_DATA_HOME": work_dir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


@dataclass
class _PageBatch:
    """The answers for a one-page file. Each complete line counts by its number, whatever came before it or follows."""

    until: float
    limits: dict[int, int]
    answers: dict[int, dict[str, Any]] = field(default_factory=dict)  # An empty one: that command failed.
    _line: bytearray = field(default_factory=bytearray)

    @property
    def most_bytes(self) -> int:
        return sum(limit + _BATCH_FRAME_BYTES for limit in self.limits.values())

    def take(self, data: bytes) -> None:
        first, *more = data.split(b"\n")
        self._line += first
        for part in more:
            self._keep(bytes(self._line))
            self._line = bytearray(part)

    def _keep(self, line: bytes) -> None:
        number, answer = _batch_answer(line)
        if number not in self.limits or number in self.answers:
            return
        self.answers[number] = answer if len(line) <= self.limits[number] + _BATCH_FRAME_BYTES else {}
        if number == _PAGE_TEXT:
            # The other answers share the table budget with Python's repair work.
            self.until = min(self.until, time.monotonic() + _MOST_SECONDS_FOR_TABLES)


def _run_darkline_process(
    binary: Path,
    pdf_path: Path,
    *,
    timeout: float,
    max_output_bytes: int,
    arguments: tuple[str, ...] = _READ_ARGUMENTS,
    instead: str = "using the built-in PDF reader",
    folder: str | None = None,
    batch: _PageBatch | None = None,
) -> bytes | None:
    path = str(pdf_path.resolve())
    cmd = [str(binary.resolve()), *(_BATCH_ARGUMENTS if batch else arguments)]
    directory = nullcontext(folder) if folder else tempfile.TemporaryDirectory(prefix="jr-darkline-")
    with directory as work_dir, (
        tempfile.TemporaryFile() if batch else nullcontext()
    ) as jobs:
        if jobs is None:
            cmd.append(path)
        else:
            for args in (_READ_ARGUMENTS, (*_WORDS_ARGUMENTS, "1-1"), (*_AREAS_ARGUMENTS, "1-1")):
                jobs.write(json.dumps({"args": [*args, path]}).encode() + b"\n")
            jobs.seek(0)
        proc: subprocess.Popen[bytes] | None = None
        selector: selectors.BaseSelector | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=jobs if jobs is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=work_dir,
                env=_clean_env(work_dir),
                shell=False,
                start_new_session=True,
            )
            assert proc.stdout is not None
            stdout_fd = proc.stdout.fileno()
            os.set_blocking(stdout_fd, False)
            selector = selectors.DefaultSelector()
            selector.register(stdout_fd, selectors.EVENT_READ)

            deadline = batch.until if batch else time.monotonic() + timeout
            chunks: list[bytes] = []
            total = 0

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(timeout=remaining):
                    logger.warning("Darkline timed out; %s", instead)
                    return None
                try:
                    data = os.read(stdout_fd, _READ_CHUNK_BYTES)
                except BlockingIOError:
                    continue
                if not data:
                    break
                chunk = data[:max_output_bytes - total]
                if batch:
                    batch.take(chunk)
                    if _PAGE_TEXT in batch.answers:
                        if not batch.answers[_PAGE_TEXT]:
                            logger.warning("Darkline could not read the page; %s", instead)
                            return None
                        deadline, instead = batch.until, "tables stay as read"
                else:
                    chunks.append(chunk)
                total += len(data)
                if total > max_output_bytes:
                    logger.warning(
                        "Darkline output exceeded %d bytes; %s",
                        max_output_bytes,
                        instead,
                    )
                    return None

            remaining = max(0.0, deadline - time.monotonic())
            try:
                returncode = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                logger.warning("Darkline timed out; %s", instead)
                return None

            if returncode != 0:
                logger.warning("Darkline exited with code %d; %s", returncode, instead)
                return None
            return b"".join(chunks)
        except Exception as exc:
            logger.warning("Darkline failed (%s); %s", type(exc).__name__, instead)
            return None
        finally:
            if selector is not None:
                selector.close()
            if proc is not None:
                if proc.stdout is not None:
                    proc.stdout.close()
                _kill_process_tree(proc)  # Also when it has ended: it can leave a child behind.


def _int_page_list(value: Any) -> list[int] | None:
    if not isinstance(value, list):
        return None
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            return None
        result.append(item)
    return result


def clean_darkline_markdown(text: str) -> str:
    """Remove the escapes darkline emits for literal signs, and let each heading stand alone."""
    if not text:
        return ""
    text = _RAISED_ENDING_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned: list[str] = []
    for line in lines:
        is_table_row = line.lstrip().startswith("|")
        is_heading = _HEADING_RE.match(line)
        # "\\# of boats: 48" keeps its first escape, or it would be read as a heading.
        kept, line = ("\\", line.lstrip()[1:]) if _ESCAPED_HASH_RE.match(line) else ("", line)
        if "\\" in line:
            if is_table_row:
                line = _BACKSLASH_ESCAPE_RE.sub(
                    lambda m: m.group(0) if m.group(1) == "|" else m.group(1),
                    line,
                )
            else:
                line = _BACKSLASH_ESCAPE_RE.sub(r"\1", line)
        cleaned.extend(("", line, "") if is_heading else (kept + line,))
    return "\n".join(cleaned).strip()


def parse_darkline_json(
    raw: bytes | dict[str, Any],
    *,
    expected_page_count: int | None = None,
    unmapped_out: set[int] | None = None,
) -> dict[int, str] | None:
    """Parse darkline JSON into {page_number: Markdown}, or None if anything is suspect.

    Rejects the whole output when page markers do not match the reported page list
    or when an unescaped page marker appears inside page text.
    """
    try:
        payload = json.loads(raw.decode("utf-8")) if isinstance(raw, bytes) else raw
    except (ValueError, RecursionError):  # Not UTF-8, not JSON, or a number or nesting without end.
        return None
    if not isinstance(payload, dict):
        return None

    content = payload.get("content")
    if not isinstance(content, str):
        return None

    listed_pages = _int_page_list(payload.get("pages"))
    failed_pages = _int_page_list(payload.get("failed_pages", []))
    pages_without_text = _int_page_list(payload.get("pages_without_text", []))
    unmapped_pages = _int_page_list(payload.get("unmapped_pages", []))
    if (
        listed_pages is None
        or failed_pages is None
        or pages_without_text is None
        or unmapped_pages is None
    ):
        return None

    if not listed_pages:
        return {}
    if listed_pages != sorted(set(listed_pages)):
        return None
    if expected_page_count is not None and listed_pages[-1] > expected_page_count:
        return None

    failed_set = set(failed_pages)
    without_text_set = set(pages_without_text)
    unmapped_set = set(unmapped_pages)

    markers = list(_PAGE_MARKER_RE.finditer(content))
    if not markers:
        if not content.strip() and set(listed_pages) <= (failed_set | without_text_set):
            return {}
        return None
    if content[: markers[0].start()].strip():
        return None

    marker_numbers = [int(match.group(1)) for match in markers]
    without_failed = [p for p in listed_pages if p not in failed_set]
    if marker_numbers != listed_pages and not (failed_set and marker_numbers == without_failed):
        return None

    result: dict[int, str] = {}
    for index, match in enumerate(markers):
        page_num = int(match.group(1))
        note = match.group(2)
        body_end = markers[index + 1].start() if index + 1 < len(markers) else len(content)
        body = content[match.end() : body_end]
        if _INLINE_PAGE_MARKER_RE.search(body):
            return None
        if page_num in without_text_set:
            if body.strip():
                return None
            continue
        if page_num in failed_set:
            if not note and body.strip():
                return None
            continue
        if note:
            continue
        if page_num in unmapped_set:
            if unmapped_out is None:
                continue
            unmapped_out.add(page_num)
        cleaned = clean_darkline_markdown(body)
        if cleaned:
            result[page_num] = cleaned
    return result


def comparable_letter_count(text: str, *, engine: str = "pypdf") -> int:
    """Count letters and digits, collapsing pypdf's unmapped /glyph.tab names to one sign."""
    if engine == "pypdf" and "/" in text:
        text = _PYPDF_GLYPH_NAME_RE.sub(lambda m: "x" * m.group(0).count("/"), text)
    return sum(1 for ch in text if ch.isalnum())


def darkline_keeps_enough_letters(
    darkline_text: str,
    our_text: str,
    *,
    our_engine: str = "pypdf",
    min_ratio: float = DARKLINE_MIN_LETTER_RATIO,
    unmapped: bool = False,
) -> bool:
    """True when darkline kept enough of the page's letters to replace our text layer."""
    dl_letters = sum(1 for ch in darkline_text if ch.isalnum())
    if dl_letters == 0:
        return False
    our_letters = comparable_letter_count(our_text, engine=our_engine)
    if our_letters == 0:
        return True
    required_ratio = max(min_ratio, DARKLINE_UNMAPPED_MIN_RATIO) if unmapped else min_ratio
    if dl_letters < our_letters * required_ratio:
        return False
    if unmapped:
        our_clean = _PYPDF_GLYPH_NAME_RE.sub(" ", our_text) if our_engine == "pypdf" and "/" in our_text else our_text
        our_words = Counter(word for word in _bare_words(our_clean) if len(word) >= 2)
        if our_words:
            dl_words = Counter(word for word in _bare_words(darkline_text) if len(word) >= 2)
            shared = sum((our_words & dl_words).values())
            if shared < sum(our_words.values()) * required_ratio:
                return False
        return _numbers_agree(darkline_text, our_clean)
    return True


def _numbers_agree(darkline_text: str, our_text: str) -> bool:
    """Whether darkline has our numbers in our order. It may leave some out, such as the page number.

    Digits of several scripts on one page come from a font without a map. Then ours are the wrong ones.
    """
    if len({ord(ch) - int(ch) for ch in our_text if ch.isdecimal()}) > 1:
        return True
    ours = iter(re.findall(r"\d+", our_text))
    return all(number in ours for number in re.findall(r"\d+", darkline_text))


def _bare(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalnum())


def _bare_words(text: str) -> list[str]:
    return [bare for word in text.split() if (bare := _bare(word))]


def _page_number(line: str) -> tuple[int, str] | None:
    """What may be the page number in a line, and the words beside it. When it could be a value, None."""
    line, rest = line.strip(), ""
    if match := _ONLY_A_NUMBER_RE.fullmatch(line):
        value = int(match[2] or match[3] or match[4])
    elif match := _NUMBER_THEN_HEAD_RE.match(line):
        value, rest = int(match[1]), line[match.end():]
    elif match := _HEAD_THEN_NUMBER_RE.search(line[-_LONGEST_HEAD_END:]):
        value, rest = int(match[1]), line[: -len(match[1])]
    else:
        return None
    words = _bare_words(rest)
    if 1500 <= value < 2200 or len(words) == 1:  # A year, or "10 miles".
        return None
    return value, " ".join(words)


def _without_page_numbers(pages: dict[int, str]) -> dict[tuple[int, str], str]:
    """By page and line, what is left of a line that holds the number of its page. Nothing, when that is all it is.

    A number that is that of the page, or goes up with it over several pages, is one. "Invoice 101" on one page and
    "Invoice 102" on the next say something, and so do years and other numbers over a thousand.
    """
    result: dict[tuple[int, str], str] = {}
    moving: dict[tuple[str, int], set[tuple[int, str]]] = {}
    for number, text in pages.items():
        lines = [line for line in text.splitlines() if _bare(line)]
        for place, line in enumerate(lines):
            if match := _PAGE_OF_RE.search(line) or re.search(rf"\bpage {number}\b(?![.,]\d)", line, re.IGNORECASE):
                result[number, line] = " ".join(_bare_words(line[:match.start()] + " " + line[match.end():]))
                continue
            if _LINES_AT_AN_END <= place < len(lines) - _LINES_AT_AN_END:
                continue
            if found := _page_number(line):
                value, rest = found
                if not rest and (value == number or _BETWEEN_DASHES_RE.fullmatch(line)):
                    result[number, line] = ""
                if value != number and (value >= 1000 or _COUNTED_THING_RE.search(line)):
                    continue
                moving.setdefault((rest, value - number), set()).add((number, line))
    for (rest, _), places in moving.items():
        if len({number for number, _ in places}) >= _PAGES_WITH_HEAD:
            result.update(dict.fromkeys(places, rest))
    return result


def lines_left_out(ours: dict[int, str], given: dict[int, str]) -> dict[int, list[str]]:
    """By page, the lines of our text that darkline did not give, such as a date in a running head.

    ``ours`` holds the pages that darkline replaced, ``given`` every page as it is now. Each line is kept
    once per document, whatever its page number, and page numbers alone are not kept. Columns and tables are
    read in another order, so a longer line is missing only when a number in it or most of its neighbouring words are.
    Lines of an enormous page, and those left when the document has used up its search allowance, are kept uncompared.
    """
    allowance = _MOST_LETTERS_SEARCHED
    without_number = _without_page_numbers(ours)
    bare_words = {number: _bare_words(text) for number, text in given.items()}
    seen: set[str] = set()
    kept: dict[int, list[str]] = {}
    for number, text in ours.items():
        near = [word for step in (-1, 0, 1) for word in bare_words.get(number + step, ())]
        compared = len(near) <= _MOST_WORDS_COMPARED
        letters = "".join(near)
        # One word, or two neighbours. Nearly everything is found here, and only the rest is searched for in the letters.
        known = {*zip(near), *zip(near, near[1:], strict=False)} if compared else set()

        def there(*wanted: str) -> bool:
            nonlocal allowance
            if wanted in known:
                return True
            if not compared or allowance <= 0:
                return False
            allowance -= len(letters)
            return "".join(wanted) in letters

        def missing(words: list[str], short: bool) -> bool:
            if short and len(words) < 3:
                # "FINAL" is not given by "finally". The rest of a split word ("dress.") is.
                return tuple(words) not in known
            pairs = list(zip(words, words[1:], strict=False)) or [tuple(words)]
            return any(word.isdigit() and not there(word) for word in words) or (
                2 * sum(not there(*pair) for pair in pairs) > len(pairs)
            )

        before = ""
        for line in text.splitlines():
            before, after_hyphen = line, before.rstrip().endswith(("-", "\u00ad", "\u2010"))
            words = _bare_words(line)
            rest = without_number.get((number, line), " ".join(words)).split()
            if not rest or _PYPDF_GLYPH_NAME_RE.search(line):
                continue
            short = bool(re.match(r"\W*[^\W_a-z]", line)) and not after_hyphen
            if missing(words, short) and missing(rest, short):
                # A line that was not really compared must not stand in for "-500" when it says "$500".
                key = " ".join(rest) if compared and allowance > 0 else f"\n{line.strip()}"
                if key not in seen:
                    seen.add(key)
                    kept.setdefault(number, []).append(line.strip())
    return kept


def _effective_timeout(timeout: float | None) -> float:
    if timeout is not None:
        return timeout
    if __package__:
        from .ocr import PAGE_TIMEOUT_SECONDS, active_pdf_session

        session = active_pdf_session()
        if session is not None:
            return min(session.remaining(), DARKLINE_MAX_TIMEOUT_SECONDS)
        return PAGE_TIMEOUT_SECONDS
    return DARKLINE_DEFAULT_TIMEOUT_SECONDS


def _batch_answer(line: bytes) -> tuple[int, dict[str, Any]]:
    """The number of the command and its one record, which is empty when the command failed. (0, {}) for any other line."""
    try:
        job = json.loads(line)
        if job["schema"] != "reader.batch/1" or type(job["id"]) is not int:
            return 0, {}
    except (ValueError, KeyError, TypeError, RecursionError):
        return 0, {}
    records = job.get("records")
    good = job.get("ok") is True and job.get("exit", 0) == 0 and isinstance(records, list) and len(records) == 1
    return job["id"], records[0] if good and isinstance(records[0], dict) else {}


def read_pdf_with_darkline(
    pdf_path: Path,
    *,
    expected_page_count: int | None = None,
    timeout: float | None = None,
    max_output_bytes: int = DARKLINE_MAX_OUTPUT_BYTES,
    unmapped_out: set[int] | None = None,
) -> dict[int, str]:
    """Run darkline once on pdf_path and return {page_number: Markdown} for usable pages."""
    binary = resolve_darkline_binary()
    if binary is None:
        return {}
    effective_timeout = _effective_timeout(timeout)
    if effective_timeout <= 0:
        return {}
    started = time.monotonic()
    # For one page the range of each command is already known. Larger files need bounded batches.
    batch = _PageBatch(started + effective_timeout, {
        _PAGE_TEXT: max_output_bytes, _PAGE_WORDS: DARKLINE_MAX_OUTPUT_BYTES, _PAGE_AREAS: DARKLINE_MAX_OUTPUT_BYTES,
    }) if expected_page_count == 1 else None
    raw = _run_darkline_process(
        binary,
        pdf_path,
        timeout=effective_timeout,
        max_output_bytes=batch.most_bytes if batch else max_output_bytes,
        batch=batch,
    )
    # The page counts once its answer is complete, also if the process failed later.
    payload = batch.answers.get(_PAGE_TEXT) if batch else raw
    if not payload and raw is None:
        return {}
    parsed = parse_darkline_json(
        payload or b"",
        expected_page_count=expected_page_count,
        unmapped_out=unmapped_out,
    )
    if parsed is None:
        logger.warning("Darkline returned unusable output; using the built-in PDF reader")
        return {}
    if batch:
        from .page_tables import parse_table_areas, parse_words, repair_page_tables

        words = batch.answers.get(_PAGE_WORDS)
        if not words or not parsed or time.monotonic() >= batch.until:
            return parsed
        areas = batch.answers.get(_PAGE_AREAS) if re.search(r"^\|", parsed[1], re.MULTILINE) else None
        return repair_page_tables(parsed, parse_words(words), parse_table_areas(areas or {}), until=batch.until)
    until = min(started + effective_timeout, time.monotonic() + _MOST_SECONDS_FOR_TABLES)
    return _with_repaired_tables(binary, pdf_path, parsed, until)


def _with_repaired_tables(binary: Path, pdf_path: Path, pages: dict[int, str], until: float) -> dict[int, str]:
    """The pages with their tables read again from where the words stand. Without those places they stay as they are."""
    from .page_tables import parse_table_areas, parse_words, repair_page_tables

    numbers = sorted(pages)
    repaired = dict(pages)
    for start in range(0, len(numbers), _PAGES_AT_A_TIME):
        batch = numbers[start : start + _PAGES_AT_A_TIME]
        with_tables = [number for number in batch if re.search(r"^\|", pages[number], re.MULTILINE)]
        output = []
        for arguments, wanted in ((_WORDS_ARGUMENTS, batch), (_AREAS_ARGUMENTS, with_tables)):
            left = until - time.monotonic()
            if wanted and left <= 0:
                return repaired
            output.append(
                _run_darkline_process(
                    binary, pdf_path, timeout=left, max_output_bytes=DARKLINE_MAX_OUTPUT_BYTES,
                    arguments=(*arguments, f"{wanted[0]}-{wanted[-1]}"), instead="tables stay as they were read",
                ) if wanted else b""
            )
        if output[0] is None:
            return repaired
        repaired.update(
            repair_page_tables(
                {number: pages[number] for number in batch},
                parse_words(output[0]),
                parse_table_areas(output[1] or b""),
                until=until,
            )
        )
    return repaired
