"""OCR routing and confidence-scored local-first extraction."""

from __future__ import annotations

import base64
import io
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..schemas.config import OCRPolicy, OCRSettings, ProviderConfig, is_local_provider_url
from .darkline import read_scan_with_darkline, scan_reader_installed
from .model_queue import background_sync, unsupported_thinking
from .pdf_pages import (
    RELIABLE_CONFIDENCE,
    RELIABLE_OCR_CONFIDENCE,
    USABLE_WITHOUT_A_SCORE,
    PdfPage,
    is_garbled,
    needs_ocr,
    readable_characters,
    text_score,
)
from .providers import bearer, resolve_provider_api_key

logger = logging.getLogger(__name__)

_UNLOADED: Any = object()
# Ollama passes requests for these models on to its own servers, whatever comes behind the word.
_CLOUD_MODEL_RE = re.compile(r"[:-]cloud(?![a-z0-9])", re.IGNORECASE)
SMALLEST_PAGE = 50  # pixels. At the usual 200 dots per inch this is a quarter of an inch.
MAX_RENDER_PIXELS = 2200  # caps a giant page (e.g. 14,400 pt) while keeping ~200 DPI for Letter/A4
PAGE_TIMEOUT_SECONDS = 30.0
# A dense page on a slow computer takes longer. It gets a second try once the other pages are read, as long as the
# file has time left. No second try starts unless more than this much stays over for the rest of the reading.
SLOW_PAGE_SECONDS = 150.0
KEPT_FOR_THE_REST_SECONDS = 60.0
MODEL_TIMEOUT_SECONDS = 90.0  # a model on this computer needs longer for a page than Tesseract
PDF_TIMEOUT_SECONDS = 15 * 60.0
convert_from_bytes: Any = _UNLOADED
pytesseract: Any = _UNLOADED


class TempPdfFile:
    """Writes a PDF to a temporary folder at most once, on first use."""

    def __init__(self, content: bytes) -> None:
        self._content = content
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._path: Path | None = None

    @property
    def path(self) -> Path:
        if self._path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="jr-pdf-read-")
            self._path = Path(self._tmpdir.name) / "source.pdf"
            self._path.write_bytes(self._content)
        return self._path

    def close(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self._path = None

    def __enter__(self) -> TempPdfFile:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@dataclass
class PdfReadSession:
    temp_pdf: TempPdfFile
    deadline: float
    page_timeout: float

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def page_timeout_remaining(self) -> float:
        return min(self.page_timeout, self.remaining())


_ACTIVE_PDF_SESSION: ContextVar[PdfReadSession | None] = ContextVar("jr_pdf_read_session", default=None)


def active_pdf_session() -> PdfReadSession | None:
    return _ACTIVE_PDF_SESSION.get()


@contextmanager
def pdf_read_session(
    content: bytes,
    *,
    total_timeout: float | None = None,
    page_timeout: float | None = None,
) -> Iterator[PdfReadSession]:
    existing = _ACTIVE_PDF_SESSION.get()
    if existing is not None:
        yield existing
        return
    effective_total = PDF_TIMEOUT_SECONDS if total_timeout is None else total_timeout
    effective_page = PAGE_TIMEOUT_SECONDS if page_timeout is None else page_timeout
    with TempPdfFile(content) as temp_pdf:
        session = PdfReadSession(
            temp_pdf=temp_pdf,
            deadline=time.monotonic() + effective_total,
            page_timeout=effective_page,
        )
        token = _ACTIVE_PDF_SESSION.set(session)
        try:
            yield session
        finally:
            _ACTIVE_PDF_SESSION.reset(token)


def _get_convert_from_bytes() -> Any:
    """Lazy-load pdf2image.convert_from_bytes while preserving module-level monkeypatches."""
    global convert_from_bytes
    if convert_from_bytes is _UNLOADED:
        try:  # pragma: no cover
            from pdf2image import convert_from_bytes as _convert_from_bytes  # type: ignore

            convert_from_bytes = _convert_from_bytes
        except ImportError:  # pragma: no cover
            convert_from_bytes = None
    return convert_from_bytes


def _get_pytesseract() -> Any:
    """Lazy-load pytesseract while preserving module-level monkeypatches."""
    global pytesseract
    if pytesseract is _UNLOADED:
        try:  # pragma: no cover
            import pytesseract as _pytesseract  # type: ignore

            pytesseract = _pytesseract
        except ImportError:  # pragma: no cover
            pytesseract = None
    return pytesseract


class OCRUnavailable(RuntimeError):
    """The reader cannot work at all now, so there is no use in trying more pages."""


@dataclass
class OCRPage:
    """One page as read from its picture. Empty text means no words were found."""

    text: str
    confidence: float
    method: str
    engine: str


def is_usable_ocr(result: OCRPage) -> bool:
    """True when an OCR result holds readable words, not specks or noise."""
    if is_garbled(result.text):
        return False
    found = readable_characters(result.text)
    if not found:
        return False
    return not (result.confidence < 0.4 and found < USABLE_WITHOUT_A_SCORE)


def _is_timeout_error(exc: BaseException) -> bool:
    return isinstance(exc, (subprocess.TimeoutExpired, TimeoutError)) or (
        isinstance(exc, RuntimeError) and "timeout" in str(exc).lower()
    )


def _effective_page_timeout(timeout: float | None = None) -> float:
    if timeout is not None:
        return timeout
    session = _ACTIVE_PDF_SESSION.get()
    if session is not None:
        return session.page_timeout_remaining()
    return PAGE_TIMEOUT_SECONDS


class BaseOCRProvider:
    backend_id: str = ""
    method: str = ""
    engine: str = ""
    # The most pages of one file this reader may take. None means no limit.
    max_pages: int | None = None

    def available(self) -> bool:
        raise NotImplementedError

    def read_page(self, image: Any) -> OCRPage:
        raise NotImplementedError


class TesseractOCRProvider(BaseOCRProvider):
    backend_id = "ocr.local.tesseract"
    method = "dedicated_ocr"
    engine = "tesseract"

    def available(self) -> bool:
        return _get_pytesseract() is not None

    def read_page(self, image: Any, *, timeout: float | None = None) -> OCRPage:
        tess = _get_pytesseract()
        if tess is None:
            raise OCRUnavailable("pytesseract is not installed")
        tesseract_bin = shutil.which("tesseract")
        if tesseract_bin:
            tess.pytesseract.tesseract_cmd = tesseract_bin
        effective_timeout = _effective_page_timeout(timeout)
        if effective_timeout <= 0:
            raise TimeoutError("Tesseract page timeout")
        deadline = time.monotonic() + effective_timeout

        try:
            data = tess.image_to_data(image, output_type=tess.Output.DICT, timeout=effective_timeout)
            if not isinstance(data, dict):
                raise ValueError("Tesseract table output is not a dictionary")
            lines: list[list[str]] = []
            current: tuple[int, ...] | None = None
            for word, *place in zip(
                data["text"],
                data["block_num"],
                data["par_num"],
                data["line_num"],
                strict=True,
            ):
                cleaned = "" if word is None else str(word).strip()
                if not cleaned:
                    continue
                key = tuple(int(part) for part in place)
                if key != current:
                    lines.append([])
                    current = key
                lines[-1].append(cleaned)
            # Tesseract gives -1 to boxes that are not words, and some builds emit empty or non-numeric cells.
            scores: list[float] = []
            for raw in data["conf"]:
                if raw in ("", None):
                    continue
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val) and val >= 0.0:
                    scores.append(val)
            text = "\n".join(" ".join(line) for line in lines)
            confidence = min(sum(scores) / len(scores), 100.0) / 100.0 if scores else text_score(text)
            return OCRPage(
                text=text,
                confidence=confidence,
                method=self.method,
                engine=self.engine,
            )
        except Exception as exc:
            if type(exc).__name__ == "TesseractNotFoundError":
                raise OCRUnavailable("tesseract is not installed") from exc
            if _is_timeout_error(exc):
                raise
            # Broken table output: fall back to plain image_to_string, in what is left of the page's time.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Tesseract page timeout") from exc
            try:
                plain = tess.image_to_string(image, timeout=remaining)
            except Exception as fallback_exc:
                if type(fallback_exc).__name__ == "TesseractNotFoundError":
                    raise OCRUnavailable("tesseract is not installed") from fallback_exc
                raise
            text = str(plain or "").strip()
            return OCRPage(
                text=text,
                confidence=text_score(text),
                method=self.method,
                engine=self.engine,
            )


class DarklineOCRProvider(BaseOCRProvider):
    """Reads the page from the file itself, so it needs no picture of it."""

    backend_id = "ocr.local.darkline"
    method = "dedicated_ocr"
    engine = "darkline-scan"

    def available(self) -> bool:
        return scan_reader_installed()

    def read_pdf_page(self, path: Path, number: int, *, timeout: float) -> OCRPage:
        text, confidence = read_scan_with_darkline(path, number, timeout=timeout)
        return OCRPage(text=text, confidence=confidence, method=self.method, engine=self.engine)


class VisionModelOCRProvider(BaseOCRProvider):
    backend_id = "ocr.local.vision"
    method = "vision_model"
    engine = "vision_model"

    PROMPT = (
        "Transcribe all readable text from this page exactly as text only. "
        "Preserve headings, lists, and table-like rows when possible. "
        "Do not add commentary. If the page has no words, reply with NONE."
    )

    def __init__(
        self,
        provider_config: ProviderConfig | None = None,
        *,
        model: str | None = None,
        max_pages: int = 8,
    ) -> None:
        self._provider_config = provider_config
        self._model = model
        self.max_pages = max_pages

    def available(self) -> bool:
        return self._provider_config is not None and bool(self._resolved_model())

    def is_local(self) -> bool:
        """Whether a page stays on this computer. Ollama also passes requests for "...cloud" models on."""
        provider = self._provider_config
        if provider is None or not is_local_provider_url(str(provider.base_url)):
            return False
        return not _CLOUD_MODEL_RE.search(self._resolved_model() or "")

    def read_page(self, image: Any) -> OCRPage:
        session = _ACTIVE_PDF_SESSION.get()
        wait = min(MODEL_TIMEOUT_SECONDS, session.remaining()) if session else MODEL_TIMEOUT_SECONDS
        deadline = time.monotonic() + wait
        for think in (False, None):
            with background_sync(self.is_local(), deadline=deadline):
                page = self._read_page(image, think=think)
                if page is not None:
                    return page
        raise OCRUnavailable("The model did not take the page.")

    def _read_page(self, image: Any, *, think: bool | None) -> OCRPage | None:
        provider = self._provider_config
        model = self._resolved_model()
        if provider is None or not model:
            raise OCRUnavailable("No model is set up")
        session = _ACTIVE_PDF_SESSION.get()
        client_timeout = min(MODEL_TIMEOUT_SECONDS, session.remaining()) if session is not None else MODEL_TIMEOUT_SECONDS
        if client_timeout <= 0:
            raise TimeoutError("PDF overall timeout reached")
        headers = {"Content-Type": "application/json"}
        api_key = resolve_provider_api_key(provider.name, str(provider.base_url), provider.api_key)
        if api_key:
            headers["Authorization"] = bearer(api_key)
        content = [
            {"type": "text", "text": self.PROMPT},
            {"type": "image_url", "image_url": self._image_to_data_url(image)},
        ]
        # A system-wide proxy must not get a page meant for this computer.
        # Nor may the server pass the page on to another address.
        client = httpx.Client(
            timeout=client_timeout, headers=headers, trust_env=not self.is_local(), follow_redirects=False
        )
        try:
            base = str(provider.base_url).rstrip("/")
            native = self.is_local() and "ollama" in provider.name.lower()
            if native:
                payload = {
                    "model": model, "stream": False,
                    "messages": [{"role": "user", "content": self.PROMPT,
                                  "images": [content[1]["image_url"].split(",", 1)[1]]}],
                    "options": {"temperature": 0},
                }
                if think is not None:
                    payload["think"] = think
                response = client.post(base.removesuffix("/v1") + "/api/chat", json=payload)
                if think is not None and unsupported_thinking(response):
                    return None
            else:
                response = client.post(self._resolve_chat_endpoint(base), json={
                    "model": model, "stream": False, "temperature": 0,
                    "messages": [{"role": "user", "content": content}],
                })
            response.raise_for_status()
            body = response.json()
        except (httpx.ConnectError, httpx.HTTPStatusError) as exc:
            # The server is away, or this model cannot take pictures.
            raise OCRUnavailable(f"The model did not take the page: {type(exc).__name__}") from exc
        finally:
            client.close()
        reply = body if native else (body.get("choices") or [{}])[0]
        message = (reply.get("message") or {}).get("content") or ""
        if isinstance(message, list):
            message = "\n".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in message)
        text = str(message).strip()
        if text.strip(".").upper() == "NONE":
            text = ""
        return OCRPage(text, text_score(text), self.method, f"{self.engine}:{model}")

    def _resolved_model(self) -> str | None:
        if self._model:
            return self._model
        if self._provider_config is None:
            return None
        return (
            self._provider_config.generator_model
            or self._provider_config.gatherer_model
            or self._provider_config.planner_model
        )

    def _resolve_chat_endpoint(self, base_url: str) -> str:
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _image_to_data_url(self, image) -> str:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def _render_page_from_file(
    pdf_path: Path,
    number: int,
    *,
    timeout: float,
    max_pixels: int = MAX_RENDER_PIXELS,
) -> Any:
    poppler_bin = shutil.which("pdftoppm") or shutil.which("pdftocairo")
    if poppler_bin is None:
        raise OCRUnavailable("poppler is not installed")
    from PIL import Image

    if timeout <= 0:
        raise subprocess.TimeoutExpired(poppler_bin, 0)
    with tempfile.TemporaryDirectory(prefix="jr-pdf-page-") as page_dir:
        output = Path(page_dir) / "page"
        subprocess.run(
            [
                poppler_bin,
                "-f",
                str(number),
                "-l",
                str(number),
                "-singlefile",
                "-scale-to",
                str(max_pixels),
                "-png",
                str(pdf_path),
                str(output),
            ],
            check=True,
            timeout=timeout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        png_path = output.with_suffix(".png")
        if not png_path.exists():
            raise ValueError(f"Page {number} did not render")
        with Image.open(png_path) as opened:
            opened.load()
            image = opened.copy()
    if min(image.size) < SMALLEST_PAGE:  # poppler draws a page it cannot make sense of as a dot
        size = image.size
        image.close()
        raise ValueError(f"Page {number} rendered as {size}")
    return image


def _render_page(
    source: bytes | Path,
    number: int,
    *,
    timeout: float | None = None,
    max_pixels: int = MAX_RENDER_PIXELS,
) -> Any:
    """One page as a picture, bounded in size and time."""
    effective_timeout = _effective_page_timeout(timeout)
    if isinstance(source, Path):
        return _render_page_from_file(source, number, timeout=effective_timeout, max_pixels=max_pixels)
    with TempPdfFile(source) as tmp:
        return _render_page_from_file(tmp.path, number, timeout=effective_timeout, max_pixels=max_pixels)


def _count_pages(source: bytes | Path, *, timeout: float | None = None) -> int:
    """For a file pypdf cannot open. Zero when poppler cannot either."""
    pdfinfo_bin = shutil.which("pdfinfo")
    if pdfinfo_bin is None:
        return 0
    effective_timeout = _effective_page_timeout(timeout)
    if effective_timeout <= 0:
        return 0
    try:
        if isinstance(source, Path):
            result = subprocess.run(
                [pdfinfo_bin, str(source)],
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
        else:
            with TempPdfFile(source) as tmp:
                result = subprocess.run(
                    [pdfinfo_bin, str(tmp.path)],
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
        if result.returncode != 0:
            return 0
        for line in result.stdout.splitlines():
            if line.startswith("Pages:"):
                return int(line.split(":", 1)[1].strip())
        return 0
    except Exception:
        return 0


class OCRRouter:
    def __init__(
        self,
        settings: OCRSettings,
        *,
        provider_config: ProviderConfig | None = None,
        vision_model: str | None = None,
        vision_max_pages: int = 8,
    ) -> None:
        self._settings = settings
        self._providers: dict[str, BaseOCRProvider] = {
            "ocr.local.tesseract": TesseractOCRProvider(),
            "ocr.local.darkline": DarklineOCRProvider(),
            "ocr.local.vision": VisionModelOCRProvider(
                provider_config,
                model=vision_model,
                max_pages=vision_max_pages,
            ),
        }
        self._render_unavailable = False
        # darkline's reader: pages it has read, the seconds that took, and the scanned pages still to come.
        self._scans_read, self._scan_seconds, self._scans_left = 0, 0.0, 0
        self.attempted: list[str] = []

    def read(self, content: bytes, pages: list[PdfPage]) -> list[PdfPage]:
        """Judge every page, and read the ones whose text layer is not enough."""
        with pdf_read_session(content) as session:
            if not pages:
                count = _count_pages(session.temp_pdf.path, timeout=session.page_timeout_remaining())
                pages = [PdfPage(number, failed=True) for number in range(1, count + 1)]
            slow: list[tuple[PdfPage, list[OCRPage]]] = []
            limits = {"threshold": self._settings.extractable_text_threshold, "min_characters": self._settings.min_characters}
            scans = {page.number for page in pages if needs_ocr(page, **limits)}
            self._scans_left = len(scans)
            for page in pages:
                if page.number in scans:
                    if session.remaining() <= 0:
                        self._mark_unread(page)
                    else:
                        results, in_time = self._read_picture(page, session, self._backends())
                        if in_time or any(map(is_usable_ocr, results)):
                            self._settle(page, results)
                        else:
                            slow.append((page, results))
                    self._scans_left -= 1
                elif not page.text.strip():
                    page.state = "blank"
            for page, results in slow:
                usual, left = session.page_timeout, session.remaining() - KEPT_FOR_THE_REST_SECONDS
                if left > usual:
                    session.page_timeout = min(SLOW_PAGE_SECONDS, left)
                    results = results + self._read_picture(page, session, ["ocr.local.tesseract"])[0]
                    session.page_timeout = usual
                self._settle(page, results)
            return pages

    def _backends(self) -> list[str]:
        chosen = self._backends_of_policy()
        if self._settings.scan_reader != "darkline" or "ocr.local.tesseract" not in chosen:
            return chosen
        at = chosen.index("ocr.local.tesseract")  # Tesseract stays behind it, for a page darkline can't read.
        return [*chosen[:at], "ocr.local.darkline", *chosen[at:]]

    def _seconds_for_darkline(self, session: PdfReadSession) -> float:
        """How long it may take for the next page. None left when the file would not be finished at its pace."""
        left = session.remaining() - KEPT_FOR_THE_REST_SECONDS
        if self._scans_read and self._scan_seconds / self._scans_read * self._scans_left > left:
            return 0.0
        return min(SLOW_PAGE_SECONDS, left)

    def _read_with_darkline(self, reader: DarklineOCRProvider, page: PdfPage, session: PdfReadSession) -> OCRPage | None:
        seconds = self._seconds_for_darkline(session)
        if seconds <= 0:
            return None
        started = time.monotonic()
        try:
            return reader.read_pdf_page(session.temp_pdf.path, page.number, timeout=seconds)
        except Exception:
            logger.info("darkline could not read scanned page %d", page.number, exc_info=True)
            return None
        finally:
            self._scans_read += 1
            self._scan_seconds += time.monotonic() - started

    def _backends_of_policy(self) -> list[str]:
        policy = self._settings.policy
        if policy == OCRPolicy.OFF:
            return []
        if policy == OCRPolicy.DEDICATED_OCR:
            return ["ocr.local.tesseract"]
        if policy == OCRPolicy.VISION_MODEL:
            return ["ocr.local.vision"]
        if policy == OCRPolicy.HYBRID:
            return ["ocr.local.tesseract", "ocr.local.vision"]
        return self._settings.preferred_backends

    def _mark_unread(self, page: PdfPage) -> None:
        page.state = "unread"
        if is_garbled(page.text):
            page.text = ""

    def _read_picture(self, page: PdfPage, session: PdfReadSession, backends: list[str]) -> tuple[list[OCRPage], bool]:
        """What the readers saw on the page, and whether Tesseract finished in time."""
        results: list[OCRPage] = []
        in_time = True
        image: Any = None
        try:
            for backend_id in backends:
                if session.remaining() <= 0:
                    break
                provider = self._providers.get(backend_id)
                if provider is None or provider.max_pages == 0 or not provider.available():
                    continue
                if (
                    not self._settings.allow_cloud_fallback
                    and isinstance(provider, VisionModelOCRProvider)
                    and not provider.is_local()
                ):
                    page.not_sent = True
                    continue
                if backend_id == "ocr.local.tesseract" and any(r.engine == DarklineOCRProvider.engine and is_usable_ocr(r) for r in results):
                    continue
                if backend_id not in self.attempted:
                    self.attempted.append(backend_id)
                if isinstance(provider, DarklineOCRProvider):
                    if result := self._read_with_darkline(provider, page, session):
                        results.append(result)
                        if self._settings.policy != OCRPolicy.HYBRID and is_usable_ocr(result):
                            break
                    continue
                if self._render_unavailable:  # darkline needs no picture, so it still gets its turn on every page.
                    break
                if image is None:
                    try:
                        image = _render_page(session.temp_pdf.path, page.number, timeout=session.page_timeout_remaining())
                    except OCRUnavailable as exc:
                        logger.warning("PDF rendering stopped: %s", exc)
                        self._render_unavailable = True
                        break
                    except Exception:
                        logger.info("Could not render PDF page %d", page.number, exc_info=True)
                        break
                try:
                    if provider.max_pages is not None:
                        provider.max_pages -= 1
                    results.append(provider.read_page(image))
                except OCRUnavailable as exc:
                    logger.warning("%s stopped: %s", backend_id, exc)
                    provider.max_pages = 0
                except Exception as exc:
                    in_time = in_time and not (backend_id == "ocr.local.tesseract" and _is_timeout_error(exc))
                    logger.info("%s could not read page %d", backend_id, page.number, exc_info=True)
                if self._settings.policy != OCRPolicy.HYBRID and results and is_usable_ocr(results[-1]):
                    break
        finally:
            if image is not None:
                image.close()
        return results, in_time

    def _settle(self, page: PdfPage, results: list[OCRPage]) -> None:
        """Keep the better of the text layer and what was read from the picture."""
        if not results:
            self._mark_unread(page)
            return
        garbled = is_garbled(page.text)
        typed = 0 if garbled else readable_characters(page.text)
        best = max(
            results,
            key=lambda result: (is_usable_ocr(result), result.confidence, readable_characters(result.text)),
        )
        found = readable_characters(best.text) if is_usable_ocr(best) else 0
        prefer_typed = (
            self._settings.dual_merge_strategy == "prefer_text_parser"
            and typed >= self._settings.min_characters
            and text_score(page.text) >= best.confidence
        )
        sure = best.confidence >= RELIABLE_CONFIDENCE.get(best.engine, RELIABLE_OCR_CONFIDENCE)
        # Typed characters are exact. Give them up only for clearly more text.
        if found and not prefer_typed and (not typed or (sure and found >= typed * 1.5)):
            page.text, page.state = best.text, "ocr"
            page.confidence, page.engine = best.confidence, best.engine
        elif not typed:
            page.text = ""
            page.state = "unread" if (page.failed or garbled) else "picture"
        elif not prefer_typed:
            # A poor scan with a typed stamp: far more words were seen than typed, but none to rely on.
            seen = max(0 if is_garbled(result.text) else readable_characters(result.text) for result in results)
            if seen >= max(typed * 1.5, USABLE_WITHOUT_A_SCORE):
                page.state = "unread"
