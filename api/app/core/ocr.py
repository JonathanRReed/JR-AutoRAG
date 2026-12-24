"""OCR routing and confidence-scored local-first extraction."""

from __future__ import annotations

import base64
import io
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..schemas.config import OCRPolicy, OCRSettings, ProviderConfig
from .pdf_pages import PdfPage, is_garbled, needs_ocr, readable_characters, text_score
from .providers import resolve_provider_api_key

logger = logging.getLogger(__name__)

_UNLOADED: Any = object()
SMALLEST_PAGE = 50  # pixels. At the usual 200 dots per inch this is a quarter of an inch.
convert_from_bytes: Any = _UNLOADED
pytesseract: Any = _UNLOADED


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
        return _get_convert_from_bytes() is not None and _get_pytesseract() is not None

    def read_page(self, image: Any) -> OCRPage:
        tess = _get_pytesseract()
        if tess is None:
            raise OCRUnavailable("pytesseract is not installed")
        tesseract_bin = shutil.which("tesseract")
        if tesseract_bin:
            tess.pytesseract.tesseract_cmd = tesseract_bin
        try:
            data = tess.image_to_data(image, output_type=tess.Output.DICT)
        except Exception as exc:
            if type(exc).__name__ == "TesseractNotFoundError":
                raise OCRUnavailable("tesseract is not installed") from exc
            raise

        lines: list[list[str]] = []
        current: tuple[int, ...] | None = None
        for word, *place in zip(data["text"], data["block_num"], data["par_num"], data["line_num"], strict=True):
            cleaned = str(word).strip()
            if not cleaned:
                continue
            key = tuple(int(part) for part in place)
            if key != current:
                lines.append([])
                current = key
            lines[-1].append(cleaned)
        # Tesseract gives -1 to boxes that are not words.
        scores = [float(score) for score in data["conf"] if float(score) >= 0]
        return OCRPage(
            text="\n".join(" ".join(line) for line in lines),
            confidence=min(sum(scores) / len(scores), 100.0) / 100.0 if scores else 0.0,
            method=self.method,
            engine=self.engine,
        )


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
        return (
            _get_convert_from_bytes() is not None
            and self._provider_config is not None
            and bool(self._resolved_model())
        )

    def read_page(self, image: Any) -> OCRPage:
        provider = self._provider_config
        model = self._resolved_model()
        if provider is None or not model:
            raise OCRUnavailable("No model is set up")
        headers = {"Content-Type": "application/json"}
        api_key = resolve_provider_api_key(provider.name, str(provider.base_url), provider.api_key)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        content = [
            {"type": "text", "text": self.PROMPT},
            {"type": "image_url", "image_url": self._image_to_data_url(image)},
        ]
        client = httpx.Client(timeout=90.0, headers=headers)
        try:
            response = client.post(
                self._resolve_chat_endpoint(str(provider.base_url)),
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    "stream": False,
                    "temperature": 0,
                },
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.ConnectError, httpx.HTTPStatusError) as exc:
            # The server is away, or this model cannot take pictures.
            raise OCRUnavailable(f"The model did not take the page: {type(exc).__name__}") from exc
        finally:
            client.close()
        message = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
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


def _render_page(content: bytes, number: int) -> Any:
    """One page as a picture. A long scan is never held in memory whole."""
    convert = _get_convert_from_bytes()
    if convert is None:
        raise OCRUnavailable("pdf2image is not installed")
    poppler_bin = shutil.which("pdftoppm") or shutil.which("pdftocairo")
    if poppler_bin is None:
        raise OCRUnavailable("poppler is not installed")
    images = convert(content, poppler_path=str(Path(poppler_bin).parent), first_page=number, last_page=number)
    if not images:
        raise ValueError(f"Page {number} did not render")
    if min(images[0].size) < SMALLEST_PAGE:  # poppler draws a page it cannot make sense of as a dot
        raise ValueError(f"Page {number} rendered as {images[0].size}")
    return images[0]


def _count_pages(content: bytes) -> int:
    """For a file pypdf cannot open. Zero when poppler cannot either."""
    try:
        from pdf2image import pdfinfo_from_bytes

        return int(pdfinfo_from_bytes(content)["Pages"])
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
            "ocr.local.vision": VisionModelOCRProvider(
                provider_config,
                model=vision_model,
                max_pages=vision_max_pages,
            ),
        }
        self.attempted: list[str] = []

    def read(self, content: bytes, pages: list[PdfPage]) -> list[PdfPage]:
        """Judge every page, and read the ones whose text layer is not enough."""
        if not pages:
            pages = [PdfPage(number, failed=True) for number in range(1, _count_pages(content) + 1)]
        for page in pages:
            if needs_ocr(
                page,
                threshold=self._settings.extractable_text_threshold,
                min_characters=self._settings.min_characters,
            ):
                self._read_page(content, page)
            elif not page.text.strip():
                page.state = "blank"
        return pages

    def _backends(self) -> list[str]:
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

    def _read_page(self, content: bytes, page: PdfPage) -> None:
        results: list[OCRPage] = []
        image: Any = None
        try:
            for backend_id in self._backends():
                provider = self._providers.get(backend_id)
                if provider is None or provider.max_pages == 0 or not provider.available():
                    continue
                if backend_id not in self.attempted:
                    self.attempted.append(backend_id)
                try:
                    if image is None:
                        image = _render_page(content, page.number)
                    if provider.max_pages is not None:
                        provider.max_pages -= 1
                    results.append(provider.read_page(image))
                except OCRUnavailable as exc:
                    logger.warning("%s stopped: %s", backend_id, exc)
                    provider.max_pages = 0
                except Exception:
                    logger.info("%s could not read page %d", backend_id, page.number, exc_info=True)
                if self._settings.policy != OCRPolicy.HYBRID and results and results[-1].text.strip():
                    break
        finally:
            if image is not None:
                image.close()
        self._settle(page, results)

    def _settle(self, page: PdfPage, results: list[OCRPage]) -> None:
        """Keep the better of the text layer and what was read from the picture."""
        if not results:
            page.state = "unread"
            if is_garbled(page.text):
                page.text = ""
            return
        garbled = is_garbled(page.text)
        typed = 0 if garbled else readable_characters(page.text)
        best = max(results, key=lambda result: (bool(result.text.strip()), result.confidence))
        found = readable_characters(best.text)
        if best.confidence < 0.4 and found < 40:
            found = 0  # Specks and textures in a photo look like a few odd letters.
        prefer_typed = self._settings.dual_merge_strategy == "prefer_text_parser" and typed >= self._settings.min_characters
        # Typed characters are exact. Give them up only for clearly more text.
        if found and not prefer_typed and (not typed or (best.confidence >= 0.5 and found >= typed * 1.5)):
            page.text, page.state = best.text, "ocr"
            page.confidence, page.engine = best.confidence, best.engine
        elif not typed:
            page.text, page.state = "", "picture"
