"""Search a bounded window of original PDF pages, with optional local CLIP."""

from __future__ import annotations

import base64
import io
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

from ..model_store import EXTRA_COMMAND
from .pdf_evidence import MAX_PDF_BYTES, PDFEvidenceUnavailable
from .pdf_pages import PdfPage, tidy_text_layers

_WINDOW = 12
_MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_clip(path):
    try:
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    except ImportError as exc:
        raise PDFEvidenceUnavailable(
            f"Picture search needs the optional PyTorch packages. Install them with: {EXTRA_COMMAND}"
        ) from exc

    if not Path(path).is_dir():
        raise ValueError("Missing local CLIP directory")
    model = CLIPModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
    tokenizer = CLIPTokenizer.from_pretrained(path, local_files_only=True)
    processor = CLIPImageProcessor.from_pretrained(path, local_files_only=True)
    return model, tokenizer, processor


def visual_scores(path, images, question):
    try:
        import torch
    except ImportError as exc:
        raise PDFEvidenceUnavailable(
            f"Picture search needs the optional PyTorch packages. Install them with: {EXTRA_COMMAND}"
        ) from exc

    with _MODEL_LOCK, torch.inference_mode():
        model, tokenizer, processor = _load_clip(path)
        tokens = tokenizer([question], return_tensors="pt", truncation=True, max_length=77)
        pixels = processor(images=images, return_tensors="pt")
        return model(**tokens, **pixels).logits_per_text[0].tolist()


def rank_pages(question, texts, visual=None):
    tokens = set(re.findall(r"\w+", question.casefold()))
    scores = {}
    lexical = []
    for i, text in enumerate(texts):
        words = set(re.findall(r"\w+", text.casefold()))
        overlap = len(tokens & words)
        if overlap:
            lexical.append((i, overlap + 2 * (question.casefold() in text.casefold())))
    for rank, (index, _) in enumerate(sorted(lexical, key=lambda x: -x[1]), 1):
        scores[index] = 1 / (4 + rank)
    if visual is not None:
        for rank, index in enumerate(sorted(range(len(visual)), key=lambda i: -visual[i]), 1):
            scores[index] = scores.get(index, 0) + 1 / (4 + rank)
    return sorted(scores, key=lambda i: -scores[i])[:3]


def search_pages(content: bytes, question: str, first_page: int) -> dict:
    from pdf2image import convert_from_bytes
    from pypdf import PdfReader

    if len(content) > MAX_PDF_BYTES or not content.startswith(b"%PDF-"):
        raise PDFEvidenceUnavailable("PDF cannot be previewed")
    try:
        reader = PdfReader(io.BytesIO(content))
        count = len(reader.pages)
        if reader.is_encrypted or not 1 <= first_page <= count:
            raise PDFEvidenceUnavailable("Unavailable page range")
        last = min(count, first_page + _WINDOW - 1)
        pages = [PdfPage(i + 1, (reader.pages[i].extract_text(extraction_mode="layout") or "")[:50000], engine="pypdf")
                 for i in range(first_page - 1, last)]
        tidy_text_layers(pages)  # As the stored text, so that a word split over two lines is found here too.
        texts = [page.text for page in pages]
        path = os.environ.get("AUTORAG_CLIP_MODEL_PATH", "").strip()
        visual = None
        if path:
            thumbnails = convert_from_bytes(content, first_page=first_page, last_page=last, size=384, timeout=20)
            if len(thumbnails) != len(texts):
                raise PDFEvidenceUnavailable("Could not render all pages")
            visual = visual_scores(path, thumbnails, question)
        hits = []
        for index in rank_pages(question, texts, visual):
            page = first_page + index
            image = convert_from_bytes(content, first_page=page, last_page=page, size=1200, timeout=10)[0]
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            hits.append({"page_number": page, "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii")})
        return {"pages": hits, "first": first_page, "last": last, "total": count, "visual": visual is not None}
    except PDFEvidenceUnavailable:
        raise
    except Exception as exc:
        raise PDFEvidenceUnavailable("Check the PDF, Poppler installation and local visual model.") from exc
