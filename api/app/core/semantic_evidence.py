"""Optional local natural language inference over the passages a claim cites."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

from ..model_store import EXTRA_COMMAND
from .model_inputs import check_view

_LOCK = Lock()
_LABELS = {"entailment", "contradiction", "neutral"}
_MARKER = re.compile(r"\[(?:Source:\s*)?\d+\]")


class EvidenceRuntimeUnavailable(RuntimeError):
    """The optional PyTorch/transformers packages needed for local NLI are not installed."""


def model_path() -> str:
    return os.environ.get("AUTORAG_NLI_MODEL_PATH", "").strip()


def model_revision() -> str:
    root = model_path()
    if not root:
        return "disabled"
    try:
        return repr([(p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(Path(root).iterdir())])
    except OSError:
        return "unavailable"


@lru_cache(maxsize=1)
def _load(path: str, revision: str):
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise EvidenceRuntimeUnavailable(
            f"The local evidence model needs the optional PyTorch packages. Install them with: {EXTRA_COMMAND}"
        ) from exc

    if not Path(path).is_dir():
        raise ValueError("Expected a local NLI model directory")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    if set(labels) != _LABELS:
        raise ValueError("Expected a three-label entailment model")
    return tokenizer, model, labels


def predict(pairs: list[tuple[str, str]]) -> list[str]:
    try:
        import torch
    except ImportError as exc:
        raise EvidenceRuntimeUnavailable(
            f"The local evidence model needs the optional PyTorch packages. Install them with: {EXTRA_COMMAND}"
        ) from exc

    predictions = []
    with _LOCK, torch.inference_mode():
        tokenizer, model, labels = _load(model_path(), model_revision())
        for start in range(0, len(pairs), 4):
            batch = pairs[start:start + 4]
            inputs = tokenizer([p[0] for p in batch], [p[1] for p in batch],
                               truncation="only_first", max_length=512, padding=True, return_tensors="pt")
            check_view()
            scores = model(**inputs).logits.softmax(dim=-1)
            for row in scores:
                probability, label = row.max(dim=0)
                predictions.append(labels[int(label)] if float(probability) >= 0.8 else "neutral")
    return predictions


def verify_claims(claims: list[dict], chunks: list, predictor=predict) -> dict:
    """Never upgrade a failed numeric, polarity or source check."""
    by_id = {chunk.id: chunk.snippet for chunk in chunks}
    pairs = []
    owners = []
    verdicts = [set() for _ in claims]
    for index, item in enumerate(claims[:16]):
        if item["status"] == "invalid_citation":
            continue
        claim = _MARKER.sub("", item["claim"]).strip()
        if not claim or len(claim) > 600:
            continue
        sources = item.get("cited_source_ids", [])
        if len(sources) > 4:
            continue
        for source in sources:
            if source in by_id:
                pairs.append((by_id[source][:4000], claim))
                owners.append(index)
    if pairs:
        for owner, label in zip(owners, predictor(pairs), strict=True):
            # An unrelated premise can yield a high contradiction score.
            # Without shared subject words it is only a lack of evidence.
            if label == "contradiction" and claims[owner].get("term_overlap", 0) < 0.25:
                label = "neutral"
            verdicts[owner].add(label)
    supported = 0
    for item, labels in zip(claims, verdicts, strict=True):
        if "contradiction" in labels:
            verdict = "conflicting" if "entailment" in labels else "contradicted"
        elif "entailment" in labels and item["status"] == "supported":
            verdict = "supported"
            supported += 1
        else:
            verdict = "insufficient"
        item["semantic_verdict"] = verdict
        if verdict != "supported" and item["status"] == "supported":
            item["status"] = "unsupported"
    return {"claims": len(claims), "supported": supported, "pairs": len(pairs),
            "passed": bool(claims) and supported == len(claims)}
