"""Deterministic, reviewable search questions from screened, redacted text."""

import re
from itertools import zip_longest

from .source_screening import SourceScreener

_FACT = re.compile(r"^(.{3,85}?)\s+(is|are|was|were|requires?|includes?|contains?|costs?|expires?|lasts?|provides?)\s+(.{3,})$", re.I)
_HEADER = re.compile(r"^(?:Document|Context|Section|Summary|Page|Source|Key topics):", re.I)


def _question(sentence: str) -> str | None:
    match = _FACT.match(sentence.rstrip("."))
    if not match:
        return None
    subject, verb, value = match.groups()
    verb = verb.lower()
    if verb in {"is", "are", "was", "were"}:
        if re.search(r"\d", value):
            return f"What {verb} {subject}?"
        return f"What {verb} described as {value}?"
    auxiliary = "does" if verb.endswith("s") else "do"
    stem = verb.removesuffix("s")
    prefix = {"expire": "When", "last": "How long", "cost": "How much"}.get(stem, "What")
    return f"{prefix} {auxiliary} {subject} {stem}?"


def draft_questions(store, redact, limit: int = 12) -> list[dict]:
    screener = SourceScreener(store)
    groups = []
    seen = set()
    for doc in store.list():
        if len(groups) >= limit:
            break
        if doc.metadata.get("processing_status", "ready") != "ready" or screener.is_withheld(doc.id):
            continue
        candidates = []
        for line in redact(doc.text).splitlines():
            if _HEADER.match(line) or "[" in line or len(line) > 5000:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                sentence = sentence.strip(" #*–-\t")
                if not 16 <= len(sentence) <= 240:
                    continue
                question = _question(sentence)
                if question and question.casefold() not in seen:
                    seen.add(question.casefold())
                    candidates.append({"question": question, "document_id": doc.id, "reference": sentence})
                if len(candidates) >= 4:
                    break
            if len(candidates) >= 4:
                break
        if candidates:
            groups.append(candidates)
    drafts = [item for batch in zip_longest(*groups) for item in batch if item][:limit]
    for i, item in enumerate(drafts):
        item["validation"] = i >= len(drafts) - max(2, len(drafts) // 3)
    return drafts
