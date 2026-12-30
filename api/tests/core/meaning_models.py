"""Stand-ins for the two models. Words that mean the same are the same to them, and everything else is far apart.

Also a program that builds a shelf with them, so that a test can end it at any moment: ``python meaning_models.py FOLDER``.
"""
from __future__ import annotations

import json
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from app.shelves import build, models
from app.shelves.store import Shelf

MEANS = {"wages": "pay", "salary": "pay", "salaries": "pay", "paid": "pay", "workers": "staff", "employees": "staff", "automobile": "car",
         "vehicle": "car", "haustiere": "pets", "dogs": "pets", "physician": "doctor"}
_SMALL = {"the", "a", "of", "is", "are", "in", "on", "and", "to", "get", "their", "when", "do", "for", "sind"}


def ideas(text):
    return [MEANS.get(word, word) for word in re.findall(r"\w+", text.lower()) if word not in _SMALL]


def vector(text):
    found = sum((np.random.default_rng(zlib.crc32(idea.encode())).standard_normal(384) for idea in ideas(text)), np.full(384, 1e-3))
    return (found / np.linalg.norm(found)).astype("f4")


class SearchModel:
    def encode(self, texts):
        return vector(texts) if isinstance(texts, str) else np.stack([vector(text) for text in texts])


class RerankingModel:
    def has_room(self, question):
        return len(question.split()) < 768

    def predict(self, pairs):
        if any(len(question.split()) > 1000 for question, _ in pairs):
            raise ValueError("Truncation error: Sequence to truncate too short to respect the provided max_length")
        return [8 * len(set(ideas(question)) & set(ideas(text))) - 1 for question, text in pairs]


def install(patch, *there):
    """Have these models on this computer, and no other ones."""
    held = {models.SEARCH: SearchModel(), models.RERANKING: RerankingModel()}
    ask = build.Reader.ask

    def answer(reader, job):
        return held[models.SEARCH].encode(job["texts"]).astype("<f2").tobytes() if "texts" in job and "do" not in job else ask(reader, job)

    patch(models, "is_there", lambda name: name in there)
    patch(models.Models, "get", lambda self, name: held[name] if name in there else None)
    patch(build.Reader, "ask", answer)


if __name__ == "__main__":
    install(setattr, models.SEARCH)
    build._BATCH_SECONDS = 0.05
    answer = build.Reader.ask
    build.Reader.ask = lambda reader, job: (time.sleep(0.02 * ("do" not in job)), answer(reader, job))[1]
    from app.shelves import encode

    encode._EXCERPTS_AT_ONCE = 5
    with build.Builder(Shelf(Path(sys.argv[1])), readers=1) as builder:
        print(json.dumps(builder.update()))
