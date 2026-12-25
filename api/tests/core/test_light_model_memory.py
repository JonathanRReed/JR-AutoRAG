"""The batches of the light models stay small, and all models share a few threads."""

import random

from app import light_runtime
from app.light_runtime import BATCH_BYTES, BATCH_TOKENS, OnnxEmbedder, OnnxReranker, batch_bytes


def _batches(lengths: list[int], kind: type = OnnxEmbedder) -> list[list[int]]:
    return kind.__new__(kind)._batches(lengths)


def test_no_batch_takes_more_memory_than_one_long_text():
    draw = random.Random(1)
    for longest in (30, 400, 1024):
        lengths = [draw.randint(1, longest) for _ in range(300)]
        batches = _batches(lengths)
        assert sorted(i for batch in batches for i in batch) == list(range(300))
        for batch in batches:
            width = max(lengths[i] for i in batch)
            assert len(batch) * width <= BATCH_TOKENS and batch_bytes(len(batch), width) <= BATCH_BYTES


def test_long_texts_get_a_batch_of_their_own_and_short_ones_share():
    assert [len(batch) for batch in _batches([1024] * 3)] == [1, 1, 1]
    assert [len(batch) for batch in _batches([100] * 40)] == [20, 20]


def test_a_reranker_groups_its_texts_by_tokens_alone():
    assert [len(batch) for batch in _batches([512] * 8, OnnxReranker)] == [4, 4]


def test_every_model_uses_the_same_threads(monkeypatch):
    monkeypatch.delenv("AUTORAG_ONNX_THREADS", raising=False)
    assert light_runtime._workers() is light_runtime._workers() and light_runtime.worker_count() == 2
    monkeypatch.setenv("AUTORAG_ONNX_THREADS", "5")
    assert light_runtime.worker_count() == 5
