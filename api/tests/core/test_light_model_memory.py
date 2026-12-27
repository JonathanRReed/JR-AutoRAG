"""The batches of the light models stay small, and all models share a few threads."""

import random

import pytest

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
    assert [len(batch) for batch in _batches([100] * 40)] == [10, 10, 10, 10]


def test_a_reranker_groups_its_texts_by_tokens_alone():
    assert [len(batch) for batch in _batches([512] * 8, OnnxReranker)] == [2, 2, 2, 2]


def test_every_model_uses_the_same_threads(monkeypatch):
    monkeypatch.delenv("AUTORAG_ONNX_THREADS", raising=False)
    assert light_runtime._workers() is light_runtime._workers() and light_runtime.worker_count() == 2
    monkeypatch.setenv("AUTORAG_ONNX_THREADS", "5")
    assert light_runtime.worker_count() == 5


def test_one_question_keeps_its_result_without_another_copy():
    from types import SimpleNamespace

    import numpy as np

    net = OnnxEmbedder.__new__(OnnxEmbedder)
    net.inputs, net.output, net.pad_id = set(), "out", 0
    vector = np.array([[1, 2, 3]], dtype=np.float32)
    net.session = SimpleNamespace(run=lambda *args: [vector])
    assert net._run([[1, 2]], None, lambda hidden, mask: hidden) is vector


@pytest.mark.parametrize("size", ["a8m", "a25m"])
def test_bekko_keeps_merge_ranks_and_word_boundaries_without_loading_the_full_vocab(tmp_path, monkeypatch, size):
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    tokens = ["<unk>", "<s>", "</s>", "a", "b", "c", "▁", "ab", "abc", "▁abc", "bc", "aa", "aaaa", "▁a"]
    tokens += [f"<0x{i:02X}>" for i in range(256)]
    pairs = [("a", "b"), ("b", "c"), ("ab", "c"), ("▁", "abc"), ("a", "a"), ("aa", "aa"), ("▁", "a")]
    original = Tokenizer(models.BPE(vocab={s: i for i, s in enumerate(tokens)}, merges=pairs,
                                    unk_token="<unk>", byte_fallback=True))
    original.normalizer = normalizers.Replace(" ", "▁")
    original.pre_tokenizer = pre_tokenizers.Metaspace()
    original.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)])
    original.add_special_tokens(["<s>", "</s>"])
    path = tmp_path / "tokenizer.json"
    original.save(str(path))
    session = SimpleNamespace(get_inputs=lambda: [], get_outputs=lambda: [SimpleNamespace(name="output")])
    runtime = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=lambda *a, **kw: session,
                              GraphOptimizationLevel=SimpleNamespace(ORT_DISABLE_ALL=0))
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    model = OnnxEmbedder(tmp_path / "model.onnx", path, pad_id=0, max_tokens=8192,
                         prepared=True, model_id=f"hotchpotch/bekko-embedding-v1-{size}")
    small = model.tokenizer

    assert hasattr(small, "base")
    assert small.base.token_to_id("abc") is None
    texts = ["", "abc ab a", "abc ", "  a  b", "aaaaa", "a b", "<s>abc<s> a", "abc\nbc\t🍎", "a" * 1025, "bca" * 100]
    assert list(small.rows(texts)) == [c.ids for c in original.encode_batch_fast(texts)]

    # Repeated words in a batch need only one pass through the merge rules.
    texts = ["abc abc", "abc"]
    with patch.object(small, "_merge", wraps=small._merge) as merge:
        assert list(small.rows(texts)) == [c.ids for c in original.encode_batch_fast(texts)]
        merge.assert_called_once()
        list(small.rows(texts))
        assert merge.call_count == 2


def test_bekko_reads_merges_in_blocks():
    import json

    from app.bekko import _rules

    pairs = [["a", "b"], ["],\n", "\n"], ["c", '"']] * 4000
    source = json.dumps(pairs, indent=4).encode()
    assert list(_rules(source, 1, len(source) - 1)) == pairs
