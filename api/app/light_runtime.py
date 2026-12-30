"""Run small int8 ONNX embedders and rerankers without PyTorch.

Needs numpy, tokenizers and onnxruntime. Import it lazily: the API must start,
and search by keywords, on a machine where onnxruntime has no build.

A few small batches run side by side, each on a single thread. All models share these
threads: the system keeps the memory a thread has used, so every thread counts.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import cache
from itertools import islice
from pathlib import Path

import numpy as np

from .bekko import BekkoTokenizer

# The most tokens (padding included) and the most memory of one batch.
BATCH_TOKENS = 1024
BATCH_BYTES = 120_000_000
# Longer texts are embedded in windows of this many tokens and averaged, so no
# text is cut off and attention memory, which grows with the square, stays small.
WINDOW_TOKENS = 1024
_PASSAGE_TOKENS = 256  # Room for most passages. With less, a score says little about the passage.


def batch_bytes(rows: int, width: int) -> int:
    """Measured with Bekko a25m: 2,048 tokens took 60, 115 and 215 MB at 100, 400 and 1,024 tokens to a row."""
    return rows * width * (20_000 + 90 * width)


@cache
def _workers() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(worker_count(), thread_name_prefix="autorag-onnx")


def worker_count() -> int:
    """Batches to run side by side: AUTORAG_ONNX_THREADS, or two. Eight were not twice as fast as two."""
    try:
        chosen = int(os.environ.get("AUTORAG_ONNX_THREADS", "0"))
    except ValueError:
        chosen = 0
    return max(1, chosen) if chosen else 2


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Read float32 tensors from a safetensors file: a length, a JSON header, raw bytes."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + size])
    out = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if entry["dtype"] != "F32":
            raise ValueError(f"Unsupported tensor type {entry['dtype']} in {path.name}")
        start, end = entry["data_offsets"]
        out[name] = np.frombuffer(raw[8 + size + start:8 + size + end], dtype="<f4").reshape(entry["shape"])
    return out


class OnnxEncoder:
    """A tokenizer and an ONNX session. Subclasses turn hidden states into numbers."""

    batch_bytes_limit = float("inf")

    def __init__(self, model_path: Path, tokenizer_path: Path, *, pad_id: int, max_tokens: int,
                 output: str | None = None, prepared: bool = False,
                 model_id: str = "") -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_id = model_id
        # Both pinned models use the same tokenizer.json.
        if prepared and model_id in {"hotchpotch/bekko-embedding-v1-a8m", "hotchpotch/bekko-embedding-v1-a25m"}:
            self.tokenizer = BekkoTokenizer(tokenizer_path)
        else:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()
        self.pad_id, self.max_tokens = pad_id, max_tokens
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        # Batches differ in shape, so an arena would keep the largest of each.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.log_severity_level = 3
        if prepared:  # model_store already optimized the graph; doing it again would copy the mapped weights
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.output = output or self.session.get_outputs()[0].name

    def _batches(self, lengths: Sequence[int]) -> list[list[int]]:
        """Group rows of similar length so little work goes into padding."""
        order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
        batches: list[list[int]] = []
        current: list[int] = []
        for index in order:
            longest = lengths[current[0]] if current else lengths[index]
            rows_now = len(current) + 1
            if current and (longest * rows_now > BATCH_TOKENS or batch_bytes(rows_now, longest) > self.batch_bytes_limit):
                batches.append(current)
                current = []
            current.append(index)
        if current:
            batches.append(current)
        return batches

    def _run(self, rows: list[list[int]], types: list[list[int]] | None,
             finish: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        """Run every row and return ``finish(hidden, mask)`` per row, in input order."""
        def one(batch: list[int]) -> tuple[list[int], np.ndarray]:
            width = max(len(rows[i]) for i in batch)
            ids = np.full((len(batch), width), self.pad_id, dtype=np.int64)
            mask = np.zeros((len(batch), width), dtype=np.int64)
            for line, i in enumerate(batch):
                ids[line, :len(rows[i])] = rows[i]
                mask[line, :len(rows[i])] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                kinds = np.zeros_like(ids)
                if types is not None:
                    for line, i in enumerate(batch):
                        kinds[line, :len(types[i])] = types[i]
                feed["token_type_ids"] = kinds
            return batch, finish(self.session.run([self.output], feed)[0], mask)

        batches = self._batches([len(row) for row in rows])
        # Never more batches in the pool than it has threads, so a question gets its turn while files are indexed.
        pool, waiting, parts = _workers(), iter(batches), []
        if len(rows) == 1:
            # A single result is already in order. Skip the wait set and reassembly.
            return pool.submit(one, batches[0]).result()[1].astype(np.float32, copy=False)
        running = {pool.submit(one, batch) for batch in islice(waiting, worker_count())}
        while running:
            done, running = wait(running, return_when=FIRST_COMPLETED)
            parts.extend(job.result() for job in done)
            running |= {pool.submit(one, batch) for batch in islice(waiting, len(done))}
        out = np.empty((len(rows), *parts[0][1].shape[1:]), dtype=np.float32)
        for batch, values in parts:
            out[batch] = values
        return out


class OnnxEmbedder(OnnxEncoder):
    """Turns text into unit vectors. Same call shape as SentenceTransformer.encode."""

    # Only here: a reranker is small, and its scores change a little with the texts that share a batch.
    batch_bytes_limit = BATCH_BYTES

    def __init__(self, *args, pooling: str = "cls", dimensions: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if pooling not in {"cls", "mean"}:
            raise ValueError(f"Unknown pooling: {pooling}")
        self.pooling, self.dimensions = pooling, dimensions

    def _finish(self, hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.pooling == "cls":
            vectors = hidden[:, 0]
        else:
            weight = mask[:, :, None].astype(np.float32)
            vectors = (hidden * weight).sum(axis=1) / weight.sum(axis=1)
        if self.dimensions:
            vectors = vectors[:, :self.dimensions]
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def encode(self, texts, *, prompt: str = "", **_) -> np.ndarray:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.empty((0, self.dimensions), dtype=np.float32)
        rows, owner = [], []
        texts = [prompt + text for text in items]
        if isinstance(self.tokenizer, BekkoTokenizer):
            encoded = self.tokenizer.rows(texts)
        else:
            encoded = (coded.ids for coded in self.tokenizer.encode_batch_fast(texts))
        for index, ids in enumerate(encoded):
            if len(ids) <= WINDOW_TOKENS:
                rows.append(ids)
                owner.append(index)
                continue
            # The first and last ids are the model's own start and end marks.
            body, step = ids[1:-1], WINDOW_TOKENS - 2
            for start in range(0, len(body), step):
                rows.append([ids[0], *body[start:start + step], ids[-1]])
                owner.append(index)
        vectors = self._run(rows, None, self._finish)
        if len(rows) != len(items):
            summed = np.zeros((len(items), vectors.shape[1]), dtype=np.float32)
            np.add.at(summed, owner, vectors)
            vectors = summed / np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-12)
        return vectors[0] if single else vectors


def _gelu(x: np.ndarray) -> np.ndarray:
    # erf by Abramowitz and Stegun 7.1.26: numpy has none, and scipy is large.
    z = np.abs(x) / math.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    series = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = np.sign(x) * (1 - series * np.exp(-z * z))
    return x * 0.5 * (1 + erf)


class OnnxReranker(OnnxEncoder):
    """Scores (question, passage) pairs. Same call shape as CrossEncoder.predict.

    ``head_dir`` holds the small layers some models keep outside the ONNX file:
    dense, GELU, layer norm, dense, applied to the first token.
    """

    def __init__(self, *args, head_dir: Path | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # A pair keeps the whole question; only the passage is shortened.
        self.tokenizer.enable_truncation(self.max_tokens, strategy="only_second")
        self.head = None
        if head_dir is not None:
            norm = read_safetensors(head_dir / "3_LayerNorm/model.safetensors")
            last = read_safetensors(head_dir / "4_Dense/model.safetensors")
            self.head = (read_safetensors(head_dir / "2_Dense/model.safetensors")["linear.weight"].T,
                         norm["norm.weight"], norm["norm.bias"], last["linear.weight"].T, last["linear.bias"])

    def _finish(self, hidden: np.ndarray, _mask: np.ndarray) -> np.ndarray:
        if self.head is None:
            return hidden.reshape(len(hidden), -1)[:, 0]
        dense, scale, shift, last, bias = self.head
        x = _gelu(hidden[:, 0] @ dense)
        x = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5) * scale + shift
        return (x @ last + bias)[:, 0]

    def has_room(self, question: str) -> bool:
        """Whether a passage fits beside this question. ``predict`` fails when nothing of the passage is left."""
        try:
            used = len(self.tokenizer.encode(question, "").ids)
        except Exception:  # The question alone is too long. The library has no error of its own for that.
            return False
        return self.max_tokens - used >= _PASSAGE_TOKENS

    def predict(self, pairs: Sequence[tuple[str, str]], **_) -> np.ndarray:
        if not pairs:
            return np.empty(0, dtype=np.float32)
        coded = self.tokenizer.encode_batch_fast([(question, passage) for question, passage in pairs])
        return self._run([c.ids for c in coded], [c.type_ids for c in coded], self._finish)
