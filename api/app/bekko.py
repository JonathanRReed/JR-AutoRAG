"""The pinned Bekko tokenizer, with byte pair merges stored as sorted integer pairs."""

from __future__ import annotations

import json
import re
from array import array
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from functools import lru_cache
from heapq import heappop, heappush
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np


def _rules(source: bytes, start: int, end: int) -> Iterator[list[str]]:
    """Decode blocks of complete pairs instead of keeping all the strings in memory."""
    while start < end:
        # In the pinned file each pair ends on its own line. JSON strings cannot contain raw newlines.
        stop = source.find(b'],\n', start + 256_000, end)
        if stop < 0:
            yield from json.loads(b'[' + source[start:end] + b']')
            break
        yield from json.loads(b'[' + source[start:stop + 1] + b']')
        start = stop + 2


def _read(path: Path):
    source = path.read_bytes()
    # The last array in this tokenizer is the merge list.
    start = source.index(b'[', source.rindex(b'"merges":')) + 1
    end = source.rindex(b']')
    config = json.loads(source[:start] + source[end:])
    vocab = config["model"]["vocab"]
    keys, values = array("Q"), array("Q")
    for rank, (a, b) in enumerate(_rules(source, start, end)):
        keys.append((vocab[a] << 32) | vocab[b])
        values.append((rank << 32) | vocab[a + b])

    # Leave normalization, word boundaries, added tokens and byte fallback to tokenizers.
    added = {token["content"] for token in config["added_tokens"]}
    added.add(config["model"]["unk_token"])
    config["model"]["vocab"] = {s: i for s, i in vocab.items() if len(s) == 1 or s in added or s.startswith("<0x")}
    return config, np.frombuffer(keys, dtype=np.uint64), np.frombuffer(values, dtype=np.uint64)


class BekkoTokenizer:
    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        config, keys, values = _read(path)
        order = np.argsort(keys)
        pairs, rules = memoryview(keys[order]), memoryview(values[order])

        @lru_cache(maxsize=16384)
        def lookup(pair: int) -> int | None:
            pos = bisect_left(pairs, pair)
            return rules[pos] if pos < len(pairs) and pairs[pos] == pair else None

        self._lookup = lookup
        self.base = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        self.base.no_padding()
        self.base.no_truncation()
        self._start, self._end = self.base.encode("").ids
        initials = {token["content"][0] for token in config["added_tokens"]}
        self._special = re.compile("^ |  |[" + re.escape("▁" + "".join(initials)) + "]")

    def _merge(self, row: list[int]) -> Iterator[int]:
        """Join the lowest ranked adjacent pair, breaking ties from the left."""
        following = list(range(1, len(row) + 1))
        previous = list(range(-1, len(row) - 1))
        heap = []

        def consider(i: int) -> None:
            j = following[i]
            if j < len(row):
                pair = row[i] << 32 | row[j]
                rule = self._lookup(pair)
                if rule is not None:
                    heappush(heap, (rule >> 32, i, pair, rule & 0xffffffff))

        for i in range(len(row) - 1):
            consider(i)
        while heap:
            _, i, pair, merged = heappop(heap)
            j = following[i]
            if j == len(row) or (row[i] << 32 | row[j]) != pair:
                continue  # An earlier merge changed one of the neighbors.
            row[i], row[j] = merged, -1
            following[i] = following[j]
            if following[i] < len(row):
                previous[following[i]] = i
            if previous[i] >= 0:
                consider(previous[i])
            consider(i)
        return (v for v in row if v >= 0)

    def rows(self, texts: Sequence[str]) -> Iterator[list[int]]:
        # Reuse ordinary words only within this call. Keep long strings out of the cache.
        def encode_word(word: str) -> tuple[int, ...]:
            return tuple(self._merge(self.base.encode(word or " ", add_special_tokens=False).ids))

        cached = lru_cache(maxsize=4096)(encode_word)
        for text in texts:
            # Bekko prefixes each word with the same space marker. Keep added tokens,
            # literal markers and unusual spacing in the full pipeline.
            if text and not self._special.search(text):
                row = [self._start]
                for word in text.split(" "):
                    row.extend(cached(word) if len(word) <= 64 else encode_word(word))
                row.append(self._end)
                yield row
                continue

            # encode_batch_fast omits word IDs. Only adjacent tokens in the same word may merge.
            coded = self.base.encode(text)
            row = []
            for word, group in groupby(zip(coded.word_ids, coded.ids), itemgetter(0)):
                ids = [i for _, i in group]
                row.extend(ids if word is None or len(ids) == 1 else self._merge(ids))
            yield row
