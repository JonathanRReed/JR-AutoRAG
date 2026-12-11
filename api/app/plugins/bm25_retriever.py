"""Example BM25 retriever plugin.

This demonstrates how to create a new retriever plugin in ~30 minutes.
Use this as a template for your own retrievers.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any

from . import (
    Chunk,
    Plugin,
    PluginInfo,
    PluginType,
    RetrievalResult,
    RetrieverPlugin,
)


class BM25RetrieverPlugin(RetrieverPlugin):
    """Simple BM25 (Best Matching 25) retriever.

    This is a keyword-based retriever that uses term frequency and
    inverse document frequency for scoring.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Initialize BM25 retriever.

        Args:
            k1: Term frequency saturation parameter
            b: Length normalization parameter
        """
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tokenized: list[list[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._doc_freqs: dict[str, int] = {}
        self._avg_len: float = 0.0

    @property
    def info(self) -> PluginInfo:
        return PluginInfo(
            name="bm25",
            plugin_type=PluginType.RETRIEVER,
            version="1.0.0",
            description="BM25 keyword-based retriever",
            author="JR AutoRAG",
            config_schema={
                "k1": {"type": "number", "default": 1.5},
                "b": {"type": "number", "default": 0.75},
            },
        )

    def configure(self, config: dict[str, Any]) -> None:
        """Update configuration."""
        if "k1" in config:
            self.k1 = float(config["k1"])
        if "b" in config:
            self.b = float(config["b"])

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization: lowercase and split on non-alphanumeric."""
        return re.findall(r'\w+', text.lower())

    def index(self, chunks: list[Chunk]) -> None:
        """Index chunks for BM25 retrieval."""
        self._chunks = chunks
        self._tokenized = [self._tokenize(c.text) for c in chunks]
        self._term_freqs = [Counter(tokens) for tokens in self._tokenized]
        self._doc_lens = [len(tokens) for tokens in self._tokenized]

        self._doc_freqs = {}
        for tf in self._term_freqs:
            for token in tf:
                self._doc_freqs[token] = self._doc_freqs.get(token, 0) + 1

        if self._doc_lens:
            self._avg_len = sum(self._doc_lens) / len(self._doc_lens)
        else:
            self._avg_len = 0.0

    def clear_index(self) -> None:
        """Clear the index."""
        self._chunks = []
        self._tokenized = []
        self._term_freqs = []
        self._doc_lens = []
        self._doc_freqs = {}
        self._avg_len = 0.0

    def retrieve(self, query: str, k: int = 10) -> list[RetrievalResult]:
        """Retrieve documents using BM25 scoring."""
        if not self._chunks or self._avg_len <= 0:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        n = len(self._chunks)

        # Precompute IDF per query token once.
        query_idfs: list[tuple[str, float]] = []
        for token in query_tokens:
            df = self._doc_freqs.get(token)
            if df is None:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            query_idfs.append((token, idf))

        if not query_idfs:
            return []

        scores: list[tuple[int, float]] = []
        k1_plus_1 = self.k1 + 1.0
        k1_one_minus_b = self.k1 * (1.0 - self.b)
        k1_b_over_avg = self.k1 * self.b / self._avg_len

        for idx, tf in enumerate(self._term_freqs):
            doc_len = self._doc_lens[idx]
            score = 0.0
            for token, idf in query_idfs:
                freq = tf.get(token, 0)
                if freq > 0:
                    tf_norm = (freq * k1_plus_1) / (
                        freq + k1_one_minus_b + k1_b_over_avg * doc_len
                    )
                    score += idf * tf_norm

            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores[:k]:
            chunk = self._chunks[idx]
            results.append(RetrievalResult(
                chunk_id=chunk.id,
                text=chunk.text,
                score=score,
                metadata=chunk.metadata,
            ))

        return results

    @property
    def requires_embeddings(self) -> bool:
        """BM25 doesn't need embeddings."""
        return False


def create_plugin() -> Plugin:
    """Factory function for auto-discovery."""
    return BM25RetrieverPlugin()
