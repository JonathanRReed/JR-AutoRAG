"""Semantic chunking strategies for document processing.

Provides multiple chunking algorithms from simple fixed-size to
intelligent semantic-boundary detection using embeddings.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import chain, islice
from typing import TYPE_CHECKING

from .model_inputs import check_view

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""
    FIXED = "fixed"           # Paragraph-based (original behavior)
    SEMANTIC = "semantic"     # Sentence-transformer boundary detection
    RECURSIVE = "recursive"   # Recursive character splitting
    LATE = "late"             # Non-overlapping windows; token-level late pooling is not yet wired


@dataclass
class Chunk:
    """A document chunk with metadata."""
    text: str
    index: int
    start_char: int
    end_char: int
    metadata: dict[str, str] | None = None


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim boundary whitespace without changing coordinates in the source."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


# Places are found one at a time, never as a whole list: a text can have millions of sentences of two letters.
def _segment_spans(text: str, separator: str) -> Iterator[tuple[int, int]]:
    """Locate segments directly; searching reconstructed text loses repeats/CRLF."""
    start = 0
    for match in re.finditer(separator, text):
        left, right = _trim_span(text, start, match.start())
        if left < right:
            yield left, right
        start = match.end()
    left, right = _trim_span(text, start, len(text))
    if left < right:
        yield left, right


def _chunks_from_spans(
    text: str, spans: Iterable[tuple[int, int]], metadata: dict[str, str] | None = None
) -> list[Chunk]:
    chunks = []
    for start, end in spans:
        start, end = _trim_span(text, start, end)
        if start < end:
            # Trimming an overlap window that ends in whitespace can leave
            # only text already covered by its predecessor. Keep useful
            # overlap, but do not index a wholly contained duplicate.
            if chunks and chunks[-1].start_char <= start and end <= chunks[-1].end_char:
                continue
            chunks.append(Chunk(
                text=text[start:end], index=len(chunks), start_char=start,
                end_char=end, metadata=dict(metadata) if metadata else None,
            ))
    return chunks or [Chunk(text="", index=0, start_char=0, end_char=0)]


# A full stop and a space, or a full stop of Chinese and Japanese, which has no space after it.
_SENTENCE_END = re.compile(r"[.!?\u061f\u06d4\u0964\u0965](?P<space>\s+)(?=[\u00bf\u00a1]?(?P<letter>[^\W\d_]))|[\u3002\uff01\uff1f]+[\u300d\u300f\uff09\u3011\u201d\u2019]*(?P<none>\s*)(?=\S)")


def _sentence_spans(text: str) -> Iterator[tuple[int, int]]:
    """The sentences. After a full stop and a space the next letter must be a capital, or of an alphabet without capitals."""
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if match["space"] and match["letter"].islower():
            continue
        left, right = _trim_span(text, start, match.start("space") if match["space"] else match.start("none"))
        if left < right:
            yield left, right
        start = match.end()
    left, right = _trim_span(text, start, len(text))
    if left < right:
        yield left, right


# A text with more sentences than this is cut by length, not by topic. A book of 3,000 pages has about 60,000.
_MOST_SENTENCES = 200_000

# No sentence or paragraph gets over this many passage lengths. Shorter ones stay whole: on contracts, whose sentences are
# long, cutting them smaller finds less.
_LONGEST = 4


def split_long(text: str, spans: Iterable[tuple[int, int]], target: int) -> Iterator[tuple[int, int]]:
    """The spans, with every very long one cut between paragraphs, lines or words.

    A list, a form or a text without spaces is one "sentence", and a search model refuses it or reads only its beginning.
    """
    target = max(target, 200)  # Very small passages must not cut through words.
    splitter = RecursiveChunker(_LONGEST * target, 0)
    for start, end in spans:
        if end - start > _LONGEST * target:
            yield from splitter._split_spans(text, start, end, splitter._separators)
        else:
            yield start, end


class FixedChunker:
    """Paragraph-based chunking with exact source spans (backward compatible)."""

    def __init__(self, target_size: int = 800, overlap: int = 0) -> None:
        if target_size <= 0:
            raise ValueError("target_size must be positive")
        self._target_size = target_size
        self._overlap = overlap

    def chunk(self, text: str) -> list[Chunk]:
        paragraphs = split_long(text, _segment_spans(text, r"\r?\n[ \t]*\r?\n|\r[ \t]*\r|\f"), self._target_size)
        spans = []
        current: tuple[int, int] | None = None
        for start, end in paragraphs:
            if current is not None and end - current[0] > self._target_size:
                spans.append(current)
                current = None
            current = (current[0] if current else start, end)
        if current is not None:
            spans.append(current)
        return _chunks_from_spans(text, spans)


class SemanticChunker:
    """Split documents at semantic boundaries using embedding similarity.

    Uses sentence embeddings to detect topic shifts, creating chunks
    that are semantically coherent rather than arbitrarily split.
    """

    def __init__(
        self,
        embedder: SentenceTransformer | None = None,
        target_size: int = 400,
        min_size: int = 100,
        overlap_sentences: int = 1,
        similarity_threshold: float = 0.5,
    ) -> None:
        if target_size <= 0:
            raise ValueError("target_size must be positive")
        self._embedder = embedder
        self._target_size = target_size
        self._min_size = min_size
        self._overlap_sentences = overlap_sentences
        self._similarity_threshold = similarity_threshold

    def _find_semantic_boundaries(self, sentences: list[str]) -> list[int]:
        """Find indices where semantic shifts occur."""
        import numpy as np  # Only needed here, and slow to load.

        from ..embedding_profiles import fits

        if (
            not self._embedder
            or len(sentences) < 3
            or not all(fits(self._embedder, sentence) for sentence in sentences)
        ):
            return []

        check_view()
        try:
            embeddings = np.asarray(
                self._embedder.encode(sentences, convert_to_numpy=True),
                dtype=np.float32,
            )
        except Exception as error:  # noqa: BLE001 - too little memory, for example
            print(f"Warning: The search model failed, so passages are cut by length only: {error}")
            self._embedder = None
            return []
        norms = np.linalg.norm(embeddings, axis=1)

        boundaries: list[int] = []
        for i in range(1, len(embeddings)):
            denom = float(norms[i - 1] * norms[i])
            if not np.isfinite(denom) or denom <= 0.0:
                sim = 0.0
            else:
                sim = float(np.dot(embeddings[i - 1], embeddings[i]) / denom)
                if not np.isfinite(sim):
                    sim = 0.0
            # Low similarity indicates a topic shift
            if sim < self._similarity_threshold:
                boundaries.append(i)

        return boundaries

    def chunk(self, text: str) -> list[Chunk]:
        sentence_spans: Iterable[tuple[int, int]] = split_long(text, _sentence_spans(text), self._target_size)
        boundaries: set[int] = set()
        if self._embedder and getattr(self._embedder, "supports_semantic_chunking", True) is not False:
            first = list(islice(sentence_spans, _MOST_SENTENCES + 1))
            if len(first) <= _MOST_SENTENCES:
                boundaries.update(self._find_semantic_boundaries([text[start:end] for start, end in first]))
            sentence_spans = chain(first, sentence_spans)
        spans = []
        current: list[tuple[int, int]] = []
        for i, sentence_span in enumerate(sentence_spans):
            current_size = current[-1][1] - current[0][0] if current else 0
            would_exceed = bool(current and sentence_span[1] - current[0][0] > self._target_size)
            if current and (i in boundaries or would_exceed) and current_size >= self._min_size:
                spans.append((current[0][0], current[-1][1]))
                current = current[-self._overlap_sentences:] if self._overlap_sentences > 0 else []
            current.append(sentence_span)
        if current:
            spans.append((current[0][0], current[-1][1]))
        return _chunks_from_spans(text, spans)


class RecursiveChunker:
    """Recursive character splitting with hierarchy of separators.

    Tries to split on paragraph breaks first, then sentences,
    then words, ensuring chunks stay within size limits.
    """

    def __init__(
        self,
        target_size: int = 500,
        overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        if target_size <= 0:
            raise ValueError("target_size must be positive")
        if overlap < 0 or overlap >= target_size:
            raise ValueError("overlap must be nonnegative and smaller than target_size")
        self._target_size = target_size
        self._overlap = overlap
        self._separators = separators or ["\n\n", "\n", ". ", "\u3002", " ", ""]

    def _split_spans(
        self, text: str, start: int, end: int, separators: list[str]
    ) -> Iterator[tuple[int, int]]:
        start, end = _trim_span(text, start, end)
        if start >= end:
            return
        if end - start <= self._target_size:
            yield start, end
            return
        if not separators or not separators[0]:
            for left in range(start, end, self._target_size - self._overlap):
                right = min(left + self._target_size, end)
                yield left, right
                if right == end:
                    return

        separator, remaining = separators[0], separators[1:]
        if text.find(separator, start, end) < 0:
            yield from self._split_spans(text, start, end, remaining)
            return
        current: tuple[int, int] | None = None
        cursor = start
        while cursor < end:
            found = text.find(separator, cursor, end)
            boundary = found + len(separator) if found >= 0 else end
            left, right = _trim_span(text, cursor, boundary)
            cursor = boundary
            if left >= right:
                continue
            if current is not None and right - current[0] > self._target_size:
                yield current
                current = None
            if right - left > self._target_size:
                yield from self._split_spans(text, left, right, remaining)
            else:
                current = (current[0] if current else left, right)
        if current is not None:
            yield current

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Compatibility helper; the main path retains source coordinates."""
        return [text[start:end] for start, end in self._split_spans(text, 0, len(text), separators)]

    def chunk(self, text: str) -> list[Chunk]:
        spans = self._split_spans(text, 0, len(text), self._separators)
        return _chunks_from_spans(text, spans)


class LateChunker(RecursiveChunker):
    """Non-overlapping source windows for a future late-pooling embedder.

    This implements the splitting stage only. The current retrieval engine
    embeds windows independently; it does not perform contextual token pooling
    from the full document required by arXiv 2409.04701.
    """

    def __init__(
        self, target_size: int = 500, overlap: int = 0,
        separators: list[str] | None = None,
    ) -> None:
        super().__init__(target_size=target_size, overlap=0, separators=separators)

    def chunk(self, text: str) -> list[Chunk]:
        spans = self._split_spans(text, 0, len(text), self._separators)
        return _chunks_from_spans(text, spans, metadata={"late_chunking": "true"})


def get_chunker(
    strategy: ChunkingStrategy | str = ChunkingStrategy.FIXED,
    embedder: SentenceTransformer | None = None,
    target_size: int = 400,
    overlap: int = 50,
    **kwargs,
) -> FixedChunker | SemanticChunker | RecursiveChunker | LateChunker:
    """Factory function to get a chunker based on strategy.

    Args:
        strategy: Chunking strategy to use
        embedder: Optional sentence transformer for semantic chunking
        target_size: Target chunk size in characters
        overlap: Overlap between chunks (interpretation varies by strategy)
        **kwargs: Additional strategy-specific parameters
    """
    strategy = ChunkingStrategy(strategy) if isinstance(strategy, str) else strategy

    if strategy == ChunkingStrategy.SEMANTIC:
        # SemanticChunker uses overlap_sentences (number of sentences)
        overlap_sentences = max(1, overlap // 50)  # Rough heuristic
        return SemanticChunker(
            embedder=embedder,
            target_size=target_size,
            overlap_sentences=overlap_sentences,
            **{k: v for k, v in kwargs.items() if k in ('min_size', 'similarity_threshold')}
        )
    elif strategy == ChunkingStrategy.RECURSIVE:
        return RecursiveChunker(target_size=target_size, overlap=overlap)
    elif strategy == ChunkingStrategy.LATE:
        # Late windows are non-overlapping; the embedder currently encodes each independently
        return LateChunker(target_size=target_size, overlap=0)
    else:
        return FixedChunker(target_size=target_size, overlap=overlap)
