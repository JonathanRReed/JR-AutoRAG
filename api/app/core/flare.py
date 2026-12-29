"""FLARE: Forward-Looking Active Retrieval during generation.

This module provides confidence-triggered retrieval during text generation:
- Monitor generation confidence in real-time
- Retrieve additional context when confidence drops
- Re-generate with enhanced context
- Seamless integration with streaming generation

Based on: Active Retrieval Augmented Generation
Paper: https://arxiv.org/abs/2305.06983
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .hybrid_retrieval import HybridRetrievalEngine
    from .providers import LLMProvider
from .ollama_context import available
from .providers import OllamaCloudProvider, OllamaProvider, ProviderError
from .telemetry import PUBLIC_PROVIDER_ERROR_MESSAGE
from .uncertainty_monitor import (
    UNCERTAINTY_PATTERNS,
    ConfidenceSignal,
    UncertaintyMonitor,
    compute_evidence_coverage,
    tokenize_evidence_terms,
)

logger = logging.getLogger(__name__)


@dataclass
class FLAREConfig:
    """Configuration for FLARE generation."""

    confidence_threshold: float = 0.3  # Trigger retrieval below this
    max_retrievals: int = 3  # Maximum mid-generation retrievals
    lookahead_tokens: int = 50  # Tokens to generate for lookahead
    retrieval_top_k: int = 3  # Chunks to retrieve per trigger
    min_sentence_length: int = 20  # Minimum chars before considering retrieval


@dataclass
class FLAREStep:
    """A single step in FLARE generation."""

    text: str
    confidence: float
    triggered_retrieval: bool = False
    retrieved_chunks: list[str] = field(default_factory=list)
    confidence_signal: ConfidenceSignal | None = None


@dataclass
class FLAREResult:
    """Result of FLARE generation."""

    answer: str
    steps: list[FLAREStep]
    total_retrievals: int
    total_chunks_used: int


class FLAREGenerator:
    """Forward-Looking Active Retrieval during generation.

    FLARE monitors generation confidence and triggers retrieval
    when the model is uncertain. Key steps:

    1. Generate a sentence
    2. Estimate confidence (via heuristics or logprobs)
    3. If low confidence, use generated text as retrieval query
    4. Inject new context and regenerate sentence
    5. Continue until complete

    This implementation now leverages the shared UncertaintyMonitor so that
    logprob- or entropy-based signals (when available) can be blended with the
    heuristic cues.
    """

    def __init__(
        self,
        config: FLAREConfig | None = None,
        monitor: UncertaintyMonitor | None = None,
    ) -> None:
        self.config = config or FLAREConfig()
        threshold = self.config.confidence_threshold
        self._monitor = monitor or UncertaintyMonitor(threshold=threshold)
        self._uncertainty_re = [re.compile(p, re.IGNORECASE) for p in UNCERTAINTY_PATTERNS]
        # Per-call cancellation events tracked here so concurrent requests do
        # not clear each other's cancellation state, while stop() cancels all
        # active generations.
        self._cancelled: asyncio.Event = asyncio.Event()
        self._active_cancels: set[asyncio.Event] = set()

    def _estimate_confidence(
        self,
        text: str,
        *,
        context_tokens: set[str] | None = None,
    ) -> ConfidenceSignal:
        """Estimate confidence of generated text, grounded in retrieved context tokens."""
        evidence_coverage = (
            compute_evidence_coverage(text, context_tokens)
            if context_tokens is not None
            else None
        )
        return self._monitor.estimate(text, evidence_coverage=evidence_coverage)

    def _is_cancelled(self, cancel_event: asyncio.Event | None = None) -> bool:
        """True when cancellation has been requested for this generation."""
        if cancel_event is not None:
            return cancel_event.is_set()
        return self._cancelled.is_set()

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _extract_retrieval_query(self, sentence: str, original_query: str) -> str:
        """Extract a query from the generated sentence for retrieval.

        Combines the uncertain statement with the original query
        to find relevant context.
        """
        clean = sentence
        for p in self._uncertainty_re:
            clean = p.sub('', clean)

        key_terms = re.findall(r'\b[A-Za-z]{4,}\b', clean)

        if key_terms:
            combined = f"{original_query} {' '.join(key_terms[:5])}"
            return combined

        return original_query

    async def generate_with_flare(
        self,
        query: str,
        initial_context: str,
        provider: LLMProvider,
        retriever: HybridRetrievalEngine,
        document_ids: list[str] | None = None,
        system_prompt: str | None = None,
        answer_instruction: str | None = None,
        continue_instruction: str | None = None,
        result_filter: Callable[[list], list] | None = None,
        context_formatter: Callable[..., str | tuple[str, list[str]]] | None = None,
        on_token: Callable[[str], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> FLAREResult:
        """Generate answer with active retrieval on uncertainty.

        Args:
            query: User's question
            initial_context: Initial retrieved context
            provider: LLM provider for generation
            retriever: Retrieval engine for active retrieval
            document_ids: Optional document filter
            on_token: Optional streaming callback invoked sentence-by-sentence
            cancel_event: Optional per-call cancellation event

        Returns:
            FLAREResult with complete answer and step details
        """
        steps: list[FLAREStep] = []
        current_context = initial_context
        retrieval_count = 0
        all_chunk_ids: set[str] = set()
        local_cancel = cancel_event if cancel_event is not None else asyncio.Event()
        self._active_cancels.add(local_cancel)

        try:
            system_prompt = system_prompt or """You are a FLARE-Enhanced RAG Assistant with active retrieval capabilities.

## YOUR ROLE
You generate answers with confidence awareness. When you're uncertain, you signal it clearly so the system can retrieve more context.

## GENERATION RULES
1. Use ONLY the provided context - never invent facts
2. Include citations [1], [2] for every factual claim
3. If uncertain about a claim, use hedging language: "Based on available sources..." or "The context suggests..."
4. Structure your answer clearly with the most confident information first

## UNCERTAINTY SIGNALS
When you're not confident about something:
- Use phrases like "may", "might", "could", "appears to"
- State what information would help: "Additional context about X would clarify..."
- Never guess - if you don't know, say so

## OUTPUT
Generate accurate, well-cited answers. Signal uncertainty clearly so the system can help."""

            answer_instruction = answer_instruction or (
                "Answer using ONLY the provided context. Include [1], [2] citations for every fact. "
                "If uncertain, use hedging language so the system can retrieve more context."
            )
            continue_instruction = continue_instruction or (
                "Continue with the next sentence. Include citations. Signal uncertainty with hedging words if needed."
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{current_context}\n\nQuestion: {query}\n\n"
                        f"{answer_instruction}"
                    ),
                },
            ]

            try:
                full_response = await provider.chat(messages)
            except Exception as exc:
                logger.warning("FLARE generation failed: %s", type(exc).__name__)
                raise ProviderError(PUBLIC_PROVIDER_ERROR_MESSAGE) from exc

            sentences = self._split_sentences(full_response)
            context_tokens = tokenize_evidence_terms(current_context)

            final_answer_parts: list[str] = []

            for _i, sentence in enumerate(sentences):
                if self._is_cancelled(local_cancel):
                    break
                signal = self._estimate_confidence(sentence, context_tokens=context_tokens)
                confidence_value = signal.aggregate
                step = FLAREStep(
                    text=sentence,
                    confidence=confidence_value,
                    confidence_signal=signal,
                )

                if (
                    self._monitor.should_trigger(signal) and
                    retrieval_count < self.config.max_retrievals and
                    len(sentence) >= self.config.min_sentence_length
                ):

                    retrieval_query = self._extract_retrieval_query(sentence, query)

                    try:
                        results = await retriever.query(
                            retrieval_query,
                            top_k=self.config.retrieval_top_k,
                            document_ids=document_ids,
                        )
                        if result_filter is not None:
                            # Source screening: withheld documents never join the context.
                            results = result_filter(list(results or []))

                        if results:
                            retrieval_count += 1

                            def continuation(extra: str) -> list[dict]:
                                return [
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": (
                                        f"Context:\n{current_context}\n\n{extra}\n\n"
                                        f"Question: {query}\n\n"
                                        f"Continue the answer after: {' '.join(final_answer_parts)}\n"
                                        f"{continue_instruction}"
                                    )},
                                ]

                            # Add new context, framed like the main context when
                            # the caller supplies a formatter.
                            retrieved = [r.chunk_id for r in results]
                            if context_formatter is not None:
                                if isinstance(provider, OllamaProvider) and not isinstance(provider, OllamaCloudProvider):
                                    window = await provider.context_window()
                                    room = available(window.tokens, continuation("")) - 1
                                    new_context, retrieved = context_formatter(list(results), room=room)
                                else:
                                    new_context = context_formatter(list(results))
                            else:
                                new_context = "\n\n".join([
                                    f"[Additional Context {j+1}]: {r.chunk_text[:500]}"
                                    for j, r in enumerate(results)
                                ])

                            if new_context:
                                regen_messages = continuation(new_context)
                                step.triggered_retrieval = True
                                step.retrieved_chunks = retrieved
                                all_chunk_ids.update(step.retrieved_chunks)

                                updated_context_tokens = context_tokens | tokenize_evidence_terms(new_context)

                                try:
                                    regenerated = await provider.chat(regen_messages)
                                    regen_sentences = self._split_sentences(regenerated)
                                    if regen_sentences:
                                        sentence = regen_sentences[0]
                                        signal = self._estimate_confidence(
                                            sentence, context_tokens=updated_context_tokens
                                        )
                                        step.text = sentence
                                        step.confidence = signal.aggregate
                                        step.confidence_signal = signal
                                except Exception:
                                    pass  # Keep original sentence

                                current_context = f"{current_context}\n\n{new_context}"
                                context_tokens = updated_context_tokens

                    except Exception:
                        pass  # Continue with original sentence

                if self._is_cancelled(local_cancel):
                    break

                steps.append(step)
                if on_token is not None and sentence:
                    prefix = " " if final_answer_parts else ""
                    on_token(f"{prefix}{sentence}")
                final_answer_parts.append(sentence)

            final_answer = " ".join(final_answer_parts)

            return FLAREResult(
                answer=final_answer,
                steps=steps,
                total_retrievals=retrieval_count,
                total_chunks_used=len(all_chunk_ids),
            )
        finally:
            self._active_cancels.discard(local_cancel)

    async def generate_streaming_with_flare(
        self,
        query: str,
        initial_context: str,
        provider: LLMProvider,
        retriever: HybridRetrievalEngine,
        document_ids: list[str] | None = None,
        on_token: Any = None,
        system_prompt: str | None = None,
        answer_instruction: str | None = None,
        continue_instruction: str | None = None,
        result_filter: Callable[[list], list] | None = None,
        context_formatter: Callable[..., str | tuple[str, list[str]]] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> FLAREResult:
        """Generate with FLARE and sentence-by-sentence streaming output."""
        return await self.generate_with_flare(
            query,
            initial_context,
            provider,
            retriever,
            document_ids,
            system_prompt=system_prompt,
            answer_instruction=answer_instruction,
            continue_instruction=continue_instruction,
            result_filter=result_filter,
            context_formatter=context_formatter,
            on_token=on_token,
            cancel_event=cancel_event,
        )

    async def stop(self) -> None:
        """Request cancellation of all active FLARE generations."""
        self._cancelled.set()
        for event in list(self._active_cancels):
            event.set()


__all__ = [
    "FLAREConfig",
    "FLAREStep",
    "FLAREResult",
    "FLAREGenerator",
]
