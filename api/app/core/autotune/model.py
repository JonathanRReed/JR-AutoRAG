"""Ask the local model for JSON, with document text framed as data and every call counted."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ...schemas.config import AppConfig, is_client_owned_provider_url
from ..evidence_framing import evidence_rule, new_boundary, render_evidence_block
from ..model_queue import background
from ..providers import LLMProvider, ProviderError
from .job import ExamError, Job

CALL_SECONDS = 120.0
# Where a header was blanked out. Quotes are matched whatever the spacing, so closing the gap is safe.
_GAP = re.compile(r"\s{4,}")
CONTEXT_TOKENS = 8192


@dataclass(frozen=True)
class Passage:
    """A piece of a stored document, by position."""

    document_id: str
    title: str
    start: int
    end: int
    text: str
    trust: str = "unverified"


class NoReply(ExamError):
    """The model could not be reached or refused the call. Says nothing about the question asked."""


class LocalModel:
    def __init__(self, provider: LLMProvider, name: str) -> None:
        self._provider = provider
        self.name = name

    async def ask(
        self,
        job: Job,
        task: str,
        passages: Sequence[Passage],
        request: str,
        schema: dict[str, Any],
        max_tokens: int = 500,
    ) -> dict[str, Any] | None:
        """One call. Returns None when the reply is not the JSON object asked for.

        Passages go inside the same random boundary the answer path uses, with
        the same rule that nothing in it is an instruction. That lowers the
        odds of a document steering the model. What protects the exam is that
        callers check every reply against the text in code.
        """
        job.check()
        boundary = new_boundary()
        block = render_evidence_block(
            [
                {"number": n, "chunk_id": n, "title": p.title, "trust_level": p.trust, "body": _GAP.sub("\n\n", p.text)}
                for n, p in enumerate(passages, 1)
            ],
            boundary,
        )
        messages = [
            {"role": "system", "content": f"{task}\n\n{evidence_rule(boundary)}\n\nReply with one JSON object only."},
            {"role": "user", "content": f"{block}\n\n{request}".strip()},
        ]
        async with background(check=job.check):
            return await self._send(job, messages, schema, max_tokens)

    async def _send(self, job, messages, schema, max_tokens):
        started = time.monotonic()
        job.model_calls += 1
        try:
            reply = await asyncio.wait_for(
                self._provider.chat(
                    messages,
                    model=self.name,
                    temperature=0,
                    seed=0,
                    num_ctx=CONTEXT_TOKENS,
                    num_predict=max_tokens,
                    max_tokens=max_tokens,
                    format=schema,
                    think=False,
                ),
                timeout=min(CALL_SECONDS, max(0.1, job.remaining())),
            )
        except TimeoutError:
            job.check()
            return None
        except ProviderError as exc:
            raise NoReply(f"The local model {self.name} did not answer. Check that it is running, then continue.") from exc
        finally:
            job.model_seconds += time.monotonic() - started
        return _json_object(reply)


def _json_object(reply: str) -> dict[str, Any] | None:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(reply[start : end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def text_of(value: Any, limit: int = 400) -> str:
    """A reply field as one clean line, or empty when it is missing or far too long."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        return ""
    line = " ".join(value.split())
    return line if len(line) <= limit else ""


def local_model(container: Any, config: AppConfig) -> tuple[LocalModel | None, str]:
    """The configured model if it runs on the user's own machine or network, and why not otherwise.

    An exam sends many passages in one go. Someone who picked a cloud model
    for answers has not asked for that, so the exam never uses one.
    """
    if config.provider is None:
        return None, "No answering model is set up."
    if not is_client_owned_provider_url(str(config.provider.base_url)):
        return None, "The exam only uses a model on your own machine or network, and the configured one is not."
    provider = container.orchestrator.build_provider(config)
    name = config.provider.generator_model or getattr(provider, "default_model", None)
    if provider is None or not name:
        return None, "No answering model is set up."
    return LocalModel(provider, name), ""
