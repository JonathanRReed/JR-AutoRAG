"""Size local Ollama once per model and fit evidence inside that window."""

from __future__ import annotations

import os
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..schemas.config import StageBudgetDefaults

# The largest preset allows 16K tokens of passage bodies alone. Leave room for
# labels, the 10,000-character question, history, instructions and the answer.
# At 32K, a Llama 3.1 8B f16 KV cache already takes 4 GiB per sequence.
AUTO_WINDOW = 32768
DEFAULT_REPLY = StageBudgetDefaults().answer_token_budget


@dataclass
class ContextTrace:
    reply_budget: int
    events: list[dict] = field(default_factory=list)


context_trace: ContextVar[ContextTrace | None] = ContextVar("ollama_context", default=None)


def _positive(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,9}", value.strip()):
        return int(value) or None
    return None


async def model_window(client: httpx.AsyncClient, url: str, model: str, headers=None) -> int:
    """Match Ollama's precedence: model parameters override the server default."""
    try:
        response = await client.post(f"{url}/api/show", json={"model": model}, headers=headers, timeout=2)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    info = data.get("model_info")
    limit = None
    if isinstance(info, dict):
        arch = info.get("general.architecture")
        limit = _positive(info.get(f"{arch}.context_length"))
        if not limit:
            limit = next((_positive(v) for k, v in info.items()
                          if re.fullmatch(r"[^.]+\.context_length", k) and _positive(v)), None)
    setting = _positive(os.getenv("OLLAMA_CONTEXT_LENGTH"))
    for key, prefix in (("parameters", ""), ("modelfile", r"PARAMETER[ \t]+")):
        match = re.search(rf"(?im)^[ \t]*{prefix}num_ctx[ \t]+(\d+)\b", str(data.get(key, "")))
        if match and (value := _positive(match[1])):
            setting = value
            break
    requested = setting or AUTO_WINDOW
    return min(requested, limit) if limit else requested


def estimate(text: str) -> int:
    # Allow more than the compressor's four English characters per token,
    # particularly for tables, punctuation and multi-byte scripts.
    plain = len(re.sub("[^a-zA-Z ]", "", text))
    return (plain + 2) // 3 + len(text.encode("utf-8")) - plain


def fit_messages(messages: list[dict], window: int, predict: int | None) -> list[dict]:
    """Only shorten source bodies in the last turn, never the question or history."""
    trace = context_trace.get()
    reserve = _positive(predict) or min(window // 4, trace.reply_budget if trace else DEFAULT_REPLY)
    budget = window - reserve - 128 - 12 * len(messages)
    used = sum(estimate(str(message.get("content", ""))) for message in messages)
    if used <= budget:
        return messages
    event = {"num_ctx": window, "estimated_prompt_tokens": used, "reply_tokens_reserved": reserve}
    if trace:
        trace.events.append(event)

    # Only the app's system rule identifies the random delimiter. A label in
    # history or in a question cannot authorize a cut.
    system = messages[0].get("content") if messages and messages[0].get("role") == "system" else ""
    rule = re.search(r"<<<(EVIDENCE-[a-f0-9]{16}) BEGIN>>> and <<<\1 END>>>", str(system))
    if rule and messages[-1].get("role") == "user":
        boundary = rule[1]
        text = messages[-1]["content"]
        body = re.compile(rf"(<<<{boundary} SOURCE [^\n]+>>>\n)(.*?)(?=\n<<<{boundary} (?:SOURCE |END>>>))", re.S)
        matches = list(body.finditer(text))
        if matches:
            remaining = budget - used + estimate(text)
            # Give every source a share. Keep labels and the closing boundary
            # intact even for multiple blocks from follow-up retrievals.
            low, high = 1, max(len(m[2]) for m in matches)
            best = None
            while low <= high:
                size = (low + high) // 2
                candidate = body.sub(lambda m: m[1] + (m[2][:size] + "..." if len(m[2]) > size else m[2]), text)
                if estimate(candidate) <= remaining:
                    best = candidate
                    low = size + 1
                else:
                    high = size - 1
            if best is not None:
                event["passage_chars_removed"] = len(text) - len(best)
                return [*messages[:-1], {**messages[-1], "content": best}]
    event["prompt_too_long"] = True
    raise ValueError("The prompt cannot fit in the Ollama context window even with shorter passages.")
