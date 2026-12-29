"""One local Ollama context window per server and model."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..schemas.config import StageBudgetDefaults, is_local_provider_url
from .words import sentence_parts

AUTO_WINDOW = 32768
DEFAULT_REPLY = StageBudgetDefaults().answer_token_budget


@dataclass(frozen=True)
class Window:
    tokens: int
    limit: str


Key = tuple[str, str]
_windows: dict[Key, Window] = {}


@dataclass
class ContextTrace:
    reply_budget: int
    events: list[dict] = field(default_factory=list)
    windows: dict[Key, Window] = field(default_factory=dict)


context_trace: ContextVar[ContextTrace | None] = ContextVar("ollama_context", default=None)


def _positive(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,9}", value.strip()):
        return int(value) or None
    return None


def total_memory() -> int | None:
    try:
        if sys.platform == "darwin":
            return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=1))
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError, subprocess.SubprocessError):
        return None


def _architecture(data: dict) -> tuple[str, dict]:
    info = data.get("model_info")
    if not isinstance(info, dict):
        return "", {}
    arch = info.get("general.architecture") or next(
        (k.split(".")[0] for k in info if re.fullmatch(r"[^.]+\.context_length", k)), "")
    return arch, info


def _cache_bytes(data: dict) -> int | None:
    arch, info = _architecture(data)

    def number(key: str) -> int:
        return _positive(info.get(f"{arch}.{key}")) or 0

    layers = number("block_count")
    heads = number("attention.head_count_kv")
    total_heads = number("attention.head_count")
    width = number("embedding_length") // total_heads if total_heads else 0
    key = number("attention.key_length") or width
    value = number("attention.value_length") or width
    return 2 * layers * heads * (key + value) if layers and heads and key and value else None


def choose_window(data: dict, memory: int | None) -> Window:
    arch, info = _architecture(data)
    limit = _positive(info.get(f"{arch}.context_length"))
    for key, prefix in (("parameters", ""), ("modelfile", r"PARAMETER[ \t]+")):
        match = re.search(rf"(?im)^[ \t]*{prefix}num_ctx[ \t]+(\d+)\b", str(data.get(key, "")))
        if match and (value := _positive(match[1])):
            return Window(value, "modelfile")
    if setting := _positive(os.getenv("OLLAMA_CONTEXT_LENGTH")):
        return Window(setting, "environment")
    size, cost = _positive(data.get("size")), _cache_bytes(data)
    choice = Window(16384, "unknown_memory")
    if memory and size and cost:
        # Reserve 6 GiB for the OS, embedder and reranker. Charge the model file
        # plus FP16 keys and values for every layer, in steps of 8192 tokens.
        fits = max(8192, (memory - (6 << 30) - size) // cost // 8192 * 8192)
        choice = Window(AUTO_WINDOW, "app") if fits >= AUTO_WINDOW else Window(fits, "memory")
    return Window(limit, "model") if limit and limit <= choice.tokens else choice


def _lookup(url: str, model: str) -> tuple[Key, Window | None]:
    key = (url.rstrip("/"), model.removesuffix(":latest"))
    trace = context_trace.get()
    choice = _windows.get(key)
    if trace:
        if choice:
            trace.windows.setdefault(key, choice)
        choice = trace.windows.get(key)
    return key, choice


def _decide(key: Key, data: dict, memory: int | None, tags: dict | None) -> Window:
    if tags is not None:
        rows = tags.get("models")
        if isinstance(rows, list):
            data["size"] = next((row.get("size") for row in rows if isinstance(row, dict)
                                 and str(row.get("name") or row.get("model")).removesuffix(":latest") == key[1]), None)
    choice = choose_window(data, memory)
    # Pin failures only for this answer. A later question can retry the lookup.
    valid = _architecture(data)[1] or choice.limit == "modelfile"
    if valid and (tags is None or _positive(data.get("size"))):
        choice = _windows.setdefault(key, choice)
    trace = context_trace.get()
    return trace.windows.setdefault(key, choice) if trace else choice


def _json(response: httpx.Response) -> dict:
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def _memory(url: str, data: dict) -> int | None:
    if not is_local_provider_url(url) or not _cache_bytes(data):
        return None
    if choose_window(data, None).limit in {"environment", "modelfile"}:
        return None
    return total_memory()


async def model_window(client: httpx.AsyncClient, url: str, model: str, headers=None) -> Window:
    key, choice = _lookup(url, model)
    if choice:
        return choice
    try:
        data = _json(await client.post(f"{key[0]}/api/show", json={"model": model}, headers=headers, timeout=2))
    except (httpx.HTTPError, ValueError):
        data = {}
    memory = _memory(url, data)
    tags = None
    if memory and not _positive(data.get("size")):
        try:
            tags = _json(await client.get(f"{key[0]}/api/tags", headers=headers, timeout=2))
        except (httpx.HTTPError, ValueError):
            tags = {}
    return _decide(key, data, memory, tags)


def vision_window(client: httpx.Client, url: str, model: str, timeout: float) -> Window:
    key, choice = _lookup(url, model)
    if choice:
        return choice
    try:
        data = _json(client.post(f"{key[0]}/api/show", json={"model": model}, timeout=min(2, timeout)))
    except (httpx.HTTPError, ValueError):
        data = {}
    memory = _memory(url, data)
    tags = None
    if memory and not _positive(data.get("size")):
        try:
            tags = _json(client.get(f"{key[0]}/api/tags", timeout=min(2, timeout)))
        except (httpx.HTTPError, ValueError):
            tags = {}
    return _decide(key, data, memory, tags)


def estimate(text: str) -> int:
    plain = len(re.sub("[^a-zA-Z ]", "", text))
    return (plain + 2) // 3 + len(text.encode("utf-8")) - plain


def available(window: int, messages: list[dict], predict: int | None = None) -> int:
    trace = context_trace.get()
    reserve = _positive(predict) or min(window // 4, trace.reply_budget if trace else DEFAULT_REPLY)
    used = sum(estimate(str(message.get("content", ""))) for message in messages)
    return window - reserve - 128 - 12 * len(messages) - used


def sources(text: str, boundary: str) -> list[re.Match[str]]:
    tag = re.escape(boundary)
    pattern = rf"<<<{tag} SOURCE \[(\d+)\] [^\n]+>>>\n(.*?)(?=\n<<<{tag} (?:SOURCE |END>>>))"
    return list(re.finditer(pattern, text, re.S))


def fit_block(block: str, boundary: str, room: int) -> str:
    """Keep the longest prefix of complete sources. Shorten only a lone oversized source."""
    if estimate(block) <= room:
        return block
    parts = sources(block, boundary)
    if not parts:
        return ""
    end = f"\n<<<{boundary} END>>>"
    low, high = 0, len(parts) - 1
    while low < high:
        mid = (low + high + 1) // 2
        if estimate(block[:parts[mid - 1].end()] + end) <= room:
            low = mid
        else:
            high = mid - 1
    if low:
        return block[:parts[low - 1].end()] + end
    header = block[:parts[0].start(2)]
    body = parts[0][2]
    low, high = 0, min(len(body), max(0, room * 3))
    while low < high:
        mid = (low + high + 1) // 2
        if estimate(header + body[:mid] + end) <= room:
            low = mid
        else:
            high = mid - 1
    if not low:
        return ""
    # Include the following punctuation/space when checking the last sentence boundary.
    pieces = sentence_parts(body[:low + 1], lines=True)
    whole = "".join(pieces[:-1]).rstrip()
    if whole and len(whole) <= low:
        return header + whole + end
    return header + body[:low] + end


def fit_messages(messages: list[dict], window: int, predict: int | None, limit: str = "request") -> list[dict]:
    trace = context_trace.get()
    room = available(window, messages, predict)
    event = {"num_ctx": window, "limit": limit}
    if trace:
        trace.events.append(event)
    if room >= 0:
        return messages
    system = messages[0].get("content") if messages and messages[0].get("role") == "system" else ""
    rule = re.search(r"<<<(EVIDENCE-[a-f0-9]{16}) BEGIN>>> and <<<\1 END>>>", str(system))
    if rule and messages[-1].get("role") == "user":
        boundary = rule[1]
        text = messages[-1]["content"]
        start, end = f"<<<{boundary} BEGIN>>>", f"<<<{boundary} END>>>"
        before, found, rest = text.partition(start)
        body, closed, after = rest.partition(end)
        if found and closed:
            block = start + body + end
            fitted = fit_block(block, boundary, room + estimate(block) - 1)
            if fitted:
                event["passage_chars_removed"] = len(block) - len(fitted)
                return [*messages[:-1], {**messages[-1], "content": before + fitted + after}]
    event["prompt_too_long"] = True
    raise ValueError("The prompt cannot fit in the Ollama context window even with shorter passages.")
