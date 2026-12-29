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
from .evidence_framing import render_evidence_block
from .words import sentence_parts

AUTO_WINDOW = 32768
FALLBACK_WINDOW = 4096
MIN_SENT_WINDOW = 8192
DEFAULT_REPLY = StageBudgetDefaults().answer_token_budget
_TABLE_NOTE_LINE = re.compile(r"^\[Table[ \^]units,[ \^]context[ \^]only:[^\n]*\]$")


@dataclass(frozen=True)
class Window:
    tokens: int
    limit: str
    send: bool = True


@dataclass(frozen=True)
class _CachedBase:
    window: Window
    model_limit: int | None


Key = tuple[str, str]
_windows: dict[Key, _CachedBase] = {}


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


def _cache_bytes(data: dict, tokens: int) -> int | None:
    arch, info = _architecture(data)

    def number(key: str) -> int:
        return _positive(info.get(f"{arch}.{key}")) or 0

    layers = number("block_count")
    raw_heads = info.get(f"{arch}.attention.head_count_kv")
    if isinstance(raw_heads, list) and len(raw_heads) >= layers > 0:
        heads_per_layer = [(_positive(h) or 0) for h in raw_heads[:layers]]
        scalar_heads = False
    elif h := _positive(raw_heads):
        heads_per_layer = [h] * layers
        scalar_heads = True
    else:
        return None

    total_heads = number("attention.head_count")
    width = number("embedding_length") // total_heads if total_heads else 0
    key = number("attention.key_length") or width
    value = number("attention.value_length") or width
    if not (layers and key and value and any(heads_per_layer)):
        return None

    # Honor shared KV layers (Gemma 4), sliding-window patterns (Gemma 3/4), and sparse
    # full-attention intervals (Qwen 3.5) when model metadata provides them directly.
    shared = number("attention.shared_kv_layers")
    active = layers - shared if 0 < shared < layers else layers
    swa = number("attention.sliding_window")
    pattern = info.get(f"{arch}.attention.sliding_window_pattern")
    interval = number("full_attention_interval")
    key_swa = number("attention.key_length_swa") or key
    value_swa = number("attention.value_length_swa") or value

    total = 0
    for i in range(active):
        heads = heads_per_layer[i]
        if not heads:
            continue
        is_swa = False
        if swa:
            if isinstance(pattern, list) and pattern:
                is_swa = bool(pattern[i % len(pattern)])
            elif (step := _positive(pattern) or interval) and step > 1:
                is_swa = (i + 1) % step != 0
        elif scalar_heads and interval > 1 and (i + 1) % interval != 0:
            continue
        if is_swa:
            total += 2 * heads * (key_swa + value_swa) * min(tokens, swa)
        else:
            total += 2 * heads * (key + value) * tokens
    return total or None


def _with_loaded(base: Window, loaded: int | None, model_limit: int | None) -> Window:
    if base.send or not loaded:
        return base
    tokens = min(loaded, model_limit) if model_limit else loaded
    limit = base.limit if base.limit.endswith("_loaded") else f"{base.limit}_loaded"
    return Window(tokens, limit, send=False)


def _automatic(reason: str, loaded: int | None, model_limit: int | None) -> Window:
    if loaded:
        tokens = min(loaded, model_limit) if model_limit else loaded
        return Window(tokens, f"{reason}_loaded", send=False)
    tokens = min(FALLBACK_WINDOW, model_limit) if model_limit else FALLBACK_WINDOW
    return Window(tokens, reason, send=False)


def choose_window(
    data: dict,
    memory: int | None,
    *,
    local: bool = True,
    loaded: int | None = None,
    show_failed: bool = False,
) -> Window:
    arch, info = _architecture(data)
    model_limit = _positive(info.get(f"{arch}.context_length"))
    for key, prefix in (("parameters", ""), ("modelfile", r"PARAMETER[ \t]+")):
        match = re.search(rf"(?im)^[ \t]*{prefix}num_ctx[ \t]+(\d+)\b", str(data.get(key, "")))
        if match and (value := _positive(match[1])):
            return Window(value, "modelfile", send=True)
    if local and (setting := _positive(os.getenv("OLLAMA_CONTEXT_LENGTH"))):
        return Window(setting, "environment", send=True)
    if show_failed:
        return _automatic("sizing_failed", loaded, model_limit)
    if not local:
        return _automatic("remote", loaded, model_limit)

    size = _positive(data.get("size"))
    if not (memory and size and _cache_bytes(data, MIN_SENT_WINDOW)):
        return _automatic("sizing_failed", loaded, model_limit)

    # Reserve 6 GiB for the OS, embedder and reranker. Send a window only when an
    # estimate of at least 8192 tokens fits; otherwise let Ollama choose and shrink.
    budget = memory - (6 << 30) - size
    fits = next(
        (ctx for ctx in range(AUTO_WINDOW, MIN_SENT_WINDOW - 1, -MIN_SENT_WINDOW)
         if (cost := _cache_bytes(data, ctx)) is not None and cost <= budget),
        0,
    )
    if not fits:
        return _automatic("low_memory", loaded, model_limit)
    if model_limit and model_limit < MIN_SENT_WINDOW:
        return _automatic("model", loaded, model_limit)
    if model_limit and model_limit <= fits:
        return Window(model_limit, "model", send=True)
    return Window(AUTO_WINDOW, "app", send=True) if fits >= AUTO_WINDOW else Window(fits, "memory", send=True)


def _lookup(url: str, model: str) -> tuple[Key, Window | None, _CachedBase | None]:
    key = (url.rstrip("/"), model.removesuffix(":latest"))
    trace = context_trace.get()
    if trace and key in trace.windows:
        return key, trace.windows[key], None
    cached = _windows.get(key)
    if cached is not None:
        if cached.window.send:
            choice = trace.windows.setdefault(key, cached.window) if trace else cached.window
            return key, choice, None
        return key, None, cached
    return key, None, None


def _loaded_context(ps_data: dict | None, model_key: str) -> int | None:
    if not isinstance(ps_data, dict):
        return None
    rows = ps_data.get("models")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if not isinstance(row, dict):
            continue
        names = {
            str(row.get(field) or "").removesuffix(":latest")
            for field in ("name", "model")
            if row.get(field)
        }
        if model_key in names:
            return _positive(row.get("context_length"))
    return None


def _decide_base(
    key: Key,
    data: dict,
    memory: int | None,
    tags: dict | None,
    *,
    local: bool,
    show_failed: bool,
) -> _CachedBase:
    if tags is not None:
        rows = tags.get("models")
        if isinstance(rows, list):
            data["size"] = next(
                (row.get("size") for row in rows if isinstance(row, dict)
                 and str(row.get("name") or row.get("model")).removesuffix(":latest") == key[1]),
                None,
            )
    arch, info = _architecture(data)
    model_limit = _positive(info.get(f"{arch}.context_length"))
    base = choose_window(data, memory, local=local, show_failed=show_failed)
    cached = _CachedBase(base, model_limit)
    # Pin failures only for this answer. A later question can retry the lookup.
    if not show_failed and base.limit != "sizing_failed":
        cached = _windows.setdefault(key, cached)
    return cached


def _finish(key: Key, cached: _CachedBase, ps_data: dict | None) -> Window:
    loaded = _loaded_context(ps_data, key[1])
    choice = _with_loaded(cached.window, loaded, cached.model_limit)
    trace = context_trace.get()
    return trace.windows.setdefault(key, choice) if trace else choice


def _json(response: httpx.Response) -> dict:
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def _memory(url: str, data: dict) -> int | None:
    if not is_local_provider_url(url) or not _cache_bytes(data, MIN_SENT_WINDOW):
        return None
    if choose_window(data, None, local=True).limit in {"environment", "modelfile"}:
        return None
    return total_memory()


async def model_window(client: httpx.AsyncClient, url: str, model: str, headers=None) -> Window:
    key, choice, cached = _lookup(url, model)
    if choice:
        return choice
    if cached is None:
        local = is_local_provider_url(url)
        show_failed = False
        try:
            data = _json(await client.post(f"{key[0]}/api/show", json={"model": model}, headers=headers, timeout=2))
        except (httpx.HTTPError, ValueError):
            data = {}
            show_failed = True
        memory = None if show_failed else _memory(url, data)
        tags = None
        if memory and not _positive(data.get("size")):
            try:
                tags = _json(await client.get(f"{key[0]}/api/tags", headers=headers, timeout=2))
            except (httpx.HTTPError, ValueError):
                tags = {}
        cached = _decide_base(key, data, memory, tags, local=local, show_failed=show_failed)
    ps_data = None
    if not cached.window.send:
        try:
            ps_data = _json(await client.get(f"{key[0]}/api/ps", headers=headers, timeout=2))
        except (httpx.HTTPError, ValueError):
            ps_data = None
    return _finish(key, cached, ps_data)


def vision_window(client: httpx.Client, url: str, model: str, timeout: float) -> Window:
    key, choice, cached = _lookup(url, model)
    if choice:
        return choice
    if cached is None:
        local = is_local_provider_url(url)
        show_failed = False
        try:
            data = _json(client.post(f"{key[0]}/api/show", json={"model": model}, timeout=min(2, timeout)))
        except (httpx.HTTPError, ValueError):
            data = {}
            show_failed = True
        memory = None if show_failed else _memory(url, data)
        tags = None
        if memory and not _positive(data.get("size")):
            try:
                tags = _json(client.get(f"{key[0]}/api/tags", timeout=min(2, timeout)))
            except (httpx.HTTPError, ValueError):
                tags = {}
        cached = _decide_base(key, data, memory, tags, local=local, show_failed=show_failed)
    ps_data = None
    if not cached.window.send:
        try:
            ps_data = _json(client.get(f"{key[0]}/api/ps", timeout=min(2, timeout)))
        except (httpx.HTTPError, ValueError):
            ps_data = None
    return _finish(key, cached, ps_data)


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


def _starts_with_table_note(body: str) -> bool:
    first_line = body.split("\n", 1)[0]
    return bool(_TABLE_NOTE_LINE.match(first_line))


def _drop_orphan_table_notes(kept: str, body: str) -> str:
    """Drop any table units note that isn't followed by at least one complete row."""
    kept = kept.rstrip()
    while kept:
        line_start = kept.rfind("\n") + 1
        line_end = body.find("\n", line_start)
        if line_end < 0:
            line_end = len(body)
        full_line = body[line_start:line_end]
        if _TABLE_NOTE_LINE.match(full_line):
            kept = kept[:line_start].rstrip()
            continue
        # If the final line is a partial cut of the row right after a table note, drop both.
        if line_start > 0 and kept[line_start:] != full_line:
            prev_end = line_start - 1
            prev_start = kept.rfind("\n", 0, prev_end) + 1
            if _TABLE_NOTE_LINE.match(kept[prev_start:prev_end]):
                kept = kept[:prev_start].rstrip()
                continue
        break
    return kept


def restore_previews(
    block: str, boundary: str, room: int, previews: list[dict], *, datamark_unverified: bool,
) -> str:
    """Undo expansions from the end before sacrificing a source."""
    if not previews or estimate(block) <= room:
        return block
    base = render_evidence_block(previews, boundary, datamark_unverified=datamark_unverified)
    # Replacing later bodies first keeps the earlier offsets valid.
    for full, preview in zip(reversed(sources(block, boundary)), reversed(sources(base, boundary)), strict=True):
        if full[2] == preview[2]:
            continue
        block = block[:full.start(2)] + preview[2] + block[full.end(2):]
        if estimate(block) <= room:
            break
    return block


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
    whole = _drop_orphan_table_notes("".join(pieces[:-1]).rstrip(), body)
    if whole and len(whole) <= low:
        return header + whole + end
    if _starts_with_table_note(body):
        return ""
    clipped = _drop_orphan_table_notes(body[:low], body)
    return header + clipped + end if clipped else ""


def fit_messages(
    messages: list[dict],
    window: int,
    predict: int | None,
    limit: str = "request",
    *,
    send: bool = True,
) -> list[dict]:
    trace = context_trace.get()
    room = available(window, messages, predict)
    event = {"num_ctx": window if send else None, "planned_tokens": window, "limit": limit}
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
