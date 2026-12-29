import json

import httpx
import pytest
import respx

from app.core.evidence_framing import evidence_rule, new_boundary, render_evidence_block
from app.core.providers import OllamaProvider, ProviderError

URL = "http://localhost:11434"


@pytest.fixture(autouse=True)
def independent_server(monkeypatch):
    monkeypatch.setattr("app.core.ollama_context._windows", {}, raising=False)


@pytest.mark.asyncio
@respx.mock
async def test_one_window_per_model_for_all_local_calls(monkeypatch):
    from app.core import ollama_context

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: 16 << 30, raising=False)
    provider = OllamaProvider(URL, "small")
    info = _metadata("llama", 32, 8, 128, 4_900_000_000)
    info["model_info"].update({"llama.context_length": 8192, "vision.context_length": 512})
    show = respx.post(URL + "/api/show").respond(json=info)
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}, "done": True})
    generate = respx.post(URL + "/api/generate").respond(json={"response": "ok"})
    assert await provider.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert [part async for part in provider.chat_stream([{"role": "user", "content": "why " * 1500}])] == ["ok"]
    assert await provider.complete("test") == "ok"
    assert show.call_count == 1
    assert json.loads(show.calls[0].request.content) == {"model": "small"}
    for call in [*chat.calls, *generate.calls]:
        data = json.loads(call.request.content)
        assert data["options"]["num_ctx"] == 8192
        assert data["truncate"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("env", "metadata", "options", "expected"), [
    ("", {"model_info": {"qwen.context_length": 131072}}, {}, None),
    ("6144", {}, {}, 6144),
    ("", {"modelfile": "FROM qwen\nPARAMETER num_ctx 16384"}, {}, 16384),
    ("6144", {"parameters": "temperature 0.7\n num_ctx    10240"}, {}, 10240),
    ("6144", {"parameters": "num_ctx 10240"}, {"num_ctx": 65536}, 65536),
    ("bad", {"model_info": None}, {}, None),
    ("", None, {}, None),
])
@respx.mock
async def test_user_and_model_settings(monkeypatch, env, metadata, options, expected):
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", env)
    respx.post(URL + "/api/show").respond(404 if metadata is None else 200, json=metadata)
    respx.get(URL + "/api/ps").respond(json={"models": []})
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    await OllamaProvider(URL, "test").chat([{"role": "user", "content": "test"}], **options)
    sent_options = json.loads(chat.calls[0].request.content).get("options") or {}
    if expected is None:
        assert "num_ctx" not in sent_options
    else:
        assert sent_options["num_ctx"] == expected


@pytest.mark.asyncio
@respx.mock
async def test_only_framed_passages_can_shrink(monkeypatch):
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "4096")
    respx.post(URL + "/api/show").respond(json={})
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    boundary = new_boundary()
    block = render_evidence_block([{"number": 1, "body": "測試" * 9000}], boundary)
    messages = [
        {"role": "system", "content": evidence_rule(boundary)},
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": f"Start\n{block}\nQuestion?\nCite each claim."},
    ]
    provider = OllamaProvider(URL, "test")
    await provider.chat(messages)
    sent = json.loads(chat.calls[0].request.content)["messages"]
    assert sent[:-1] == messages[:-1]
    content = sent[-1]["content"]
    assert content.startswith("Start\n" + block.split("測")[0] + "測")
    assert len(content) < 4096
    assert content.endswith(f"<<<{boundary} END>>>\nQuestion?\nCite each claim.")
    assert block in messages[-1]["content"]
    with pytest.raises(ProviderError):
        await provider.chat([{"role": "user", "content": block}])
    assert chat.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_answer_trace_records_passage_cut(tmp_path, monkeypatch):
    from test_screening_enforcement import ORDINARY_TEXT, ask, build_pipeline

    pipeline, recorder, _ = build_pipeline(
        tmp_path, monkeypatch, [(f"desk{i}", f"Desk {i}", "辦理" * 100 + f" Office {i} {ORDINARY_TEXT}") for i in range(5)],
        compression=False, chunk_size=400,
    )
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "4096")
    respx.post(URL + "/api/show").respond(json={})
    provider = pipeline._provider = OllamaProvider(URL, "test")

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)
    result = await ask(pipeline)
    details = next(step["details"] for step in result["steps"] if step["name"] == "generation")
    assert "ollama_context" in details, (details, [len(c[-1]["content"]) for c in recorder.generator_calls()])
    assert details["ollama_context"][0]["passage_chars_removed"] > 0
    assert details["ollama_context"][0]["num_ctx"] == 4096
    assert recorder.generator_calls()


@pytest.mark.asyncio
@respx.mock
async def test_trials_and_exam_share_the_model_setting(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.core.autotune.model import LocalModel
    from app.core.pipeline_trials import compare_pipelines
    from app.schemas.config import ProviderConfig
    from test_pipeline_trials import make_trial

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    service, payload = make_trial(tmp_path)
    url = "http://127.0.0.1:11434"
    service.config_store.read().provider = ProviderConfig(name="Ollama", base_url=url, generator_model="m")
    respx.get(url + "/api/tags").respond(json={"models": [{"name": "m"}]})
    respx.post(url + "/api/show").respond(json={"parameters": "num_ctx 12345"})
    generate = respx.post(url + "/api/generate").respond(json={"response": "Orion"})
    chat = respx.post(url + "/api/chat").respond(json={"message": {"content": "{}"}})
    await compare_pipelines(payload, service)
    job = SimpleNamespace(check=lambda: None, model_calls=0, model_seconds=0, remaining=lambda: 10)
    await LocalModel(OllamaProvider(url, "m"), "m").ask(job, "Check", [], "Answer", {})
    assert generate.called and chat.called
    assert all(json.loads(c.request.content)["options"]["num_ctx"] == 12345 for c in [*generate.calls, *chat.calls])


def _metadata(arch, layers, heads, width, size):
    return {"size": size, "model_info": {
        "general.architecture": arch, f"{arch}.context_length": 131072,
        f"{arch}.block_count": layers, f"{arch}.attention.head_count_kv": heads,
        f"{arch}.attention.key_length": width, f"{arch}.attention.value_length": width,
    }}


def _gemma4_e4b_metadata():
    return {
        "size": 6_600_000_000,
        "model_info": {
            "general.architecture": "gemma4",
            "gemma4.context_length": 131072,
            "gemma4.block_count": 42,
            "gemma4.attention.head_count_kv": 2,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.value_length": 512,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.value_length_swa": 256,
            "gemma4.attention.sliding_window": 512,
            "gemma4.attention.sliding_window_pattern": [True, True, True, True, True, False] * 7,
            "gemma4.attention.shared_kv_layers": 18,
        },
    }


def _qwen35_4b_metadata():
    return {
        "size": 3_300_000_000,
        "model_info": {
            "general.architecture": "qwen35",
            "qwen35.context_length": 262144,
            "qwen35.block_count": 32,
            "qwen35.full_attention_interval": 4,
            "qwen35.attention.head_count_kv": 4,
            "qwen35.attention.key_length": 256,
            "qwen35.attention.value_length": 256,
        },
    }


@pytest.mark.parametrize(("metadata", "expected"), [
    (_gemma4_e4b_metadata(), [(False, 4096, "low_memory"), (True, 32768, "app"), (True, 32768, "app"), (True, 32768, "app")]),
    (_qwen35_4b_metadata(), [(False, 4096, "low_memory"), (True, 32768, "app"), (True, 32768, "app"), (True, 32768, "app")]),
    (_metadata("llama", 32, 8, 128, 4_900_000_000), [(False, 4096, "low_memory"), (True, 32768, "app"), (True, 32768, "app"), (True, 32768, "app")]),
    (_metadata("llama", 32, 8, 128, 7_500_000_000), [(False, 4096, "low_memory"), (True, 24576, "memory"), (True, 32768, "app"), (True, 32768, "app")]),
])
def test_window_by_memory(metadata, expected, monkeypatch):
    from app.core.ollama_context import choose_window

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    for gb, want in zip((8, 16, 24, 48), expected, strict=True):
        choice = choose_window(metadata, gb << 30)
        assert (choice.send, choice.tokens, choice.limit) == want
    unknown = choose_window(metadata, None)
    assert (unknown.send, unknown.tokens, unknown.limit) == (False, 4096, "sizing_failed")
    tiny = {**metadata, "model_info": {**metadata["model_info"], "tiny.context_length": 2048, "general.architecture": "tiny"}}
    assert choose_window(tiny, 16 << 30).tokens == 2048


@pytest.mark.asyncio
@respx.mock
async def test_failed_lookup_stays_for_one_answer_only(monkeypatch):
    from app.core.ollama_context import ContextTrace, context_trace

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    show = respx.post(URL + "/api/show").mock(side_effect=[
        httpx.ReadTimeout("busy"), httpx.Response(200, json={"parameters": "num_ctx 8192"}),
    ])
    ps = respx.get(URL + "/api/ps").respond(json={"models": [{"name": "retry", "context_length": 6144}]})
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    providers = [OllamaProvider(URL, "retry"), OllamaProvider(URL + "/", "retry")]
    traces = []
    for _ in range(2):
        trace = ContextTrace(2000)
        traces.append(trace)
        token = context_trace.set(trace)
        try:
            for provider in providers:
                await provider.chat([{"role": "user", "content": "test"}])
        finally:
            context_trace.reset(token)
    sent = [(json.loads(c.request.content).get("options") or {}).get("num_ctx") for c in chat.calls]
    assert sent == [None, None, 8192, 8192]
    assert show.call_count == 2
    assert ps.call_count == 1
    assert traces[0].events[0]["planned_tokens"] == 6144
    assert traces[0].events[0]["limit"] == "sizing_failed_loaded"


@pytest.mark.asyncio
@respx.mock
async def test_local_size_from_tags_and_shared_vision_window(monkeypatch):
    from app.core import ollama_context
    from app.core.ocr import VisionModelOCRProvider
    from app.schemas.config import ProviderConfig

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: 16 << 30, raising=False)
    info = _metadata("llama", 32, 8, 128, None)
    del info["model_info"]["llama.attention.key_length"]
    del info["model_info"]["llama.attention.value_length"]
    info["model_info"].update({"llama.attention.head_count": 32, "llama.embedding_length": 4096})
    show = respx.post(URL + "/api/show").respond(json=info)
    tags = respx.get(URL + "/api/tags").respond(json={"models": [{"name": "vision:latest", "size": 4_900_000_000}]})
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    await OllamaProvider(URL, "vision").chat([{"role": "user", "content": "test"}])
    ocr = VisionModelOCRProvider(ProviderConfig(name="Ollama", base_url=URL, generator_model="vision"))
    monkeypatch.setattr(ocr, "_image_to_data_url", lambda image: "data:image/png;base64,YQ==")
    assert ocr.read_page(None).text == "ok"
    assert tags.call_count == show.call_count == 1
    assert len(chat.calls) == 2
    for call in chat.calls:
        assert json.loads(call.request.content)["options"]["num_ctx"] == 32768
    assert json.loads(chat.calls[-1].request.content)["messages"][0]["images"] == ["YQ=="]

    # On 8 GiB, neither chat nor vision OCR sends num_ctx.
    monkeypatch.setattr(ollama_context, "_windows", {}, raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: 8 << 30, raising=False)
    respx.get(URL + "/api/ps").respond(json={"models": []})
    assert ocr.read_page(None).text == "ok"
    assert "num_ctx" not in json.loads(chat.calls[-1].request.content)["options"]


@pytest.mark.asyncio
@respx.mock
async def test_budget_and_verification_use_only_shown_words(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    docs = [(f"desk{i}", f"Desk {i}", f"Password reset rules {i} " + "辦理"*110 + ". Closing time is 6 pm.")
            for i in range(5)]
    pipeline, recorder, _ = build_pipeline(tmp_path, monkeypatch, docs, compression=True, chunk_size=400)
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "3584")
    respx.post(URL + "/api/show").respond(json={})
    provider = pipeline._provider = OllamaProvider(URL, "evidence")
    budgets, verified = [], []
    compress = pipeline._compressor.compress
    verify = pipeline._hallucination_firewall.verify

    def observe(*args, **kwargs):
        budgets.append(kwargs.get("max_tokens"))
        return compress(*args, **kwargs)

    def check(**kwargs):
        verified.append([c.snippet for c in kwargs["chunks"]])
        return verify(**kwargs)

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(pipeline._compressor, "compress", observe)
    monkeypatch.setattr(pipeline._hallucination_firewall, "verify", check)
    monkeypatch.setattr(provider, "_post", post)
    result = await ask(pipeline)
    assert budgets and all(b and b < 3584 for b in budgets)
    message = recorder.generator_calls()[-1][-1]["content"]
    shown = [s.split(">>>\n", 1)[1].split("\n<<<", 1)[0] for s in message.split(" SOURCE [")[1:]]
    assert shown and len(shown) < len(docs)
    assert shown == verified[-1] == [c["snippet"] for c in result["chunks"]]
    assert len(shown) == len(result["sources"])
    assert "Password reset rules" in shown[0]
    for source, body in zip(result["sources"], shown, strict=True):
        assert source["snippet_preview"].removesuffix("...") in body
        assert source["start_char"] == 0 and source["end_char"] == len(docs[0][2])
    assert any(e["limit"] == "environment" for s in result["steps"] for e in s["details"].get("ollama_context", []))


def test_keep_whole_higher_ranked_sources_and_sentence_boundaries():
    from app.core.ollama_context import fit_messages

    boundary = new_boundary()
    first = "Important sentence. " + "word " * 250
    block = render_evidence_block([{"number": 1, "body": first}, {"number": 2, "body": "z" * 9000}], boundary)
    messages = [{"role": "system", "content": evidence_rule(boundary)}, {"role": "user", "content": block}]
    sent = fit_messages(messages, 2048, 128)[-1]["content"]
    assert first in sent and "SOURCE [2]" not in sent
    messages[-1]["content"] = render_evidence_block([{"number": 1, "body": "Important sentence. " + "x"*9000}], boundary)
    assert "Important sentence.\n<<<" in fit_messages(messages, 2048, 128)[-1]["content"]


@pytest.mark.asyncio
@respx.mock
async def test_remote_server_uses_unknown_memory_and_never_local_ram(monkeypatch):
    from app.core import ollama_context
    from app.core.ollama_context import ContextTrace, context_trace

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: pytest.fail("remote"), raising=False)
    remote = "http://192.0.2.1:11434"
    show = respx.post(remote + "/api/show").respond(json=_metadata("llama", 32, 8, 128, 4_900_000_000))
    ps = respx.get(remote + "/api/ps").mock(side_effect=[
        httpx.Response(200, json={"models": []}),
        httpx.Response(200, json={"models": [{"name": "model:latest", "context_length": 12288}]}),
    ])
    chat = respx.post(remote + "/api/chat").respond(json={"message": {"content": "ok"}})
    traces = []
    for _ in range(2):
        trace = ContextTrace(2000)
        traces.append(trace)
        token = context_trace.set(trace)
        try:
            await OllamaProvider(remote, "model").chat([{"role": "user", "content": "Hello"}])
        finally:
            context_trace.reset(token)
    assert show.call_count == 1
    assert ps.call_count == 2
    assert all("num_ctx" not in (json.loads(c.request.content).get("options") or {}) for c in chat.calls)
    assert (traces[0].events[0]["planned_tokens"], traces[0].events[0]["limit"]) == (4096, "remote")
    assert (traces[1].events[0]["planned_tokens"], traces[1].events[0]["limit"]) == (12288, "remote_loaded")


@pytest.mark.asyncio
@respx.mock
async def test_no_space_for_evidence_does_not_report_a_rebuild(tmp_path, monkeypatch):
    from test_screening_enforcement import ORDINARY_TEXT, ask, build_pipeline

    app, recorder, _ = build_pipeline(tmp_path, monkeypatch, [("guide", "Guide", ORDINARY_TEXT)])
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "1024")
    respx.post(URL + "/api/show").respond(json={})
    provider = app._provider = OllamaProvider(URL, "small")

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)
    result = await ask(app)
    assert result["metrics"]["mode"] == "context_full"
    assert result["sources"] == []
    assert not recorder.generator_calls()


@pytest.mark.asyncio
@pytest.mark.parametrize("flare", [True, False])
@respx.mock
async def test_unseen_tail_cannot_support_the_answer(tmp_path, monkeypatch, flare):
    from test_screening_enforcement import ask, build_pipeline

    text = "Password reset requests " + "辦理" * 112 + " must go to the service desk."
    app, recorder, _ = build_pipeline(tmp_path, monkeypatch, [("guide", "Guide", text)],
                                      chunk_size=400, compression=False, flare_generation=flare)
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "2200")
    respx.post(URL + "/api/show").respond(json={})
    provider = app._provider = OllamaProvider(URL, "guide")
    recorder.answer = "The service desk handles password reset requests [1]."
    monkeypatch.setattr(app._flare_generator._monitor, "should_trigger", lambda signal: False)

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)
    result = await ask(app)
    sent = recorder.generator_calls()[-1][-1]["content"]
    excerpt = sent.split("trust: unverified>>>\n")[1].split("\n<<<")[0].removesuffix("...")
    assert "service desk" not in excerpt
    assert result["chunks"][0]["snippet"] == excerpt
    assert result["sources"][0]["end_char"] == len(excerpt)
    assert result["sources"][0]["start_char"] == 0


@pytest.mark.asyncio
@respx.mock
async def test_vision_can_be_the_first_caller(monkeypatch):
    from app.core.ocr import VisionModelOCRProvider
    from app.schemas.config import ProviderConfig

    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "16384")
    show = respx.post(URL + "/api/show").respond(json={"parameters": "num_ctx 9000"})
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "page text"}})
    ocr = VisionModelOCRProvider(ProviderConfig(name="Ollama", base_url=URL, generator_model="reader"))
    monkeypatch.setattr(ocr, "_image_to_data_url", lambda image: "data:image/png;base64,YQ==")
    assert ocr.read_page(None).text == "page text"
    await OllamaProvider(URL, "reader").chat([{"role": "user", "content": "Hello"}])
    assert show.call_count == 1
    assert [json.loads(c.request.content)["options"]["num_ctx"] for c in chat.calls] == [9000, 9000]


@pytest.mark.asyncio
@respx.mock
async def test_follow_up_retrieval_reports_only_the_added_rows_that_fit(tmp_path, monkeypatch):
    import re
    from app.core.documents import Document
    from app.core.hybrid_retrieval import RetrievalResult
    from test_screening_enforcement import ORDINARY_TEXT, ask, build_pipeline

    docs = [("guide", "Guide", ORDINARY_TEXT), ("fees", "Fees", "年費"*300), ("hours", "Hours", "営業時間"*150)]
    app, recorder, _ = build_pipeline(tmp_path, monkeypatch, docs, chunk_size=800, flare_generation=True)
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "3584")
    respx.post(URL + "/api/show").respond(json={})
    provider = app._provider = OllamaProvider(URL, "follow-up")
    recorder.answer = "Password reset requests need an identity check [1]."
    monkeypatch.setattr(app._flare_generator._monitor, "should_trigger", lambda signal: True)
    real_query = app._retrieval.query

    async def query(text, *args, **kwargs):
        if "routing_params" in kwargs:
            return [r for r in await real_query(text, *args, **kwargs) if r.source_document_id == "guide"]
        return [RetrievalResult(document=Document(key, title, body, {}), score=1, chunk_text=body,
                                chunk_id=key + "-0", source_document_id=key, start_char=0, end_char=len(body))
                for key, title, body in docs[1:]]

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(app._retrieval, "query", query)
    monkeypatch.setattr(provider, "_post", post)
    result = await ask(app)
    regen = next(c[-1]["content"] for c in recorder.calls if "Continue the answer after" in c[-1]["content"])
    bodies = re.findall(r" SOURCE \[\d+\].*?>>>\n(.*?)\n<<<", regen, re.S)
    assert len(bodies) == 2 and bodies[0] == ORDINARY_TEXT
    assert 0 < len(bodies[1]) < len(docs[1][2])
    assert [chunk["snippet"] for chunk in result["chunks"]] == bodies
    assert [source["title"] for source in result["sources"]] == ["Guide", "Fees"]


@pytest.mark.asyncio
@respx.mock
async def test_low_memory_sends_no_window_and_uses_ps_or_4096(monkeypatch):
    from app.core import ollama_context
    from app.core.ollama_context import ContextTrace, context_trace

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: 8 << 30, raising=False)
    show = respx.post(URL + "/api/show").respond(json=_gemma4_e4b_metadata())
    ps = respx.get(URL + "/api/ps").mock(side_effect=[
        httpx.Response(200, json={"models": []}),
        httpx.Response(200, json={"models": [{"name": "gemma4:e4b", "context_length": 8192}]}),
    ])
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    provider = OllamaProvider(URL, "gemma4:e4b")

    # Answer 1: not loaded -> no num_ctx sent, planned for 4096, one ps lookup for whole answer.
    trace1 = ContextTrace(2000)
    token = context_trace.set(trace1)
    try:
        await provider.chat([{"role": "user", "content": "hi"}])
        await provider.chat([{"role": "user", "content": "again"}])
    finally:
        context_trace.reset(token)

    # Answer 2: loaded at 8192 -> still no num_ctx sent, planned for 8192.
    trace2 = ContextTrace(2000)
    token = context_trace.set(trace2)
    try:
        await provider.chat([{"role": "user", "content": "hi"}])
    finally:
        context_trace.reset(token)

    assert show.call_count == 1
    assert ps.call_count == 2
    for call in chat.calls:
        assert "num_ctx" not in (json.loads(call.request.content).get("options") or {})
    assert trace1.events[0]["num_ctx"] is None
    assert trace1.events[0]["planned_tokens"] == 4096
    assert trace1.events[0]["limit"] == "low_memory"
    assert trace2.events[0]["num_ctx"] is None
    assert trace2.events[0]["planned_tokens"] == 8192
    assert trace2.events[0]["limit"] == "low_memory_loaded"


def test_corrected_cache_estimate_for_gemma4_qwen35_and_llama(monkeypatch):
    from app.core.ollama_context import choose_window

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    gemma = _gemma4_e4b_metadata()
    qwen = _qwen35_4b_metadata()
    llama = _metadata("llama", 32, 8, 128, 4_900_000_000)

    for model_data in (gemma, qwen, llama):
        at_8 = choose_window(model_data, 8 << 30)
        assert (at_8.send, at_8.tokens, at_8.limit) == (False, 4096, "low_memory")
        for gb in (16, 24, 48):
            choice = choose_window(model_data, gb << 30)
            assert (choice.send, choice.tokens, choice.limit) == (True, 32768, "app")

    # Hybrid Qwen3.5 uses 1/4 the KV layers of dense 32-layer attention: 32k fits at 12 GiB with a 4.5 GB file.
    qwen_big = {**qwen, "size": 4_500_000_000}
    assert choose_window(qwen_big, 12 << 30).tokens == 32768


@pytest.mark.asyncio
@respx.mock
async def test_table_units_note_is_only_kept_with_a_row(tmp_path, monkeypatch):
    from app.core.ollama_context import estimate, fit_block
    from test_screening_enforcement import ask, build_pipeline

    boundary = new_boundary()
    note = "[Table units, context only: $ in millions]"
    first_row = "| Pier | Revenue | Notes | " + "辦理" * 40 + " |"
    table_body = f"{note}\n{first_row}\n| Pier 69 | 42 | dock |"
    block = render_evidence_block([{"number": 1, "title": "Port", "chunk_id": "c1", "body": table_body}], boundary)
    header = block.split(note, 1)[0]
    end = f"\n<<<{boundary} END>>>"
    # Room fits the units note plus part of the first row, NOT the whole row -> passage must be dropped.
    tight_room = estimate(header + note + "\n| Pier" + end)
    assert fit_block(block, boundary, tight_room) == ""
    # Room fits the units note plus the whole first row -> both are kept.
    row_room = estimate(header + note + "\n" + first_row + end)
    kept = fit_block(block, boundary, row_room)
    assert note in kept and first_row in kept

    # Datamarked table units note without a row is dropped too; prose before an orphaned note survives.
    dm_block = render_evidence_block(
        [{"number": 1, "title": "Port", "chunk_id": "c1", "body": table_body}], boundary, datamark_unverified=True,
    )
    dm_note = "[Table^units,^context^only:^$^in^millions]"
    dm_header = dm_block.split(dm_note, 1)[0]
    assert fit_block(dm_block, boundary, estimate(dm_header + dm_note + "\n|^Pier" + end)) == ""

    prose_and_table = f"Port summary.\n{table_body}"
    pblock = render_evidence_block([{"number": 1, "title": "Port", "chunk_id": "c1", "body": prose_and_table}], boundary)
    pheader = pblock.split("Port summary.", 1)[0]
    pkept = fit_block(pblock, boundary, estimate(pheader + "Port summary.\n" + note + "\n| Pier" + end))
    assert "Port summary." in pkept and note not in pkept

    # End-to-end: Pier 69 table with room only for the units note (no row) -> context_full, no citation without location.
    doc_text = "Amounts in $ millions\n" + first_row + "\n| --- | --- | --- | --- |\n| Pier 69 | 42 | dock | ok |"
    pipeline, recorder, _ = build_pipeline(
        tmp_path, monkeypatch, [("port", "Port", doc_text)], compression=False, chunk_size=1200,
    )
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "3584")
    respx.post(URL + "/api/show").respond(json={})
    provider = pipeline._provider = OllamaProvider(URL, "table-model")

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)
    # Tune query length so passage room is ~137 tokens (enough for label + units note, not the first row).
    long_question = "What is Pier 69 revenue? " + ("辦理" * 165)
    result = await ask(pipeline, long_question)
    comp = next(s["details"] for s in result["steps"] if s["name"] == "compression")
    assert result["metrics"]["mode"] == "context_full"
    assert result["sources"] == []
    assert comp.get("no_room") is True
    assert not recorder.generator_calls()

    # With room for the units note + first row, the cited source has an exact place in the document.
    roomy_result = await ask(pipeline, "What is Pier 69 revenue?")
    assert roomy_result["sources"]
    for src, chunk in zip(roomy_result["sources"], roomy_result["chunks"], strict=True):
        assert src["start_char"] is not None and src["end_char"] is not None
        assert doc_text[src["start_char"]:src["end_char"]] == chunk["snippet"]
        assert "[Table units" not in chunk["snippet"]


@pytest.mark.asyncio
@respx.mock
async def test_cached_answer_skips_ollama_window_lookup(tmp_path, monkeypatch):
    from app.core import ollama_context
    from test_screening_enforcement import ORDINARY_TEXT, ask, build_pipeline

    pipeline, recorder, _ = build_pipeline(tmp_path, monkeypatch, [("guide", "Guide", ORDINARY_TEXT)])
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "8192")
    show = respx.post(URL + "/api/show").respond(json={})
    provider = pipeline._provider = OllamaProvider(URL, "cached-model")

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)
    first = await ask(pipeline)
    assert first.get("from_cache") is not True
    assert show.call_count == 1

    # Simulate cold process / empty window cache: second identical question must hit cache with zero Ollama lookups.
    monkeypatch.setattr(ollama_context, "_windows", {}, raising=False)
    second = await ask(pipeline)
    assert second["from_cache"] is True
    assert show.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_unshortened_multiline_compression_matches_main_at_32768(tmp_path, monkeypatch):
    from test_screening_enforcement import ask, build_pipeline

    doc_text = "Password reset policy:\nAll requests require an identity check.\nBring a photo ID to the service desk."
    main_pipe, _, _ = build_pipeline(tmp_path / "main", monkeypatch, [("guide", "Guide", doc_text)], compression=True)
    main_res = await ask(main_pipe)

    ollama_pipe, recorder, _ = build_pipeline(
        tmp_path / "ollama", monkeypatch, [("guide", "Guide", doc_text)], compression=True,
    )
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "32768")
    respx.post(URL + "/api/show").respond(json={})
    provider = ollama_pipe._provider = OllamaProvider(URL, "multiline")

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)
    ollama_res = await ask(ollama_pipe)

    comp = next(s["details"] for s in ollama_res["steps"] if s["name"] == "compression")
    assert comp["passage_chars_removed"] == 0
    assert ollama_res["sources"] == main_res["sources"]
    assert ollama_res["chunks"] == main_res["chunks"]
    assert ollama_res["confidence"] == main_res["confidence"]
    assert ollama_res["sources"][0]["start_char"] == 0
    assert ollama_res["sources"][0]["end_char"] == len(doc_text)


@pytest.mark.asyncio
@respx.mock
async def test_earlier_empty_passage_keeps_later_citation_aligned(tmp_path, monkeypatch):
    from app.core import orchestrator as orch_mod
    from test_screening_enforcement import ask, build_pipeline

    docs = [
        ("first", "First Doc", "Password reset requests first note with extra words."),
        ("second", "Second Doc", "Password reset requests second source with exact details."),
    ]
    pipeline, recorder, _ = build_pipeline(tmp_path, monkeypatch, docs, compression=False, chunk_size=400)
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "8192")
    respx.post(URL + "/api/show").respond(json={})
    provider = pipeline._provider = OllamaProvider(URL, "align")

    async def post(path, payload):
        return {"message": {"content": await recorder.chat(payload["messages"])}}

    monkeypatch.setattr(provider, "_post", post)

    # Shorten source [1] to only a table-units note so shown_chunk empties it while source [2] stays intact.
    def empty_first(block: str, boundary: str, room: int) -> str:
        parts = orch_mod.sources(block, boundary)
        assert len(parts) == 2
        return (
            block[:parts[0].start(2)]
            + "[Table units, context only: $]"
            + block[parts[0].end(2):]
        )

    monkeypatch.setattr(orch_mod, "fit_block", empty_first)
    result = await ask(pipeline)
    assert len(result["chunks"]) == 1
    assert len(result["sources"]) == 1
    assert result["sources"][0]["id"] == result["chunks"][0]["id"]
    assert result["sources"][0]["title"] == result["chunks"][0]["title"]
    assert result["sources"][0]["citation_number"] == 2


async def _desk_passages(tmp_path, monkeypatch, tokens=None, *, count=5, repeats=40):
    from app.core.gatherer import EvidenceBundle, EvidenceChunk
    from app.core.ollama_context import sources
    from test_screening_enforcement import ask, build_pipeline

    boundary = "EVIDENCE-0123456789abcdef"
    monkeypatch.setattr("app.core.orchestrator.new_boundary", lambda: boundary)
    docs = [
        (f"desk{i}", f"Desk {i} desk{i}@example.org",
         "The lobby opens at nine. " * repeats + f"Password reset requests go to desk {i}.")
        for i in range(count)
    ]
    app, recorder, _ = build_pipeline(tmp_path, monkeypatch, docs, compression=False, merge_adjacent_chunks=False)
    app._config.data_policy.pii_redaction_required = True

    async def gather(*args, **kwargs):
        chunks = [EvidenceChunk(key, title, text, 1, doc_id=key, start_char=0, end_char=len(text))
                  for key, title, text in docs]
        return EvidenceBundle(chunks, 1, 0, {})

    monkeypatch.setattr(app._gatherer, "gather", gather)
    if tokens:
        monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", str(tokens))
        url = "http://127.0.0.1:9"
        respx.post(url + "/api/show").respond(json={})
        provider = app._provider = OllamaProvider(url, "desks")

        async def post(path, payload):
            return {"message": {"content": await recorder.chat(payload["messages"])}}

        monkeypatch.setattr(provider, "_post", post)
    result = await ask(app)
    prompt = recorder.generator_calls()[0]
    bodies = [m[2] for m in sources(prompt[-1]["content"], boundary)]
    assert "@example.org" not in str(prompt) + str(result["sources"])
    assert [chunk["snippet"] for chunk in result["chunks"]] == bodies
    return prompt, result["sources"], bodies, [text for _, _, text in docs]


@pytest.mark.asyncio
@respx.mock
async def test_whole_passages_and_sources_match_main_at_32768(tmp_path, monkeypatch):
    main_prompt, main_sources, _, texts = await _desk_passages(tmp_path / "main", monkeypatch)
    prompt, citations, bodies, _ = await _desk_passages(tmp_path / "ollama", monkeypatch, 32768)
    assert bodies == texts
    assert json.dumps(prompt).encode() == json.dumps(main_prompt).encode()
    assert json.dumps(citations).encode() == json.dumps(main_sources).encode()


@pytest.mark.asyncio
@respx.mock
async def test_4096_restores_previews_in_reverse_rank_before_losing_sources(tmp_path, monkeypatch):
    _, citations, bodies, texts = await _desk_passages(tmp_path, monkeypatch, 4096)
    assert len(citations) == len(bodies) == len(texts)
    full = sum(body == text for body, text in zip(bodies, texts, strict=True))
    assert 0 < full < len(texts)
    assert bodies == texts[:full] + [text[text.index("Password"):] for text in texts[full:]]
    for i, (citation, body, text) in enumerate(zip(citations, bodies, texts, strict=True)):
        assert citation["citation_number"] == i + 1
        assert citation["id"] == f"desk{i}"
        assert citation["start_char"] is not None and citation["end_char"] is not None
        assert text[citation["start_char"]:citation["end_char"]] == body
        assert citation["snippet_preview"].removesuffix("...") in body


@pytest.mark.asyncio
@respx.mock
async def test_dropping_sources_keeps_the_place_of_a_preview_beyond_the_expansion_limit(tmp_path, monkeypatch):
    _, citations, bodies, texts = await _desk_passages(tmp_path, monkeypatch, 4096, count=25, repeats=80)
    assert 0 < len(citations) == len(bodies) < len(texts)
    for i, (citation, body) in enumerate(zip(citations, bodies, strict=True)):
        assert body == f"Password reset requests go to desk {i}."
        assert citation["start_char"] == texts[i].index("Password")
        assert citation["end_char"] == len(texts[i])
