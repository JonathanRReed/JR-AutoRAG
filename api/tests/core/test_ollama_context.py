import json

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
    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    provider = OllamaProvider(URL, "small")
    show = respx.post(URL + "/api/show").respond(json={"model_info": {
        "general.architecture": "llama", "llama.context_length": 8192, "vision.context_length": 512,
    }})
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
    ("", {"model_info": {"qwen.context_length": 131072}}, {}, 16384),
    ("6144", {}, {}, 6144),
    ("", {"modelfile": "FROM qwen\nPARAMETER num_ctx 16384"}, {}, 16384),
    ("6144", {"parameters": "temperature 0.7\n num_ctx    10240"}, {}, 10240),
    ("6144", {"parameters": "num_ctx 10240"}, {"num_ctx": 65536}, 65536),
    ("bad", {"model_info": None}, {}, 16384),
    ("", None, {}, 16384),
])
@respx.mock
async def test_user_and_model_settings(monkeypatch, env, metadata, options, expected):
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", env)
    respx.post(URL + "/api/show").respond(404 if metadata is None else 200, json=metadata)
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    await OllamaProvider(URL, "test").chat([{"role": "user", "content": "test"}], **options)
    assert json.loads(chat.calls[0].request.content)["options"]["num_ctx"] == expected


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


@pytest.mark.parametrize(("metadata", "windows"), [
    (_metadata("gemma4", 42, 2, 512, 6_600_000_000), [8192, 16384, 32768, 32768]),
    (_metadata("qwen35", 32, 4, 256, 3_300_000_000), [8192, 32768, 32768, 32768]),
    (_metadata("llama", 32, 8, 128, 4_900_000_000), [8192, 32768, 32768, 32768]),
])
def test_window_by_memory(metadata, windows, monkeypatch):
    from app.core.ollama_context import choose_window

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    for gb, expected in zip((8, 16, 24, 48), windows, strict=True):
        choice = choose_window(metadata, gb << 30)
        assert choice.tokens == expected
        assert choice.limit == ("memory" if expected < 32768 else "app")
    assert choose_window(metadata, None).tokens == 16384
    metadata["model_info"]["tiny.context_length"] = 2048
    metadata["model_info"]["general.architecture"] = "tiny"
    assert choose_window(metadata, 8 << 30).tokens == 2048


@pytest.mark.asyncio
@respx.mock
async def test_failed_lookup_stays_for_one_answer_only(monkeypatch):
    import httpx
    from app.core.ollama_context import ContextTrace, context_trace

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    show = respx.post(URL + "/api/show").mock(side_effect=[
        httpx.ReadTimeout("busy"), httpx.Response(200, json={"parameters": "num_ctx 8192"}),
    ])
    chat = respx.post(URL + "/api/chat").respond(json={"message": {"content": "ok"}})
    providers = [OllamaProvider(URL, "retry"), OllamaProvider(URL + "/", "retry")]
    for _ in range(2):
        token = context_trace.set(ContextTrace(2000))
        try:
            for provider in providers:
                await provider.chat([{"role": "user", "content": "test"}])
        finally:
            context_trace.reset(token)
    assert [json.loads(c.request.content)["options"]["num_ctx"] for c in chat.calls] == [16384]*2 + [8192]*2
    assert show.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_local_size_from_tags_and_shared_vision_window(monkeypatch):
    from app.core import ollama_context
    from app.core.ocr import VisionModelOCRProvider
    from app.schemas.config import ProviderConfig

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: 8 << 30, raising=False)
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
        assert json.loads(call.request.content)["options"]["num_ctx"] == 8192
    assert json.loads(chat.calls[-1].request.content)["messages"][0]["images"] == ["YQ=="]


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
        if source["start_char"] is not None:
            assert source["end_char"] - source["start_char"] == len(body)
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

    monkeypatch.delenv("OLLAMA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(ollama_context, "total_memory", lambda: pytest.fail("remote"), raising=False)
    remote = "http://192.0.2.1:11434"
    show = respx.post(remote + "/api/show").respond(json=_metadata("llama", 32, 8, 128, 4_900_000_000))
    chat = respx.post(remote + "/api/chat").respond(json={"message": {"content": "ok"}})
    for _ in range(2):
        await OllamaProvider(remote, "model").chat([{"role": "user", "content": "Hello"}])
    assert show.call_count == 1
    assert all(json.loads(c.request.content)["options"]["num_ctx"] == 16384 for c in chat.calls)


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
    monkeypatch.setenv("OLLAMA_CONTEXT_LENGTH", "3584")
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
