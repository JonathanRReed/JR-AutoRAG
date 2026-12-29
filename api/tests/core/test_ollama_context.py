import json

import pytest
import respx

from app.core.evidence_framing import evidence_rule, new_boundary, render_evidence_block
from app.core.providers import OllamaProvider, ProviderError

URL = "http://localhost:11434"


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
    ("", {"model_info": {"qwen.context_length": 131072}}, {}, 32768),
    ("6144", {}, {}, 6144),
    ("", {"modelfile": "FROM qwen\nPARAMETER num_ctx 16384"}, {}, 16384),
    ("6144", {"parameters": "temperature 0.7\n num_ctx    10240"}, {}, 10240),
    ("6144", {"parameters": "num_ctx 10240"}, {"num_ctx": 65536}, 65536),
    ("bad", {"model_info": None}, {}, 32768),
    ("", None, {}, 32768),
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
