import json

import pytest
import respx
import httpx

from app.core.providers import (
    CloudProvider,
    LMStudioProvider,
    OllamaProvider,
    OpenRouterProvider,
    ProviderError,
    ProviderFactory,
)
from app.schemas.config import ProviderConfig


@pytest.fixture
def factory():
    return ProviderFactory()


@respx.mock
def test_get_default_provider_ollama_available(factory, monkeypatch):
    """Test when Ollama is available, it should return OllamaProvider."""
    monkeypatch.delenv("JR_OLLAMA_URL", raising=False)
    monkeypatch.delenv("JR_LMSTUDIO_URL", raising=False)

    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "llama3:latest"}]})
    )

    provider = factory.get_default_provider()

    assert isinstance(provider, OllamaProvider)
    assert provider.base_url == "http://localhost:11434"
    assert provider.default_model == "llama3:latest"


@respx.mock
def test_get_default_provider_lmstudio_available(factory, monkeypatch):
    """Test when Ollama is unavailable but LM Studio is available, it returns LMStudioProvider."""
    monkeypatch.delenv("JR_OLLAMA_URL", raising=False)
    monkeypatch.delenv("JR_LMSTUDIO_URL", raising=False)

    respx.get("http://localhost:11434/api/tags").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )

    respx.get("http://localhost:1234/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "lmstudio-model-v1"}]})
    )

    provider = factory.get_default_provider()

    assert isinstance(provider, LMStudioProvider)
    assert provider.base_url == "http://localhost:1234"
    assert provider.default_model == "lmstudio-model-v1"


@respx.mock
def test_get_default_provider_both_unavailable(factory, monkeypatch):
    """Test when both providers are unavailable, it returns None."""
    monkeypatch.delenv("JR_OLLAMA_URL", raising=False)
    monkeypatch.delenv("JR_LMSTUDIO_URL", raising=False)

    respx.get("http://localhost:11434/api/tags").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )
    respx.get("http://localhost:1234/v1/models").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )

    provider = factory.get_default_provider()

    assert provider is None


@respx.mock
def test_get_default_provider_no_models(factory, monkeypatch):
    """Test when endpoints return valid JSON but no models are available, it skips to next or returns None."""
    monkeypatch.delenv("JR_OLLAMA_URL", raising=False)
    monkeypatch.delenv("JR_LMSTUDIO_URL", raising=False)

    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": []})
    )
    respx.get("http://localhost:1234/v1/models").mock(
        return_value=httpx.Response(200, json={"data": []})
    )

    provider = factory.get_default_provider()

    assert provider is None


@respx.mock
def test_get_default_provider_custom_urls(factory, monkeypatch):
    """Test custom environment variables are respected for URLs."""
    custom_ollama = "http://custom-ollama:11434"
    custom_lmstudio = "http://custom-lmstudio:1234"

    monkeypatch.setenv("JR_OLLAMA_URL", custom_ollama)
    monkeypatch.setenv("JR_LMSTUDIO_URL", custom_lmstudio)

    respx.get(f"{custom_ollama}/api/tags").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )
    respx.get(f"{custom_lmstudio}/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "custom-model"}]})
    )

    provider = factory.get_default_provider()

    assert isinstance(provider, LMStudioProvider)
    assert provider.base_url == custom_lmstudio
    assert provider.default_model == "custom-model"


@respx.mock
@pytest.mark.asyncio
async def test_ollama_is_told_a_window_that_holds_the_prompt():
    """Without num_ctx Ollama drops the start of a long prompt and says nothing."""
    chat = respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": "ok"}})
    )
    provider = OllamaProvider("http://localhost:11434", "m")

    async def window(text, **kwargs):
        await provider.chat([{"role": "user", "content": text}], **kwargs)
        return json.loads(chat.calls.last.request.content).get("options", {}).get("num_ctx")

    assert await window("hello") is None, "left to the server when no size is set"
    provider.context_window = 2048
    assert await window("hello") == 2048
    assert await window("word " * 1500) == 4096
    provider.context_window = 6000
    assert await window("hello") == 6000
    provider.context_window = 4096
    assert await window("hello") == 4096
    assert await window("word " * 4000) == 8192
    assert await window("\u6587" * 6000) == 8192, "a Chinese letter is about one token"
    assert await window("hello", num_ctx=2048) == 2048


def test_ollama_writes_answers_with_the_generator_model(factory):
    provider = factory.build(ProviderConfig(
        name="ollama", base_url="http://localhost:11434", planner_model="small", generator_model="large",
    ))
    assert provider.default_model == "large"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "url", "payload"),
    [
        (LMStudioProvider("http://localhost:1234", "m"), "http://localhost:1234/v1/chat/completions", {}),
        (LMStudioProvider("http://localhost:1234", "m"), "http://localhost:1234/v1/chat/completions", {"choices": []}),
        (CloudProvider("https://example.invalid", "m"), "https://example.invalid/v1/chat/completions", {"choices": [{"message": {}}]}),
        (OpenRouterProvider(api_key="k", default_model="m", base_url="https://openrouter.ai/api/v1"), "https://openrouter.ai/api/v1/chat/completions", {"choices": []}),
        (OllamaProvider("http://localhost:11434", "m"), "http://localhost:11434/api/chat", {}),
        (OllamaProvider("http://localhost:11434", "m"), "http://localhost:11434/api/chat", {"message": {}}),
    ],
)
@respx.mock
async def test_chat_without_reply_fields_raises_provider_error(provider, url, payload):
    respx.post(url).mock(return_value=httpx.Response(200, json=payload))
    with pytest.raises(ProviderError):
        await provider.chat([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "url", "payload"),
    [
        (LMStudioProvider("http://localhost:1234", "m"), "http://localhost:1234/v1/completions", {"choices": []}),
        (CloudProvider("https://example.invalid", "m"), "https://example.invalid/v1/completions", {}),
        (OllamaProvider("http://localhost:11434", "m"), "http://localhost:11434/api/generate", {}),
    ],
)
@respx.mock
async def test_complete_without_reply_fields_raises_provider_error(provider, url, payload):
    respx.post(url).mock(return_value=httpx.Response(200, json=payload))
    with pytest.raises(ProviderError):
        await provider.complete("hi")


@pytest.mark.asyncio
@respx.mock
async def test_genuine_empty_reply_returns_empty_string():
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": ""}}]})
    )
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"role": "assistant", "content": ""}})
    )
    respx.post("http://localhost:11434/api/generate").mock(
        return_value=httpx.Response(200, json={"response": ""})
    )

    assert await LMStudioProvider("http://localhost:1234", "m").chat([{"role": "user", "content": "hi"}]) == ""
    assert await OllamaProvider("http://localhost:11434", "m").chat([{"role": "user", "content": "hi"}]) == ""
    assert await OllamaProvider("http://localhost:11434", "m").complete("hi") == ""


@pytest.mark.parametrize(("content", "expected"), [
    (None, ""),
    ([{"type": "text", "text": "Sixty "}, {"type": "text", "text": "days."}], "Sixty days."),
])
@pytest.mark.asyncio
@respx.mock
async def test_null_content_is_blank_and_text_parts_are_joined(content, expected):
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})
    )
    assert await LMStudioProvider("http://localhost:1234", "m").chat([{"role": "user", "content": "hi"}]) == expected


@pytest.mark.asyncio
@respx.mock
async def test_length_finish_reason_is_recorded_for_chat_and_stream():
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Partial"}, "finish_reason": "length"}]},
            ),
            httpx.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n'
                    'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                    "data: [DONE]\n\n"
                ),
            ),
        ]
    )
    respx.post("http://localhost:11434/api/chat").mock(
        side_effect=[
            httpx.Response(
                200,
                json={"message": {"content": "Partial"}, "done": True, "done_reason": "length"},
            ),
            httpx.Response(
                200,
                text=(
                    '{"message":{"content":"Partial"},"done":false}\n'
                    '{"message":{"content":""},"done":true,"done_reason":"length"}\n'
                ),
            ),
        ]
    )

    lm = LMStudioProvider("http://localhost:1234", "m")
    assert await lm.chat([{"role": "user", "content": "hi"}]) == "Partial"
    assert lm.last_finish_reason == "length"
    assert [t async for t in lm.chat_stream([{"role": "user", "content": "hi"}])] == ["Partial"]
    assert lm.last_finish_reason == "length"

    ollama = OllamaProvider("http://localhost:11434", "m")
    assert await ollama.chat([{"role": "user", "content": "hi"}]) == "Partial"
    assert ollama.last_finish_reason == "length"
    assert [t async for t in ollama.chat_stream([{"role": "user", "content": "hi"}])] == ["Partial"]
    assert ollama.last_finish_reason == "length"


@pytest.mark.asyncio
@respx.mock
async def test_stream_without_end_mark_or_expected_fields_raises_provider_error():
    # OpenAI SSE without [DONE]
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n')
    )
    with pytest.raises(ProviderError):
        [t async for t in LMStudioProvider("http://localhost:1234", "m").chat_stream([{"role": "user", "content": "hi"}])]

    # OpenAI SSE with [DONE] but no choices
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(200, text='data: {}\n\ndata: [DONE]\n\n')
    )
    with pytest.raises(ProviderError):
        [t async for t in LMStudioProvider("http://localhost:1234", "m").chat_stream([{"role": "user", "content": "hi"}])]

    # Ollama stream without done: true
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, text='{"message":{"content":"Hi"},"done":false}\n')
    )
    with pytest.raises(ProviderError):
        [t async for t in OllamaProvider("http://localhost:11434", "m").chat_stream([{"role": "user", "content": "hi"}])]

    # Ollama final frame missing message/content
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, text='{"done":true}\n')
    )
    with pytest.raises(ProviderError):
        [t async for t in OllamaProvider("http://localhost:11434", "m").chat_stream([{"role": "user", "content": "hi"}])]


@pytest.mark.asyncio
@respx.mock
async def test_stream_with_end_mark_and_no_finish_reason_counts_as_complete():
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"Done"}}]}\n\ndata: [DONE]\n\n',
        )
    )
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            text='{"message":{"content":"Done"},"done":true}\n',
        )
    )
    lm = LMStudioProvider("http://localhost:1234", "m")
    assert [t async for t in lm.chat_stream([{"role": "user", "content": "hi"}])] == ["Done"]
    assert lm.last_finish_reason is None

    ollama = OllamaProvider("http://localhost:11434", "m")
    assert [t async for t in ollama.chat_stream([{"role": "user", "content": "hi"}])] == ["Done"]
    assert ollama.last_finish_reason is None


@pytest.mark.asyncio
@respx.mock
async def test_stream_with_a_finish_reason_and_no_end_mark_counts_as_complete():
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"Done"},"finish_reason":"stop"}]}\n\n'
        )
    )
    lm = LMStudioProvider("http://localhost:1234", "m")
    assert [t async for t in lm.chat_stream([{"role": "user", "content": "hi"}])] == ["Done"]
    assert lm.last_finish_reason == "stop"


@pytest.mark.asyncio
@respx.mock
async def test_an_empty_finish_reason_does_not_end_a_stream():
    respx.post("http://localhost:1234/v1/chat/completions").mock(
        return_value=httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Half"},"finish_reason":""}]}\n\n')
    )
    with pytest.raises(ProviderError):
        [t async for t in LMStudioProvider("http://localhost:1234", "m").chat_stream([{"role": "user", "content": "hi"}])]


@pytest.mark.asyncio
@respx.mock
async def test_ollamas_last_line_may_leave_out_the_message_after_text():
    respx.post("http://localhost:11434/api/chat").mock(
        return_value=httpx.Response(200, text='{"message":{"content":"Hi"},"done":false}\n{"done":true,"done_reason":"stop"}\n')
    )
    ollama = OllamaProvider("http://localhost:11434", "m")
    assert [t async for t in ollama.chat_stream([{"role": "user", "content": "hi"}])] == ["Hi"]
