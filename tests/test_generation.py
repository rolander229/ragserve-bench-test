"""Tests for generation adapters."""

import asyncio
import json

import httpx
import pytest

from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    ModelError,
    InvalidArgument,
    ResourceExhausted,
)
from src.serving.generation import (
    DisabledGenerationAdapter,
    OpenAICompatibleAdapter,
)


@pytest.mark.asyncio
async def test_disabled_adapter_returns_deterministic_response():
    adapter = DisabledGenerationAdapter()

    result = await adapter.generate(query="question", context="context")

    assert result.model == "disabled"
    assert result.usage == {}


@pytest.mark.asyncio
async def test_openai_compatible_adapter_sends_chat_completion():
    body = {
        "model": "test-model",
        "choices": [{"message": {"content": "answer"}}],
        "usage": {"total_tokens": 10},
    }
    captured = None

    def handler(request):
        nonlocal captured
        captured = request
        return httpx.Response(200, json=body)

    adapter = OpenAICompatibleAdapter(
        "http://generation.example/",
        "test-model",
        "secret",
        transport=httpx.MockTransport(handler),
    )
    result = await adapter.generate(query="question", context="context")

    assert result.answer == "answer"
    assert result.usage == {"total_tokens": 10}
    assert str(captured.url) == (
        "http://generation.example/v1/chat/completions"
    )
    assert captured.headers["Authorization"] == "Bearer secret"
    assert captured.read().find(b'"stream":false') >= 0


@pytest.mark.asyncio
async def test_generation_inline_images_and_token_budget():
    payloads = []
    def handler(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]})
    adapter = OpenAICompatibleAdapter("http://test", "vision", transport=httpx.MockTransport(handler))
    await adapter.generate(query="what?", context="table", image_urls=["data:image/png;base64,aGVsbG8="], max_tokens=123)
    assert payloads[0]["max_tokens"] == 123
    assert payloads[0]["messages"][0]["content"][1]["type"] == "image_url"
    with pytest.raises(InvalidArgument, match="inline"):
        await adapter.generate(query="what?", context="", image_urls=["http://untrusted/image.png"])
    with pytest.raises(ResourceExhausted, match="count"):
        await adapter.generate(query="what?", context="", image_urls=["data:image/png;base64,x"] * 17)
    assert len(payloads) == 1


def test_openai_compatible_adapter_accepts_versioned_base_url():
    adapter = OpenAICompatibleAdapter(
        "http://generation.example/v1/", "test-model"
    )

    assert adapter.chat_completions_url == (
        "http://generation.example/v1/chat/completions"
    )


@pytest.mark.asyncio
async def test_openai_compatible_adapter_streams_tokens():
    content = (
        b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":" second"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=content)
    )
    adapter = OpenAICompatibleAdapter(
        "http://generation.example", "test-model", transport=transport
    )

    tokens = [
        token
        async for token in adapter.stream(query="question", context="context")
    ]

    assert tokens == ["first", " second"]


@pytest.mark.asyncio
async def test_stream_accepts_terminal_usage_event_and_rejects_invalid_empty_choices():
    content = (
        b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
        b'data: {"choices":[],"usage":{"total_tokens":10}}\n\n'
        b'data: [DONE]\n\n'
    )
    adapter = OpenAICompatibleAdapter("http://test", "vision", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, content=content)))
    assert [t async for t in adapter.stream(query="q", context="")] == ["answer"]
    adapter.transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b'data: {"choices":[]}\n\n'))
    with pytest.raises(ModelError, match="invalid stream"):
        _ = [t async for t in adapter.stream(query="q", context="")]


@pytest.mark.asyncio
async def test_generation_timeout_maps_to_domain_deadline():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    adapter = OpenAICompatibleAdapter(
        "http://generation.example",
        "test-model",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(DeadlineExceeded, match="timed out"):
        await adapter.generate(query="question", context="context")


@pytest.mark.asyncio
async def test_generation_retryable_status_maps_to_unavailable():
    adapter = OpenAICompatibleAdapter(
        "http://generation.example",
        "test-model",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(503, request=request)
        ),
    )

    with pytest.raises(BackendUnavailable, match="HTTP 503"):
        await adapter.generate(query="question", context="context")


@pytest.mark.asyncio
async def test_generation_rate_limit_maps_to_resource_exhausted():
    adapter = OpenAICompatibleAdapter(
        "http://generation.example",
        "test-model",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(429, request=request)
        ),
    )

    with pytest.raises(ResourceExhausted, match="HTTP 429") as caught:
        await adapter.generate(query="question", context="context")

    assert caught.value.retryable is True


@pytest.mark.asyncio
async def test_generation_client_error_maps_to_nonretryable_error():
    adapter = OpenAICompatibleAdapter(
        "http://generation.example",
        "test-model",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(400, request=request)
        ),
    )

    with pytest.raises(ModelError, match="HTTP 400") as caught:
        await adapter.generate(query="question", context="context")

    assert caught.value.code == "model_error"
    assert caught.value.retryable is False


@pytest.mark.asyncio
async def test_generation_invalid_response_maps_to_model_error():
    adapter = OpenAICompatibleAdapter(
        "http://generation.example",
        "test-model",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"choices": []})
        ),
    )

    with pytest.raises(ModelError, match="invalid response"):
        await adapter.generate(query="question", context="context")


@pytest.mark.asyncio
async def test_stream_cancellation_closes_upstream_response():
    started = asyncio.Event()
    closed = asyncio.Event()

    class BlockingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            started.set()
            await asyncio.Event().wait()
            yield b""

        async def aclose(self):
            closed.set()

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=BlockingStream())
    )
    adapter = OpenAICompatibleAdapter(
        "http://generation.example", "test-model", transport=transport
    )

    async def consume():
        return [
            token
            async for token in adapter.stream(query="question", context="context")
        ]

    task = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(closed.wait(), timeout=1)
