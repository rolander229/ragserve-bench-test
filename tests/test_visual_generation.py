"""Exercise original visual evidence through orchestrators, HTTP and real gRPC transport."""

import asyncio
import io
import json
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from PIL import Image

from src.core.contracts import ContentPart, ExecutionContext, QueryInput
from src.core.errors import GenerationTimeout, InvalidArgument, ResourceExhausted, StorageError
from src.core.generation_media import image_data_url, image_url_bytes, build_generation_evidence
from src.core.multihop import MultiHopOrchestrator
from src.core.orchestrator import QueryOrchestrator
from src.rpc.clients import GrpcGenerator
from src.rpc.servers import create_server
from src.serving.generation import GenerationResult, OpenAICompatibleAdapter


def pipeline():
    embedder = MagicMock(encode_queries=AsyncMock(return_value=[[0.1]]))
    hits = [{"id": i, "score": 1 / i, "source": f"picture-{i}.png", "modality": "image",
             "metadata": {"caption": "caption cannot answer the question"}} for i in (1, 2)]
    retriever = MagicMock(search=AsyncMock(return_value=hits))
    loader = MagicMock()
    loader.load.return_value = Image.new("RGB", (12, 12), "red")
    return embedder, retriever, loader


def adapter_with_capture(*, streaming=False):
    payloads = []
    def handler(request):
        payloads.append(json.loads(request.content))
        if streaming:
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"red"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "red"}}]})
    return OpenAICompatibleAdapter("http://test", "vision", transport=httpx.MockTransport(handler)), payloads


@pytest.mark.asyncio
@pytest.mark.parametrize("rounds", [1, 2])
async def test_single_and_multihop_only_send_final_selected_images(rounds):
    embedder, retriever, loader = pipeline()
    adapter, payloads = adapter_with_capture()
    result = await MultiHopOrchestrator(embedder, retriever, adapter, visual_loader=loader,
        generation_enable_vision=True).execute("What colour?", top_k=1, max_rounds=rounds)
    assert result.answer == "red"
    assert [c.id for c in result.citations] == [1]
    assert len(payloads) == 1  # planner stub; one final generation
    content = payloads[0]["messages"][0]["content"]
    assert "candidate id=1" in content[0]["text"]
    assert len(content) == 2
    pixels = Image.open(io.BytesIO(image_url_bytes(content[1]["image_url"]["url"])))
    assert pixels.getpixel((0, 0)) == (255, 0, 0)
    assert loader.load.call_count == 1
    assert "generation.media" in result.context.backend_timings_ms


@pytest.mark.asyncio
async def test_stream_preserves_query_and_retrieved_image_order():
    embedder, retriever, loader = pipeline()
    adapter, payloads = adapter_with_capture(streaming=True)
    query = QueryInput.from_parts([ContentPart("text", "Compare colours"),
                                  ContentPart("image", Image.new("RGB", (12, 12), "blue"))])
    events = [e async for e in QueryOrchestrator(embedder, retriever, adapter,
        generation_enable_vision=True, visual_loader=loader).stream(query, top_k=1)]
    assert any(e.text == "red" for e in events)
    content = payloads[0]["messages"][0]["content"]
    assert "user query part 2" in content[0]["text"]
    assert len(content) == 3 and payloads[0]["stream"] is True
    assert Image.open(io.BytesIO(image_url_bytes(content[1]["image_url"]["url"]))).getpixel((0, 0)) == (0, 0, 255)


@pytest.mark.asyncio
async def test_image_loading_failure_is_visible_and_prevents_generation():
    embedder, retriever, loader = pipeline()
    adapter, payloads = adapter_with_capture()
    loader.load.side_effect = StorageError("missing object")
    execution = ExecutionContext()
    with pytest.raises(StorageError):
        await QueryOrchestrator(embedder, retriever, adapter, visual_loader=loader,
            generation_enable_vision=True).execute("colour?", top_k=1, context=execution)
    assert payloads == []
    assert execution.stage_results["generation"].ok is False
    assert any(e["operation"] == "generation.media" for e in execution.backend_errors)


@pytest.mark.asyncio
async def test_text_only_adapter_cannot_silently_drop_images():
    class TextOnly:
        async def generate(self, *, query, context):
            raise AssertionError("must not call a text-only backend")
    embedder, retriever, loader = pipeline()
    with pytest.raises(InvalidArgument, match="image inputs"):
        await QueryOrchestrator(embedder, retriever, TextOnly(), visual_loader=loader,
            generation_enable_vision=True).execute("colour?", top_k=1)


@pytest.mark.asyncio
async def test_media_preparation_shares_query_deadline():
    embedder, retriever, loader = pipeline()
    adapter, payloads = adapter_with_capture()
    orchestrator = QueryOrchestrator(embedder, retriever, adapter, visual_loader=loader,
                                    generation_enable_vision=True)
    async def blocked(*args):
        await asyncio.sleep(10)
    orchestrator._generation_inputs = blocked
    with pytest.raises(GenerationTimeout):
        await orchestrator.execute("colour?", top_k=1, context=ExecutionContext.with_timeout(50))
    assert payloads == []


@pytest.mark.asyncio
async def test_stream_image_loading_is_bounded_by_deadline():
    embedder, retriever, loader = pipeline()
    adapter, payloads = adapter_with_capture(streaming=True)
    def delayed_load(candidate):
        time.sleep(0.2)
        return Image.new("RGB", (12, 12))
    loader.load.side_effect = delayed_load
    execution = ExecutionContext.with_timeout(50)
    started = time.perf_counter()
    with pytest.raises(GenerationTimeout):
        async for _ in QueryOrchestrator(embedder, retriever, adapter,
            generation_enable_vision=True, visual_loader=loader).stream("colour?", top_k=1, context=execution):
            pass
    assert time.perf_counter() - started < 0.15
    assert not payloads
    assert execution.backend_errors[-1]["code"] == "generation_timeout"


@pytest.mark.asyncio
async def test_bound_grpc_generation_transports_images_in_both_modes():
    adapter, payloads = adapter_with_capture()
    server = await create_server(generation=adapter)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    client = GrpcGenerator(f"127.0.0.1:{port}")
    url = image_data_url(Image.new("RGB", (8, 8), "green"))
    try:
        result = await client.bind(ExecutionContext()).generate(query="colour?", context="evidence", image_urls=[url])
        assert result.answer == "red"
        assert payloads[0]["messages"][0]["content"][1]["image_url"]["url"] == url
        # Explicit ContentPart must retain bytes too, rather than a kind marker.
        await client.generate(query="colour?", context="", parts=[ContentPart("image", image_url_bytes(url))])
        assert payloads[1]["messages"][0]["content"][1]["image_url"]["url"] == url
        stream_adapter, stream_payloads = adapter_with_capture(streaming=True)
        adapter.transport = stream_adapter.transport
        tokens = [t async for t in client.bind(ExecutionContext()).stream(query="colour?", context="", image_urls=[url])]
        assert tokens == ["red"]
        assert stream_payloads[0]["messages"][0]["content"][1]["image_url"]["url"] == url
        with pytest.raises(InvalidArgument):
            await client.generate(query="colour?", context="", image_urls=["data:image/png;base64,not-base64"])
    finally:
        await client.close()
        await server.stop(None)


def test_image_count_limit_is_not_silent_truncation():
    query = QueryInput.from_parts([ContentPart("image", Image.new("RGB", (2, 2))) for _ in range(2)])
    with pytest.raises(ResourceExhausted, match="count"):
        build_generation_evidence(query, [], "", None, max_images=1)
