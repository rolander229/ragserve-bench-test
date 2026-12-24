"""In-process round-trip tests for gRPC adapters."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from PIL import Image

from src.core import ExecutionContext
from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    InvalidArgument,
    ModelError,
    RequestCancelled,
    ResourceExhausted,
    StorageError,
)
from src.rpc.clients import (
    GrpcEmbedder,
    GrpcGenerator,
    GrpcRetriever,
    check_target,
    check_target_reachable,
)
from src.rpc.servers import create_server
from src.serving.generation import DisabledGenerationAdapter, GenerationResult
from src.embedding.modality import VideoFrames


@pytest.mark.asyncio
async def test_disabled_generation_is_reachable_but_not_ready():
    server = await create_server(generation=DisabledGenerationAdapter())
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    target = f"127.0.0.1:{port}"
    try:
        await check_target_reachable(target)
        with pytest.raises(BackendUnavailable):
            await check_target(target)
    finally:
        await server.stop(None)


@pytest.mark.asyncio
async def test_grpc_services_round_trip():
    embedding = MagicMock()
    embedding.encode_queries.return_value = [[0.1, 0.2]]
    retrieval = MagicMock()
    retrieval.search.return_value = [
        {
            "id": 1,
            "score": 0.9,
            "source": "doc.txt",
            "modality": "text_chunk",
            "metadata": {"chunk": 0},
        }
    ]
    retrieval.get_collection_stats.return_value = {"row_count": 1}
    generation = MagicMock()

    async def generate(**kwargs):
        return GenerationResult("answer", "fake", {"total_tokens": 2})

    generation.generate = generate
    server = await create_server(
        embedding=embedding,
        retrieval=retrieval,
        generation=generation,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    context = ExecutionContext.with_timeout(5_000)
    embedder = GrpcEmbedder(f"127.0.0.1:{port}", context)
    retriever = GrpcRetriever(f"127.0.0.1:{port}", context)
    generator = GrpcGenerator(f"127.0.0.1:{port}", context)
    try:
        vectors = await embedder.encode_queries(["question"])
        hits = await retriever.search(vectors[0], top_k=5)
        stats = await retriever.get_collection_stats()
        result = await generator.generate(query="question", context="doc.txt")
    finally:
        await embedder.close()
        await retriever.close()
        await generator.close()
        await server.stop(None)

    assert len(vectors) == 1
    assert vectors[0] == pytest.approx([0.1, 0.2])
    assert hits[0]["metadata"] == {"chunk": 0}
    assert stats == {"row_count": 1}
    assert result.answer == "answer"


@pytest.mark.asyncio
async def test_grpc_embedding_accepts_image_queries():
    embedding = MagicMock()
    embedding.encode_queries.return_value = [[0.1, 0.2]]
    server = await create_server(embedding=embedding)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    embedder = GrpcEmbedder(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    try:
        vectors = await embedder.encode_queries(
            [Image.new("RGB", (2, 2), color="red")]
        )
    finally:
        await embedder.close()
        await server.stop(None)

    assert vectors[0] == pytest.approx([0.1, 0.2])
    embedded_image = embedding.encode_queries.call_args.args[0][0]
    assert isinstance(embedded_image, Image.Image)
    assert embedded_image.size == (2, 2)


@pytest.mark.asyncio
async def test_grpc_video_frames_route_to_the_video_replica():
    """VideoFrames 走 video 副本并按 (T,H,W,3) 编码；普通 tuple 仍是融合项。"""
    image_embedding = MagicMock()
    image_embedding.encode_queries.return_value = [[9.9, 9.9]]
    video_embedding = MagicMock()
    video_embedding.encode_queries.return_value = [[0.1, 0.2]]

    image_server = await create_server(
        embedding=image_embedding, embedding_modality="image"
    )
    video_server = await create_server(
        embedding=video_embedding, embedding_modality="video"
    )
    image_port = image_server.add_insecure_port("127.0.0.1:0")
    video_port = video_server.add_insecure_port("127.0.0.1:0")
    await image_server.start()
    await video_server.start()
    embedder = GrpcEmbedder(
        f"127.0.0.1:{image_port}",
        ExecutionContext.with_timeout(5_000),
        targets={"video": f"127.0.0.1:{video_port}"},
    )
    try:
        frames = VideoFrames(
            [Image.new("RGB", (2, 2), color="red") for _ in range(3)]
        )
        vectors = await embedder.encode_queries([frames])
    finally:
        await embedder.close()
        await image_server.stop(None)
        await video_server.stop(None)

    assert vectors[0] == pytest.approx([0.1, 0.2])
    image_embedding.encode_queries.assert_not_called()
    encoded = video_embedding.encode_queries.call_args.args[0][0]
    assert isinstance(encoded, np.ndarray)
    assert encoded.shape == (3, 2, 2, 3)


@pytest.mark.asyncio
async def test_embedding_deadline_propagates_across_grpc():
    embedding = MagicMock()

    def slow_encode(inputs):
        time.sleep(0.1)
        return [[0.1, 0.2] for _ in inputs]

    embedding.encode_queries.side_effect = slow_encode
    server = await create_server(embedding=embedding)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    embedder = GrpcEmbedder(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(20)
    )
    try:
        with pytest.raises(DeadlineExceeded):
            await embedder.encode_queries(["slow query"])
    finally:
        await embedder.close()
        await server.stop(None)


@pytest.mark.asyncio
async def test_invalid_argument_propagates_across_grpc():
    server = await create_server(retrieval=MagicMock())
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    retriever = GrpcRetriever(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    try:
        with pytest.raises(
            InvalidArgument, match="Unsupported modality"
        ) as caught:
            await retriever.search(
                [0.1, 0.2], filter_expr='modality == "unsupported"'
            )
    finally:
        await retriever.close()
        await server.stop(None)

    assert caught.value.code == "invalid_argument"
    assert caught.value.retryable is False


@pytest.mark.asyncio
async def test_model_error_detail_propagates_across_grpc():
    embedding = MagicMock()
    embedding.encode_queries.side_effect = RuntimeError("model crashed")
    server = await create_server(embedding=embedding)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    embedder = GrpcEmbedder(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    try:
        with pytest.raises(ModelError, match="model crashed") as caught:
            await embedder.encode_queries(["question"])
    finally:
        await embedder.close()
        await server.stop(None)

    assert caught.value.code == "model_error"
    assert caught.value.retryable is False


@pytest.mark.asyncio
async def test_storage_error_detail_propagates_across_grpc():
    retrieval = MagicMock()
    retrieval.search.side_effect = RuntimeError("milvus disconnected")
    server = await create_server(retrieval=retrieval)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    retriever = GrpcRetriever(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    try:
        with pytest.raises(StorageError, match="milvus disconnected") as caught:
            await retriever.search([0.1, 0.2], top_k=1)
    finally:
        await retriever.close()
        await server.stop(None)

    assert caught.value.retryable is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain_error", "expected_type"),
    [
        (ResourceExhausted("queue full"), ResourceExhausted),
        (RequestCancelled("request stopped"), RequestCancelled),
    ],
)
async def test_generation_domain_error_categories_propagate_across_grpc(
    domain_error, expected_type
):
    generation = MagicMock()
    generation.generate = AsyncMock(side_effect=domain_error)
    server = await create_server(generation=generation)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    generator = GrpcGenerator(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    try:
        with pytest.raises(expected_type, match=str(domain_error)):
            await generator.generate(query="q", context="c")
    finally:
        await generator.close()
        await server.stop(None)


@pytest.mark.asyncio
async def test_stream_error_detail_propagates_across_grpc():
    class FailingGenerator:
        async def stream(self, *, query, context):
            yield "partial"
            raise BackendUnavailable("upstream unavailable")

    server = await create_server(generation=FailingGenerator())
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    generator = GrpcGenerator(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    received = []
    try:
        with pytest.raises(BackendUnavailable, match="upstream unavailable"):
            async for token in generator.stream(query="q", context="c"):
                received.append(token)
    finally:
        await generator.close()
        await server.stop(None)

    assert received == ["partial"]


@pytest.mark.asyncio
async def test_generation_cancellation_reaches_server():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class SlowGenerator:
        async def generate(self, *, query, context):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    server = await create_server(generation=SlowGenerator())
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    generator = GrpcGenerator(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    call = asyncio.create_task(
        generator.generate(query="q", context="c")
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await asyncio.wait_for(cancelled.wait(), timeout=1)
    finally:
        await generator.close()
        await server.stop(None)


@pytest.mark.asyncio
async def test_generation_stream_early_close_reaches_server():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class SlowGenerator:
        async def stream(self, *, query, context):
            started.set()
            try:
                yield "first"
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    server = await create_server(generation=SlowGenerator())
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    generator = GrpcGenerator(
        f"127.0.0.1:{port}", ExecutionContext.with_timeout(5_000)
    )
    stream = generator.stream(query="q", context="c")
    try:
        assert await anext(stream) == "first"
        await asyncio.wait_for(started.wait(), timeout=1)
        await stream.aclose()
        await asyncio.wait_for(cancelled.wait(), timeout=1)
    finally:
        await generator.close()
        await server.stop(None)
