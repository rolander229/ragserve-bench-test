"""Direct tests for gRPC servicer protocol mapping."""

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock

import grpc
import numpy as np
import pytest

from src.rpc.generated.ragbench.v1 import services_pb2
from src.rpc.servers import (
    EmbeddingServicer,
    GenerationServicer,
    HealthServicer,
    RetrievalServicer,
)
from src.serving.generation import DisabledGenerationAdapter, GenerationResult


@pytest.mark.asyncio
async def test_servicers_map_core_values():
    rpc_context = AsyncMock()
    embedding = MagicMock()
    embedding.encode_queries.return_value = np.asarray([[0.1, 0.2]])
    embedded = await EmbeddingServicer(embedding).Embed(
        services_pb2.EmbedRequest(inputs=["query"], role="query"), rpc_context
    )

    store = MagicMock()
    store.search.return_value = [
        {"id": 1, "score": 0.9, "source": "a", "modality": "text", "metadata": {}}
    ]
    retrieved = await RetrievalServicer(store).Retrieve(
        services_pb2.RetrieveRequest(
            query_embedding=services_pb2.Vector(values=[0.1, 0.2]), top_k=1
        ),
        rpc_context,
    )

    generator = MagicMock()
    generator.generate = AsyncMock(
        return_value=GenerationResult("answer", "fake", {})
    )
    generated = await GenerationServicer(generator).Generate(
        services_pb2.GenerateRequest(query="q", assembled_context="c"),
        rpc_context,
    )
    health = await HealthServicer("test").Check(
        services_pb2.HealthRequest(), rpc_context
    )

    assert list(embedded.embeddings[0].values) == pytest.approx([0.1, 0.2])
    assert retrieved.candidates[0].source == "a"
    assert generated.answer == "answer"
    assert health.status == "SERVING"


@pytest.mark.asyncio
async def test_health_servicer_rejects_unready_dependency():
    dependency = MagicMock()
    dependency.is_ready.return_value = False
    context = MagicMock()
    context.abort = AsyncMock()

    await HealthServicer("retrieval", dependency).Check(
        services_pb2.HealthRequest(), context
    )

    context.abort.assert_awaited_once_with(
        grpc.StatusCode.UNAVAILABLE, "retrieval is not ready"
    )
    context.set_trailing_metadata.assert_called_once_with(
        (
            ("ragbench-error-code", "backend_unavailable"),
            ("ragbench-error-retryable", "true"),
        )
    )


@pytest.mark.asyncio
async def test_generation_health_rejects_disabled_adapter():
    context = MagicMock()
    context.abort = AsyncMock()

    await HealthServicer("generation", DisabledGenerationAdapter()).Check(
        services_pb2.HealthRequest(), context
    )

    context.abort.assert_awaited_once_with(
        grpc.StatusCode.UNAVAILABLE, "generation is not ready"
    )


@pytest.mark.asyncio
async def test_retrieval_servicer_upserts_and_deletes():
    store = MagicMock()
    store.insert.return_value = [1]
    store.delete_by_document_id.return_value = 2
    store.get_collection_stats.return_value = {"row_count": 1}
    servicer = RetrievalServicer(store)
    context = AsyncMock()

    inserted = await servicer.Upsert(
        services_pb2.UpsertRequest(
            records=[
                services_pb2.VectorRecord(
                    vector=services_pb2.Vector(values=[0.1]),
                    source="a",
                    modality="text",
                    metadata_json='{"document_id":"doc"}',
                )
            ]
        ),
        context,
    )
    deleted = await servicer.DeleteDocument(
        services_pb2.DeleteDocumentRequest(document_id="doc"), context
    )
    stats = await servicer.CollectionStats(
        services_pb2.CollectionStatsRequest(), context
    )

    assert inserted.inserted == 1
    assert deleted.deleted == 2
    assert json.loads(stats.stats_json) == {"row_count": 1}


@pytest.mark.asyncio
async def test_retrieval_servicer_rejects_unknown_modality():
    context = MagicMock()
    context.abort = AsyncMock()

    await RetrievalServicer(MagicMock()).Retrieve(
        services_pb2.RetrieveRequest(
            query_embedding=services_pb2.Vector(values=[0.1]),
            top_k=1,
            modality_filter='text" or id > 0',
        ),
        context,
    )

    context.abort.assert_awaited_once_with(
        grpc.StatusCode.INVALID_ARGUMENT,
        "Unsupported modality filter",
    )
    context.set_trailing_metadata.assert_called_once_with(
        (
            ("ragbench-error-code", "invalid_argument"),
            ("ragbench-error-retryable", "false"),
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("servicer", "method", "rpc_request", "message"),
    [
        (
            EmbeddingServicer(MagicMock()),
            "Embed",
            services_pb2.EmbedRequest(role="unknown", inputs=["text"]),
            "Embedding role must be query or document",
        ),
        (
            RetrievalServicer(MagicMock()),
            "Retrieve",
            services_pb2.RetrieveRequest(top_k=1),
            "Query embedding must not be empty",
        ),
        (
            RetrievalServicer(MagicMock()),
            "Upsert",
            services_pb2.UpsertRequest(),
            "Upsert records must not be empty",
        ),
        (
            RetrievalServicer(MagicMock()),
            "DeleteDocument",
            services_pb2.DeleteDocumentRequest(),
            "document_id must not be empty",
        ),
        (
            GenerationServicer(MagicMock()),
            "Generate",
            services_pb2.GenerateRequest(),
            "Generation query must not be empty",
        ),
    ],
)
async def test_servicers_reject_invalid_requests(
    servicer, method, rpc_request, message
):
    context = MagicMock()
    context.abort = AsyncMock()

    await getattr(servicer, method)(rpc_request, context)

    context.abort.assert_awaited_once_with(grpc.StatusCode.INVALID_ARGUMENT, message)
    context.set_trailing_metadata.assert_called_once_with(
        (
            ("ragbench-error-code", "invalid_argument"),
            ("ragbench-error-retryable", "false"),
        )
    )


@pytest.mark.asyncio
async def test_generation_stream_maps_domain_error_detail():
    generator = MagicMock()

    async def stream(**kwargs):
        from src.core.errors import BackendUnavailable

        yield "partial"
        raise BackendUnavailable("upstream unavailable")

    generator.stream = stream
    chunks = [
        chunk
        async for chunk in GenerationServicer(generator).GenerateStream(
            services_pb2.GenerateRequest(query="q", assembled_context="c"),
            AsyncMock(),
        )
    ]

    assert chunks[0].text == "partial"
    assert chunks[1].error.code == "backend_unavailable"
    assert chunks[1].error.retryable is True
    assert chunks[1].done is True


@pytest.mark.asyncio
async def test_embedding_servicer_batches_concurrent_queries():
    embedding = MagicMock()
    embedding.encode_queries.side_effect = lambda inputs: [
        [float(index)] for index, _ in enumerate(inputs)
    ]
    servicer = EmbeddingServicer(embedding, batch_wait_ms=20)
    context = AsyncMock()
    try:
        first, second = await asyncio.gather(
            servicer.Embed(
                services_pb2.EmbedRequest(inputs=["first"], role="query"),
                context,
            ),
            servicer.Embed(
                services_pb2.EmbedRequest(inputs=["second"], role="query"),
                context,
            ),
        )
    finally:
        await servicer.close()

    embedding.encode_queries.assert_called_once_with(["first", "second"])
    assert list(first.embeddings[0].values) == [0.0]
    assert list(second.embeddings[0].values) == [1.0]


@pytest.mark.asyncio
async def test_embedding_servicer_separates_query_and_document_queues():
    embedding = MagicMock()
    embedding.encode_queries.return_value = [[0.1]]
    embedding.encode_documents.return_value = [[0.2]]
    servicer = EmbeddingServicer(embedding, batch_wait_ms=1)
    context = AsyncMock()
    try:
        query, document = await asyncio.gather(
            servicer.Embed(
                services_pb2.EmbedRequest(inputs=["query"], role="query"),
                context,
            ),
            servicer.Embed(
                services_pb2.EmbedRequest(
                    inputs=["document"], role="document"
                ),
                context,
            ),
        )
    finally:
        await servicer.close()

    embedding.encode_queries.assert_called_once_with(["query"])
    embedding.encode_documents.assert_called_once_with(["document"])
    assert list(query.embeddings[0].values) == pytest.approx([0.1])
    assert list(document.embeddings[0].values) == pytest.approx([0.2])


def test_embedding_servicer_splits_concurrency_between_roles():
    """两个 role 的并发额度之和保持等于 max_concurrency。"""
    servicer = EmbeddingServicer(MagicMock(), max_concurrency=4)
    assert servicer.concurrency == {"query": 1, "document": 3}

    explicit = EmbeddingServicer(
        MagicMock(), max_concurrency=4, query_concurrency=2, document_concurrency=2
    )
    assert explicit.concurrency == {"query": 2, "document": 2}


def test_embedding_servicer_rejects_non_positive_concurrency():
    with pytest.raises(ValueError, match="concurrency must be positive"):
        EmbeddingServicer(MagicMock(), query_concurrency=0)
    with pytest.raises(ValueError, match="concurrency must be positive"):
        EmbeddingServicer(MagicMock(), document_concurrency=0)


@pytest.mark.asyncio
async def test_query_is_not_blocked_by_a_slow_document_batch():
    """文档批占满自己的额度时，查询必须仍能立刻返回。

    这里刻意用 max_concurrency=1：拆分之前两个 role 共用一个全局信号量，
    文档批会把它占满，查询只能排队等文档编码完。

    ``max_batch_size=1`` 让每个请求自成一批，避开内层批量累积——
    那条路径在 Python 3.10 上会因为 ``asyncio.TimeoutError`` 与内建
    ``TimeoutError`` 不是同一个类而让 worker 任务提前退出（见 issues）。
    """
    document_started = threading.Event()
    release_document = threading.Event()

    def encode_documents(inputs):
        document_started.set()
        release_document.wait(timeout=10)
        return [[0.2] for _ in inputs]

    embedding = MagicMock()
    embedding.encode_documents.side_effect = encode_documents
    embedding.encode_queries.return_value = [[0.1]]
    servicer = EmbeddingServicer(
        embedding, max_concurrency=1, max_batch_size=1, batch_wait_ms=1
    )
    context = AsyncMock()
    document_task = asyncio.create_task(
        servicer.Embed(
            services_pb2.EmbedRequest(inputs=["document"], role="document"),
            context,
        )
    )
    try:
        assert await asyncio.to_thread(document_started.wait, 5)
        query = await asyncio.wait_for(
            servicer.Embed(
                services_pb2.EmbedRequest(inputs=["query"], role="query"),
                context,
            ),
            timeout=2,
        )
        assert list(query.embeddings[0].values) == pytest.approx([0.1])
        embedding.encode_queries.assert_called_once_with(["query"])
    finally:
        release_document.set()
        await asyncio.gather(document_task, return_exceptions=True)
        await servicer.close()


@pytest.mark.asyncio
async def test_embedding_worker_survives_an_expired_batch_wait():
    """批量累积等待超时不能打死 worker。

    ``asyncio.wait_for`` 抛的是 ``asyncio.TimeoutError``；在 Python 3.10 上它
    和内建 ``TimeoutError`` 不是同一个类，裸 ``except TimeoutError`` 会漏掉它，
    异常逃出 ``_batch_loop`` 后请求的 future 永远不 resolve（表现为请求挂死）。
    """
    embedding = MagicMock()
    embedding.encode_queries.return_value = [[0.1]]
    servicer = EmbeddingServicer(embedding, batch_wait_ms=5)
    context = AsyncMock()
    try:
        first = await asyncio.wait_for(
            servicer.Embed(
                services_pb2.EmbedRequest(inputs=["first"], role="query"), context
            ),
            timeout=2,
        )
        assert list(first.embeddings[0].values) == pytest.approx([0.1])
        # 空队列等待超时之后 worker 必须还在，才能继续服务下一个请求。
        assert not servicer.workers["query"].done()
        second = await asyncio.wait_for(
            servicer.Embed(
                services_pb2.EmbedRequest(inputs=["second"], role="query"), context
            ),
            timeout=2,
        )
        assert list(second.embeddings[0].values) == pytest.approx([0.1])
    finally:
        await servicer.close()


@pytest.mark.asyncio
async def test_embedding_servicer_rejects_request_larger_than_batch_limit():
    embedding = MagicMock()
    context = MagicMock()
    context.abort = AsyncMock()
    servicer = EmbeddingServicer(embedding, max_batch_size=1)

    await servicer.Embed(
        services_pb2.EmbedRequest(
            inputs=["first", "second"], role="query"
        ),
        context,
    )

    context.abort.assert_awaited_once_with(
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        "Embedding request contains 2 inputs; maximum is 1",
    )
    context.set_trailing_metadata.assert_called_once_with(
        (
            ("ragbench-error-code", "resource_exhausted"),
            ("ragbench-error-retryable", "true"),
        )
    )
    embedding.encode_queries.assert_not_called()
