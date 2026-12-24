import io
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from src.core.contracts import Candidate
from src.rpc.generated.ragbench.v1 import services_pb2
from src.rpc.servers import RerankerServicer


class FakeReranker:
    model = "test-reranker"
    revision = "test-revision"

    async def rerank(self, query, candidates, top_k):
        assert top_k == 1
        assert candidates[0].metadata["content"] == "document"
        return [Candidate(
            id=candidates[0].id,
            score=0.91,
            source=candidates[0].source,
            modality=candidates[0].modality,
            metadata={"content": "document", "retrieval_score": candidates[0].score},
        )]


@pytest.mark.asyncio
async def test_reranker_servicer_maps_text_query_and_scores():
    context = MagicMock()
    context.abort = AsyncMock()
    request = services_pb2.RerankRequest(
        query=services_pb2.RerankQuery(text="question"),
        top_k=1,
        candidates=[services_pb2.RerankCandidate(
            id=7,
            source="doc.txt",
            modality="text_chunk",
            metadata_json='{"content":"document"}',
            retrieval_score=0.42,
        )],
    )

    response = await RerankerServicer(FakeReranker()).Rerank(request, context)

    assert response.model == "test-reranker"
    assert response.model_revision == "test-revision"
    assert response.candidates[0].rerank_score == pytest.approx(0.91)
    assert response.candidates[0].retrieval_score == pytest.approx(0.42)


@pytest.mark.asyncio
async def test_reranker_servicer_accepts_image_query():
    image = Image.new("RGB", (2, 2), "red")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    service = AsyncMock()
    service.rerank.return_value = []
    request = services_pb2.RerankRequest(
        query=services_pb2.RerankQuery(image_bytes=buffer.getvalue()),
        top_k=1,
        candidates=[services_pb2.RerankCandidate(id=1, retrieval_score=0.2)],
    )

    await RerankerServicer(service).Rerank(request, AsyncMock())
    assert service.rerank.await_args.args[1][0].id == 1
    assert service.rerank.await_args.args[0].mode == "RGB"


@pytest.mark.asyncio
async def test_reranker_servicer_rejects_invalid_top_k():
    context = MagicMock()
    context.abort = AsyncMock()
    request = services_pb2.RerankRequest(
        query=services_pb2.RerankQuery(text="question"),
        top_k=2,
        candidates=[services_pb2.RerankCandidate(id=1)],
    )

    await RerankerServicer(FakeReranker()).Rerank(request, context)

    context.abort.assert_awaited_once()


@pytest.mark.asyncio
async def test_grpc_reranker_client_round_trips_candidates():
    """客户端重排链路：候选转 proto 的辅助方法必须挂在 GrpcReranker 上。

    历史回归：_to_rerank_request_candidate 曾被挪进 GrpcMediaPreprocessor，
    导致远程重排在构造请求时抛 AttributeError，纯文本查询直接 500。
    """
    from src.rpc.clients import GrpcReranker

    client = GrpcReranker("127.0.0.1:1", timeout_seconds=1.0)

    async def fake_rerank(request, timeout=None):
        assert request.query.text == "question"
        assert request.candidates[0].id == 7
        assert request.candidates[0].modality == "text_chunk"
        return services_pb2.RerankResponse(
            model="test-reranker",
            model_revision="test-revision",
            elapsed_ms=12,
            candidates=[services_pb2.RerankedCandidate(
                id=7,
                source="doc.txt",
                modality="text_chunk",
                metadata_json='{"content":"document"}',
                retrieval_score=0.42,
                rerank_score=0.91,
                original_rank=0,
            )],
        )

    client.stub = MagicMock(Rerank=fake_rerank)
    try:
        ranked = await client.rerank(
            "question",
            [Candidate(
                id=7,
                score=0.42,
                source="doc.txt",
                modality="text_chunk",
                metadata={"content": "document"},
            )],
            1,
        )
    finally:
        await client.close()

    assert ranked[0].rerank_score == pytest.approx(0.91)
    assert ranked[0].retrieval_score == pytest.approx(0.42)


@pytest.mark.asyncio
async def test_grpc_reranker_multimodal_entry_accepts_text_query():
    """纯文本查询也会走 rerank_multimodal，入口必须能吃 str。"""
    from src.rpc.clients import GrpcReranker

    client = GrpcReranker("127.0.0.1:1", timeout_seconds=1.0)

    async def fake_rerank(request, timeout=None):
        assert request.query.text == "question"
        return services_pb2.RerankResponse(
            model="test-reranker",
            elapsed_ms=1,
            candidates=[services_pb2.RerankedCandidate(
                id=7,
                source="doc.txt",
                modality="text_chunk",
                metadata_json='{"content":"document"}',
                retrieval_score=0.42,
                rerank_score=0.91,
                original_rank=0,
            )],
        )

    client.stub = MagicMock(Rerank=fake_rerank)
    try:
        ranked = await client.rerank_multimodal(
            "question",
            [Candidate(
                id=7,
                score=0.42,
                source="doc.txt",
                modality="text_chunk",
                metadata={"content": "document"},
            )],
            1,
        )
    finally:
        await client.close()

    assert ranked[0].rerank_score == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_grpc_reranker_multimodal_entry_accepts_image_query():
    """/query/image 传进来的是解码后的 PIL 图片，入口也必须能吃。"""
    from src.rpc.clients import GrpcReranker

    image = Image.new("RGB", (32, 32), (1, 2, 3))
    client = GrpcReranker("127.0.0.1:1", timeout_seconds=1.0)

    async def fake_rerank(request, timeout=None):
        assert request.query.image_bytes
        assert Image.open(io.BytesIO(request.query.image_bytes)).size == (32, 32)
        return services_pb2.RerankResponse(
            model="test-reranker",
            elapsed_ms=1,
            candidates=[services_pb2.RerankedCandidate(
                id=11,
                source="doc/page-1.png",
                modality="pdf_page",
                metadata_json='{"derived_text":"page"}',
                retrieval_score=0.31,
                rerank_score=0.77,
                original_rank=0,
            )],
        )

    client.stub = MagicMock(Rerank=fake_rerank)
    try:
        ranked = await client.rerank_multimodal(
            image,
            [Candidate(
                id=11,
                score=0.31,
                source="doc/page-1.png",
                modality="pdf_page",
                metadata={"derived_text": "page"},
            )],
            1,
        )
    finally:
        await client.close()

    assert ranked[0].rerank_score == pytest.approx(0.77)
