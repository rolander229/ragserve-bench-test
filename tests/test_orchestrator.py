"""Tests for the protocol-independent query orchestrator."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.core import ExecutionContext, QueryOrchestrator
from src.core.errors import DeadlineExceeded, RequestCancelled
from src.serving.generation import GenerationResult


@pytest.mark.asyncio
async def test_orchestrator_executes_local_pipeline():
    embedder = MagicMock()
    embedder.encode_queries = AsyncMock(return_value=[[0.1, 0.2]])
    retriever = MagicMock()
    retriever.search = AsyncMock(return_value=[
        {
            "id": 7,
            "score": 0.9,
            "source": "source.txt",
            "modality": "text_chunk",
            "metadata": {"chunk": 1},
        }
    ])
    generator = MagicMock()
    generator.generate = AsyncMock(
        return_value=GenerationResult("answer", "fake", {"total_tokens": 2})
    )
    context = ExecutionContext(request_id="request", trace_id="trace")

    result = await QueryOrchestrator(embedder, retriever, generator).execute(
        "question", top_k=3, context=context
    )

    assert result.context is context
    assert result.answer == "answer"
    assert result.candidates[0].id == 7
    generator.generate.assert_awaited_once_with(
        query="question", context="source.txt"
    )
    assert set(result.context.timings_ms) == {
        "embedding",
        "retrieval",
        "generation",
        "total",
    }


@pytest.mark.asyncio
async def test_orchestrator_rejects_expired_deadline():
    context = ExecutionContext(deadline_at=0)

    with pytest.raises(DeadlineExceeded):
        await QueryOrchestrator(MagicMock(), MagicMock(), MagicMock()).execute(
            "question", context=context
        )


@pytest.mark.asyncio
async def test_orchestrator_rejects_cancelled_context():
    context = ExecutionContext()
    context.cancel()

    with pytest.raises(RequestCancelled):
        await QueryOrchestrator(MagicMock(), MagicMock(), MagicMock()).execute(
            "question", context=context
        )


@pytest.mark.asyncio
async def test_orchestrator_retrieves_ten_candidates_before_reranking():
    embedder = MagicMock()
    embedder.encode_queries = AsyncMock(return_value=[[0.1]])
    retriever = MagicMock()
    retriever.search = AsyncMock(
        return_value=[
            {
                "id": 1,
                "score": 0.5,
                "source": "source.txt",
                "modality": "text_chunk",
                "metadata": {"content": "context"},
            }
        ]
    )
    reranker = MagicMock()
    reranker.rerank = AsyncMock(
        side_effect=lambda _query, candidates, _top_k: candidates
    )

    await QueryOrchestrator(
        embedder, retriever, MagicMock(), reranker
    ).retrieve("question", top_k=1)

    retriever.search.assert_awaited_once_with(
        [0.1], top_k=10, filter_expr=None
    )
    reranker.rerank.assert_awaited_once()


@pytest.mark.asyncio
async def test_orchestrator_keeps_candidate_pool_separate_from_citations():
    embedder = MagicMock()
    embedder.encode_queries = AsyncMock(return_value=[[0.1]])
    retriever = MagicMock()
    retriever.search = AsyncMock(
        return_value=[
            {
                "id": index,
                "score": 1.0 - index / 10,
                "source": f"source-{index}.txt",
                "modality": "text_chunk",
                "metadata": {"content": f"content-{index}"},
            }
            for index in range(1, 4)
        ]
    )
    reranker = MagicMock()

    async def rerank(_query, candidates, _top_k):
        return list(reversed(candidates))

    reranker.rerank = AsyncMock(side_effect=rerank)

    result = await QueryOrchestrator(
        embedder,
        retriever,
        MagicMock(),
        reranker,
        reranker_candidate_k=3,
    ).retrieve("question", top_k=1)

    assert [candidate.id for candidate in result.candidates] == [1, 2, 3]
    assert [candidate.id for candidate in result.citations] == [3]
    retriever.search.assert_awaited_once_with(
        [0.1], top_k=3, filter_expr=None
    )


@pytest.mark.asyncio
async def test_orchestrator_streams_protocol_neutral_pipeline_events():
    embedder = MagicMock()
    embedder.encode_queries = AsyncMock(return_value=[[0.1]])
    retriever = MagicMock()
    retriever.search = AsyncMock(
        return_value=[
            {
                "id": 1,
                "score": 0.9,
                "source": "source.txt",
                "modality": "text_chunk",
                "metadata": {"content": "context"},
            }
        ]
    )

    class StreamingGenerator:
        async def stream(self, *, query, context):
            assert query == "question"
            assert context == "context"
            yield "first"
            yield "second"

    context = ExecutionContext(request_id="request", trace_id="trace")
    events = [
        event
        async for event in QueryOrchestrator(
            embedder, retriever, StreamingGenerator()
        ).stream("question", context=context)
    ]

    assert [event.kind for event in events] == [
        "citations",
        "token",
        "token",
        "done",
    ]
    assert events[0].candidates[0].source == "source.txt"
    assert [event.text for event in events[1:3]] == ["first", "second"]
    assert set(context.timings_ms) == {
        "embedding",
        "retrieval",
        "generation",
        "total",
    }


@pytest.mark.asyncio
async def test_video_parts_reach_the_embedder_as_a_frame_sequence():
    """视频 part 必须以 VideoFrames 出手，否则会被当成融合项落到 composite 副本上。"""
    from PIL import Image

    from src.core.contracts import ContentPart, QueryInput
    from src.embedding.modality import VideoFrames, infer_modality

    embedder = MagicMock()
    embedder.encode_queries = AsyncMock(return_value=[[0.1, 0.2]])
    retriever = MagicMock()
    retriever.search = AsyncMock(return_value=[])
    query = QueryInput.from_parts(
        [ContentPart("video", tuple(Image.new("RGB", (2, 2)) for _ in range(3)))]
    )

    await QueryOrchestrator(embedder, retriever, MagicMock()).retrieve(
        query, top_k=3, context=ExecutionContext(request_id="r", trace_id="t")
    )

    sent = embedder.encode_queries.await_args.args[0]
    assert len(sent) == 1
    assert isinstance(sent[0], VideoFrames)
    assert len(sent[0]) == 3
    assert infer_modality(sent[0]) == "video"
