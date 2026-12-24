"""Ingestion-side modality routing: one chunk -> one embedding replica."""

from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from PIL import Image

from src.core import ExecutionContext
from src.document_processor import ProcessedChunk
from src.embedding import modality as embedding_modalities
from src.ingestion.remote_worker import CHUNK_MODALITIES, RemoteIngestionWorker
from src.rpc.generated.ragbench.v1 import services_pb2

TARGETS = {
    embedding_modalities.TEXT: "embedding-text:50051",
    embedding_modalities.IMAGE: "embedding-image:50051",
    embedding_modalities.AUDIO: "embedding-audio:50051",
    embedding_modalities.VIDEO: "embedding-video:50051",
    embedding_modalities.COMPOSITE: "embedding-composite:50051",
}


class RecordingEmbeddingStub:
    """Records requests and tags every returned vector with its own identity."""

    def __init__(self, target: str, tag: float):
        self.target = target
        self.tag = tag
        self.requests: list[services_pb2.EmbedRequest] = []

    async def Embed(self, request, timeout):
        self.requests.append(request)
        count = len(request.typed_inputs) + len(request.part_groups)
        return services_pb2.EmbedResponse(
            embeddings=[
                services_pb2.Vector(values=[self.tag, float(index)])
                for index in range(count)
            ],
            model="jina-test",
            model_revision="rev-1",
            pipeline_revision="pipe-1",
        )


def make_worker(targets: dict[str, str] | None = None):
    """Build a worker wired to fake per-modality stubs (no channels involved)."""
    targets = dict(targets or TARGETS)
    worker = object.__new__(RemoteIngestionWorker)
    worker.embedding_target = targets[embedding_modalities.TEXT]
    worker.embedding_targets = targets
    entries: dict[str, tuple[object, RecordingEmbeddingStub]] = {}
    for modality, target in targets.items():
        entries.setdefault(
            target, (object(), RecordingEmbeddingStub(target, float(len(entries))))
        )
    worker._embedding_entries = entries
    worker.max_message_bytes = 32 * 1024 * 1024
    return worker, {target: entry[1] for target, entry in entries.items()}


def image_chunk(modality: str = "image") -> ProcessedChunk:
    return ProcessedChunk(Image.new("RGB", (4, 4)), modality)


@pytest.mark.asyncio
async def test_chunks_are_routed_to_their_own_modality_replica():
    worker, stubs = make_worker()
    chunks = [
        ProcessedChunk("hello world", "text"),
        image_chunk(),
        ProcessedChunk(np.zeros(1600, dtype=np.float32), "audio_segment"),
        ProcessedChunk(
            (Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4))), "video_segment"
        ),
    ]

    vectors, model, model_revision, pipeline_revision = await worker._embed_chunks(
        chunks, ExecutionContext()
    )

    assert model == "jina-test"
    assert model_revision == "rev-1"
    assert pipeline_revision == "pipe-1"
    # 每个模态恰好一个请求，且只落在自己的副本上。
    for modality, target in TARGETS.items():
        expected = 1 if modality != embedding_modalities.COMPOSITE else 0
        assert len(stubs[target].requests) == expected, modality
    # 向量按原下标拼回：调用方看到"一批进、一批出、顺序不变"。
    assert [vector.values[0] for vector in vectors] == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.asyncio
async def test_text_request_keeps_the_typed_input_contract():
    worker, stubs = make_worker()
    await worker._embed_chunks(
        [ProcessedChunk("hello", "text")], ExecutionContext()
    )
    request = stubs[TARGETS[embedding_modalities.TEXT]].requests[0]
    assert [item.text for item in request.typed_inputs] == ["hello"]
    assert request.role == "document"


@pytest.mark.asyncio
async def test_video_segment_is_sent_as_a_frame_group_not_a_composite():
    """视频段是一组帧，不是融合项：必须用整组 video part 表达。"""
    worker, stubs = make_worker()
    frames = tuple(Image.new("RGB", (4, 4)) for _ in range(3))
    await worker._embed_chunks(
        [ProcessedChunk(frames, "video_segment")], ExecutionContext()
    )
    video_request = stubs[TARGETS[embedding_modalities.VIDEO]].requests[0]
    assert not video_request.typed_inputs
    assert len(video_request.part_groups) == 1
    parts = video_request.part_groups[0].parts
    assert [part.kind for part in parts] == ["video"] * 3
    assert all(part.media_bytes[:8] == b"\x89PNG\r\n\x1a\n" for part in parts)
    # 融合副本不该被视频段顺带打进来。
    assert not stubs[TARGETS[embedding_modalities.COMPOSITE]].requests


@pytest.mark.asyncio
async def test_pdf_pages_share_the_image_replica():
    worker, stubs = make_worker()
    await worker._embed_chunks(
        [image_chunk(), image_chunk("pdf_page")], ExecutionContext()
    )
    image_requests = stubs[TARGETS[embedding_modalities.IMAGE]].requests
    assert len(image_requests) == 1
    assert len(image_requests[0].typed_inputs) == 2


@pytest.mark.asyncio
async def test_audio_segment_is_serialized_as_wav():
    worker, stubs = make_worker()
    await worker._embed_chunks(
        [ProcessedChunk(np.zeros(800, dtype=np.float32), "audio_segment")],
        ExecutionContext(),
    )
    payload = stubs[TARGETS[embedding_modalities.AUDIO]].requests[0].typed_inputs[0]
    assert payload.audio_bytes[:4] == b"RIFF"


@pytest.mark.asyncio
async def test_one_request_per_modality_even_when_the_batch_is_mixed():
    """混合批次拆成多个请求，但字节上限的收缩逻辑仍按整批生效。"""
    worker, stubs = make_worker()
    chunks = [
        ProcessedChunk("a", "text"),
        ProcessedChunk("b", "text"),
        image_chunk(),
    ]
    await worker._embed_chunks(chunks, ExecutionContext())
    text_request = stubs[TARGETS[embedding_modalities.TEXT]].requests[0]
    assert [item.text for item in text_request.typed_inputs] == ["a", "b"]
    assert len(stubs[TARGETS[embedding_modalities.IMAGE]].requests) == 1


@pytest.mark.asyncio
async def test_unsplit_deployment_uses_the_single_entry_point():
    """未拆分时所有模态回退到总入口，行为与拆分前完全一致。"""
    worker, _ = make_worker(
        {modality: "embedding:50051" for modality in CHUNK_MODALITIES.values()}
    )
    chunks = [ProcessedChunk("hello", "text"), image_chunk()]
    await worker._embed_chunks(chunks, ExecutionContext())
    entry = next(iter(worker._embedding_entries.values()))[1]
    assert len(entry.requests) == 2


@pytest.mark.asyncio
async def test_unknown_chunk_modality_is_rejected():
    worker, _ = make_worker()
    with pytest.raises(ValueError, match="Unsupported chunk modality"):
        await worker._embed_chunks(
            [ProcessedChunk("x", "hologram_segment")], ExecutionContext()
        )


@pytest.mark.asyncio
async def test_dependency_check_probes_every_distinct_replica():
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = AsyncMock()
    worker.repository.is_ready = lambda: True
    worker.object_store = AsyncMock()
    worker.object_store.is_ready = lambda: True
    worker.embedding_target = "embedding:50051"
    worker.embedding_targets = {
        **TARGETS,
        embedding_modalities.COMPOSITE: TARGETS[embedding_modalities.TEXT],
    }
    worker.retrieval_target = "retrieval:50052"

    with patch(
        "src.ingestion.remote_worker.check_target", new_callable=AsyncMock
    ) as check:
        await worker.check_dependencies()

    probed = [call.args[0] for call in check.await_args_list]
    # 去重后每个副本一次，最后是 retrieval。
    assert probed == [
        "embedding-text:50051",
        "embedding-image:50051",
        "embedding-audio:50051",
        "embedding-video:50051",
        "retrieval:50052",
    ]
