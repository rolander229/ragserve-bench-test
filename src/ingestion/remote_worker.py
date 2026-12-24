"""Persistent ingestion worker using remote embedding and retrieval services."""

from __future__ import annotations

import asyncio
import io
import json
import mimetypes
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar
from uuid import uuid4

import grpc
from PIL import Image

from src.core import ExecutionContext
from src.core.errors import JobLeaseLost
from src.document_processor import ImageProcessor, PDFProcessor, TextProcessor, AudioProcessor, VideoProcessor, ProcessedChunk
from src.embedding import modality as embedding_modalities
from src.ingestion.media_preprocess import MediaPreprocessService
from src.rpc.clients import check_target
from src.rpc.context import to_proto
from src.rpc.generated.ragbench.v1 import services_pb2, services_pb2_grpc

#: 文档处理器产出的 ``ProcessedChunk.modality`` -> embedding 副本模态。
#:
#: 这张表是摄取侧**唯一**的模态来源，而且是显式的。不能靠内容类型去猜：视频段的
#: content 是 ``tuple(PIL 帧)``，用 :func:`~src.embedding.modality.infer_modality`
#: 判定会落到 composite（模型把 tuple 当**一个**融合项），于是一段视频会被发到
#: 融合副本、按融合语义编码，得到和索引时不是一回事的向量。
CHUNK_MODALITIES: dict[str, str] = {
    "text": embedding_modalities.TEXT,
    "image": embedding_modalities.IMAGE,
    # PDF 页在模型侧就是一张图；``pdf_page`` 只是公开候选模态的标记。
    "pdf_page": embedding_modalities.IMAGE,
    "audio_segment": embedding_modalities.AUDIO,
    "video_segment": embedding_modalities.VIDEO,
}


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _image_array(value: Any):
    """Return ``value`` if it is a (H,W,3) image array, else ``None``."""
    import numpy as np

    if isinstance(value, np.ndarray) and value.ndim == 3:
        return value
    return None


def _audio_array(value: Any):
    """Return ``value`` if it is a 1-D waveform, else ``None``."""
    import numpy as np

    if isinstance(value, np.ndarray) and value.ndim == 1:
        return value
    return None


def _wav_bytes(samples: Any) -> bytes:
    """Serialize a waveform for the multimodal gRPC contract (16 kHz PCM)."""
    import numpy as np
    import soundfile as sf

    buffer = io.BytesIO()
    # 录制/解码出来的波形可能是 float64，统一转 float32：soundfile 按 dtype
    # 决定写到 WAV 的位深，float64 会被截成 16-bit 而丢掉动态范围。
    sf.write(
        buffer,
        np.asarray(samples, dtype=np.float32),
        16000,
        format="WAV",
        subtype="PCM_16",
    )
    return buffer.getvalue()


class RemoteIngestionWorker:
    # 单作业时限的类级默认值。__init__ 会用 settings 覆盖它，留在这里是为了让
    # object.__new__ 手工构造的实例（测试里常见）也有一个安全值，而不是 AttributeError。
    job_timeout_seconds: float = 120.0

    PROCESSORS: ClassVar[dict[str, str]] = {
        ".pdf": "pdf",
        ".txt": "text",
        ".md": "text",
        ".jpg": "image",
        ".jpeg": "image",
        ".png": "image",
        ".wav": "audio", ".mp3": "audio", ".flac": "audio", ".m4a": "audio",
        ".mp4": "video", ".mov": "video", ".mkv": "video", ".webm": "video",
    }

    def __init__(
        self,
        repository: Any,
        object_store: Any,
        embedding_target: str,
        retrieval_target: str,
        media_preprocess_target: str | None = None,
        *,
        embedding_targets: Mapping[str, str] | None = None,
        poll_seconds: float = 1.0,
        stale_after_seconds: int = 600,
        recovery_interval_seconds: float = 30.0,
        job_heartbeat_seconds: float = 30.0,
        rpc_batch_size: int = 8,
        max_message_bytes: int = 32 * 1024 * 1024,
        text_chunk_size: int = 512,
        text_chunk_overlap: int = 128,
        pdf_dpi: int = 200,
        media_segment_seconds: float = 10.0,
        media_overlap_seconds: float = 2.0,
        media_frames_per_segment: int = 8,
        media_sample_rate: int = 16000,
        media_max_audio_seconds: float = 600.0,
        media_max_video_seconds: float = 300.0,
        media_max_video_fps: float = 30.0,
        media_preprocess_timeout_seconds: float = 120.0,
        job_timeout_seconds: float = 120.0,
        media_preprocess_retries: int = 2,
        model_revision: str = "",
        pipeline_revision: str = "",
        embedding_model: str = "",
        worker_id: str | None = None,
    ):
        self.repository = repository
        self.object_store = object_store
        self.embedding_target = embedding_target
        self.retrieval_target = retrieval_target
        self.media_preprocess_target = media_preprocess_target or ""
        if media_preprocess_timeout_seconds <= 0:
            raise ValueError("media_preprocess_timeout_seconds must be positive")
        if media_preprocess_retries < 0:
            raise ValueError("media_preprocess_retries must not be negative")
        self.media_preprocess_timeout_seconds = float(media_preprocess_timeout_seconds)
        self.media_preprocess_retries = int(media_preprocess_retries)
        if job_timeout_seconds <= 0:
            raise ValueError("job_timeout_seconds must be positive")
        self.job_timeout_seconds = float(job_timeout_seconds)
        self.worker_id = worker_id or str(uuid4())
        self.max_message_bytes = int(max_message_bytes)
        options = [
            ("grpc.max_receive_message_length", self.max_message_bytes),
            ("grpc.max_send_message_length", self.max_message_bytes),
        ]
        self.embedding_channel = grpc.aio.insecure_channel(
            embedding_target, options=options
        )
        # 拆分后每个模态在自己的 Pod 上。没单独配的模态回退到总入口，所以拆分前
        # 的部署行为和这里完全一致（所有模态都指同一个 channel）。
        self.embedding_targets = {
            modality: (embedding_targets or {}).get(modality) or embedding_target
            for modality in embedding_modalities.SERVEABLE_MODALITIES
        }
        self.retrieval_channel = grpc.aio.insecure_channel(
            retrieval_target, options=options
        )
        self.embedding = services_pb2_grpc.EmbeddingServiceStub(
            self.embedding_channel
        )
        # 目标是按需开 channel 的：只有一个模态被拆分出去时，不应该为其余三个
        # 模态各建一条用不上的连接。
        self._embedding_entries: dict[str, tuple[Any, Any]] = {
            embedding_target: (self.embedding_channel, self.embedding)
        }
        self._embedding_options = options
        self.retrieval = services_pb2_grpc.RetrievalServiceStub(
            self.retrieval_channel
        )
        self.media_channel = None
        self.media_preprocess = None
        if self.media_preprocess_target:
            self.media_channel = grpc.aio.insecure_channel(self.media_preprocess_target, options=options)
            self.media_preprocess = services_pb2_grpc.MediaPreprocessServiceStub(self.media_channel)
        self.poll_seconds = poll_seconds
        self.stale_after_seconds = stale_after_seconds
        self.recovery_interval_seconds = recovery_interval_seconds
        self.job_heartbeat_seconds = job_heartbeat_seconds
        self.rpc_batch_size = rpc_batch_size
        self.model_revision = model_revision
        self.pipeline_revision = pipeline_revision
        self.embedding_model = embedding_model
        self.processors = {
            "pdf": PDFProcessor(dpi=pdf_dpi),
            "text": TextProcessor(
                chunk_size=text_chunk_size, overlap=text_chunk_overlap
            ),
            "image": ImageProcessor(),
            "audio": AudioProcessor(media_segment_seconds, media_overlap_seconds, media_sample_rate, media_max_audio_seconds),
            "video": VideoProcessor(media_segment_seconds, media_overlap_seconds, media_frames_per_segment, media_max_video_seconds, media_max_video_fps),
        }
        self.local_media_preprocess = MediaPreprocessService(
            pipeline_revision=pipeline_revision, model_revision=model_revision,
            audio_processor=self.processors["audio"], video_processor=self.processors["video"],
        )

    async def check_dependencies(self) -> None:
        """Fail startup unless persistence and downstream services are ready."""
        repository_ready, object_store_ready = await asyncio.gather(
            asyncio.to_thread(self.repository.is_ready),
            asyncio.to_thread(self.object_store.is_ready),
        )
        if not repository_ready:
            raise RuntimeError("Metadata repository is not ready")
        if not object_store_ready:
            raise RuntimeError("Object store is not ready")
        # 拆分后一个 worker 同时依赖多个 embedding 副本。目标是去重后的集合：
        # 未拆分的部署只有一个目标，不会被探两次。
        embedding_targets = dict.fromkeys(
            getattr(self, "embedding_targets", {}).values()
        ) or {self.embedding_target}
        for target in embedding_targets:
            await check_target(target)
        await check_target(self.retrieval_target)
        if getattr(self, "media_preprocess_target", ""):
            await check_target(self.media_preprocess_target)

    async def run_forever(
        self, stop_requested: asyncio.Event | None = None
    ) -> None:
        stop_requested = stop_requested or asyncio.Event()
        next_recovery = 0.0
        while not stop_requested.is_set():
            now = asyncio.get_running_loop().time()
            if now >= next_recovery:
                await asyncio.to_thread(
                    self.repository.recover_stale_jobs,
                    self.stale_after_seconds,
                )
                next_recovery = now + self.recovery_interval_seconds
            job = await asyncio.to_thread(
                self.repository.claim_pending_job, self.worker_id
            )
            if job is None:
                try:
                    await asyncio.wait_for(
                        stop_requested.wait(), timeout=self.poll_seconds
                    )
                except asyncio.TimeoutError:
                    pass
                continue
            await self.process(job)

    async def process(self, job) -> None:
        await asyncio.to_thread(
            self.repository.touch_job, job.id, self.worker_id
        )
        lease_stop = asyncio.Event()
        lease = asyncio.create_task(
            self._maintain_job_lease(job.id, lease_stop)
        )
        work = asyncio.create_task(self._process(job))
        try:
            done, _ = await asyncio.wait(
                {lease, work}, return_when=asyncio.FIRST_COMPLETED
            )
            if lease in done:
                await lease
                raise RuntimeError("Job lease stopped unexpectedly")
            await work
            current = await asyncio.to_thread(self.repository.get_job, job.id)
            if (
                current.status in {"pending", "running"}
                and current.lease_owner != self.worker_id
            ):
                raise JobLeaseLost(job.id)
            # The worker can finish a short RPC just before the heartbeat
            # task observes a lease takeover. Do not swallow that exception
            # merely because the business task completed first.
            if lease.done() and not lease.cancelled():
                lease_error = lease.exception()
                if lease_error is not None:
                    raise lease_error
        finally:
            lease_stop.set()
            if not work.done():
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
            await asyncio.gather(lease, return_exceptions=True)

    async def _maintain_job_lease(
        self, job_id: str, stop_requested: asyncio.Event
    ) -> None:
        while not stop_requested.is_set():
            await asyncio.to_thread(
                self.repository.touch_job, job_id, self.worker_id
            )
            try:
                await asyncio.wait_for(
                    stop_requested.wait(),
                    timeout=self.job_heartbeat_seconds,
                )
            except asyncio.TimeoutError:
                pass

    async def _update_job(self, job_id: str, status: str, **kwargs):
        return await asyncio.to_thread(
            self.repository.update_job,
            job_id,
            status,
            lease_owner=self.worker_id,
            **kwargs,
        )

    async def _process(self, job) -> None:
        try:
            if job.status == "cancelled":
                return
            if job.operation == "delete":
                context = self._execution_context()
                await self.retrieval.DeleteDocument(
                    services_pb2.DeleteDocumentRequest(
                        context=to_proto(context), document_id=job.document_id
                    ),
                    timeout=120,
                )
                current_job = await asyncio.to_thread(
                    self.repository.get_job, job.id
                )
                if current_job.status == "cancelled":
                    await asyncio.to_thread(
                        self.repository.update_document_status,
                        job.document_id,
                        "uploaded",
                    )
                    return
                await asyncio.to_thread(self.object_store.delete, job.object_path)
                finished = await self._update_job(
                    job.id, "completed", chunks=0
                )
                if finished.status == "completed":
                    await asyncio.to_thread(
                        self.repository.update_document_status,
                        job.document_id,
                        "deleted",
                    )
                return
            context = self._execution_context()
            await self.retrieval.DeleteDocument(
                services_pb2.DeleteDocumentRequest(
                    context=to_proto(context), document_id=job.document_id
                ),
                timeout=120,
            )
            if job.operation == "reindex":
                current_job = await asyncio.to_thread(
                    self.repository.get_job, job.id
                )
                if current_job.status == "cancelled":
                    await asyncio.to_thread(
                        self.repository.update_document_status,
                        job.document_id,
                        "uploaded",
                    )
                    return
            await asyncio.to_thread(
                self.repository.update_document_status,
                job.document_id,
                "processing",
            )
            with TemporaryDirectory() as directory:
                local_path = str(Path(directory) / Path(job.object_path).name)
                await asyncio.to_thread(
                    self.object_store.download, job.object_path, local_path
                )
                processor_name = self.PROCESSORS.get(Path(local_path).suffix.lower())
                if processor_name is None:
                    raise ValueError(f"Unsupported document: {local_path}")
                # All media-capable documents use the dedicated preprocessor
                # when configured.  Keeping image/PDF OCR and captioning in
                # this worker would both violate the lightweight ingestion
                # resource profile and leave remote deployments without the
                # derived text required by reranking/generation.
                if processor_name in {"audio", "video", "image", "pdf"} and getattr(self, "media_preprocess", None) is not None:
                    payload = Path(local_path).read_bytes()
                    max_message_bytes = int(getattr(self, "max_message_bytes", 32 * 1024 * 1024))
                    if len(payload) > max_message_bytes:
                        raise ValueError("Media preprocessing request exceeds the gRPC message limit")
                    guessed_mime = mimetypes.guess_type(local_path)[0]
                    if not guessed_mime:
                        guessed_mime = {
                            "audio": "audio/wav", "video": "video/mp4",
                            "image": "image/png", "pdf": "application/pdf",
                        }[processor_name]
                    request = services_pb2.MediaPreprocessRequest(
                            context=to_proto(context), media_bytes=payload,
                            mime_type=guessed_mime,
                            object_key=job.object_path, document_id=job.document_id,
                            pipeline_revision=self.pipeline_revision,
                        )
                    if request.ByteSize() > max_message_bytes:
                        raise ValueError("Media preprocessing request exceeds the gRPC message limit")
                    response = None
                    for attempt in range(self.media_preprocess_retries + 1):
                        try:
                            context.ensure_active()
                            request_timeout = self.media_preprocess_timeout_seconds
                            remaining = context.remaining_seconds()
                            if remaining is not None:
                                request_timeout = min(request_timeout, remaining)
                            response = await self.media_preprocess.Preprocess(
                                request, timeout=request_timeout
                            )
                            break
                        except asyncio.CancelledError:
                            context.cancel()
                            raise
                        except grpc.aio.AioRpcError as exc:
                            retryable_codes = {
                                grpc.StatusCode.UNAVAILABLE,
                                grpc.StatusCode.DEADLINE_EXCEEDED,
                                grpc.StatusCode.RESOURCE_EXHAUSTED,
                            }
                            if exc.code() not in retryable_codes or attempt >= self.media_preprocess_retries:
                                raise
                            await asyncio.sleep(min(2 ** attempt, 5))
                    assert response is not None
                    if self.pipeline_revision and response.pipeline_revision and response.pipeline_revision != self.pipeline_revision:
                        raise ValueError("Media preprocessing pipeline revision mismatch")
                    if self.model_revision and response.model_revision and response.model_revision != self.model_revision:
                        raise ValueError("Media preprocessing model revision mismatch")
                    import numpy as np
                    chunks = []
                    for item in response.chunks:
                        content = np.frombuffer(item.content_bytes, dtype=np.float32) if item.content_bytes else []
                        if item.frames:
                            frames = []
                            for payload in item.frames:
                                try:
                                    frames.append(Image.open(io.BytesIO(payload)).convert("RGB"))
                                except Exception:
                                    continue
                            if not frames:
                                raise ValueError("Media preprocessing returned no decodable frames")
                            content = tuple(frames)
                        elif item.representative_frame:
                            try:
                                frame = Image.open(io.BytesIO(item.representative_frame)).convert("RGB")
                                content = frame
                            except Exception as exc:
                                raise ValueError("Media preprocessing returned an invalid representative frame") from exc
                        if item.modality in {"audio_segment", "video_segment"}:
                            if content is None or (
                                isinstance(content, (list, tuple, bytes, bytearray))
                                and len(content) == 0
                            ) or (hasattr(content, "size") and int(content.size) == 0):
                                raise ValueError("Media preprocessing returned an empty segment")
                        chunks.append(ProcessedChunk(
                            content, item.modality, json.loads(item.metadata_json or "{}"),
                            document_id=job.document_id, segment_id=item.segment_id,
                            start_seconds=item.start_seconds, end_seconds=item.end_seconds,
                            derived_text=item.derived_text or None,
                            model_revision=response.model_revision,
                            pipeline_revision=response.pipeline_revision,
                            representative_frame=(
                                content[len(content) // 2]
                                if isinstance(content, tuple) and content
                                else content if isinstance(content, Image.Image) else None
                            ),
                        ))
                elif processor_name in {"audio", "video"}:
                    local_preprocess = getattr(self, "local_media_preprocess", None)
                    if local_preprocess is None:
                        # Object-constructed test/integration workers from
                        # older callers may only provide the legacy processor
                        # map. Preserve that contract while full workers use
                        # the shared media-preprocess service.
                        chunks = await asyncio.to_thread(
                            self.processors[processor_name].process, local_path
                        )
                    else:
                        chunks = await asyncio.to_thread(
                            lambda: local_preprocess.process(local_path, processor_name).chunks
                        )
                else:
                    chunks = await asyncio.to_thread(
                        self.processors[processor_name].process, local_path
                    )
                local_preprocess = getattr(self, "local_media_preprocess", None)
                if local_preprocess is not None and local_preprocess.vision is not None:
                    for chunk in chunks:
                        if chunk.modality in {"image", "pdf_page"} and chunk.derived_text is None:
                            chunk.derived_text = await asyncio.to_thread(
                                local_preprocess.vision, chunk.content
                            )
                for chunk in chunks:
                    # Legacy object-constructed workers do not have the
                    # shared preprocessor and historically allowed raw image
                    # locators. Fully initialized workers enforce derived
                    # text for every visual/audio segment.
                    requires_derived = chunk.modality in {"audio_segment", "video_segment"}
                    requires_derived = requires_derived or (
                        local_preprocess is not None
                        and chunk.modality in {"image", "pdf_page"}
                    )
                    if requires_derived and not (chunk.derived_text or chunk.metadata.get("derived_text")):
                        raise ValueError(
                            f"Derived text is required for {chunk.modality} segment"
                        )
                try:
                    await asyncio.to_thread(self.repository.update_stage, job.id, "embedding", lease_owner=self.worker_id)
                except AttributeError:
                    pass
                current_job = await asyncio.to_thread(
                    self.repository.get_job, job.id
                )
                if current_job.status == "cancelled":
                    await asyncio.to_thread(
                        self.repository.update_document_status,
                        job.document_id,
                        "uploaded",
                    )
                    return
                inserted = 0
                start = 0
                while start < len(chunks):
                    current_job = await asyncio.to_thread(
                        self.repository.get_job, job.id
                    )
                    if current_job.status == "cancelled":
                        if inserted:
                            await self.retrieval.DeleteDocument(
                                services_pb2.DeleteDocumentRequest(
                                    context=to_proto(context),
                                    document_id=job.document_id,
                                ),
                                timeout=120,
                            )
                        await asyncio.to_thread(
                            self.repository.update_document_status,
                            job.document_id,
                            "uploaded",
                        )
                        return
                    selected = chunks[start : start + self.rpc_batch_size]
                    (
                        embedded_vectors,
                        reported_model,
                        reported_model_revision,
                        reported_pipeline_revision,
                    ) = await self._embed_chunks(selected, context)
                    configured_model = getattr(self, "embedding_model", "")
                    configured_model_revision = getattr(
                        self, "model_revision", ""
                    )
                    configured_pipeline_revision = getattr(
                        self, "pipeline_revision", ""
                    )
                    if configured_model and reported_model and (
                        reported_model != configured_model
                    ):
                        raise ValueError(
                            "Embedding model does not match worker configuration"
                        )
                    if configured_model_revision and reported_model_revision and (
                        reported_model_revision != configured_model_revision
                    ):
                        raise ValueError(
                            "Embedding model revision does not match worker configuration"
                        )
                    if configured_pipeline_revision and reported_pipeline_revision and (
                        reported_pipeline_revision != configured_pipeline_revision
                    ):
                        raise ValueError(
                            "Embedding pipeline revision does not match worker configuration"
                        )
                    records = []
                    # Prefer an explicitly configured value, but retain the
                    # revision/model reported by the embedding service when
                    # the worker is running with an unpinned configuration.
                    model_revision = (
                        configured_model_revision
                        or reported_model_revision
                    )
                    pipeline_revision = (
                        configured_pipeline_revision
                        or reported_pipeline_revision
                    )
                    embedding_model = (
                        configured_model
                        or reported_model
                    )
                    for chunk, vector in zip(selected, embedded_vectors):
                        metadata = {
                            **chunk.metadata,
                            "document_id": job.document_id,
                            "source": job.object_path,
                            # PDF pages are represented as images for the
                            # embedding model but retain ``pdf_page`` as the
                            # public candidate modality.
                            "type": chunk.metadata.get("type", chunk.modality),
                            "route": "fusion",
                        }
                        if chunk.segment_id is not None:
                            metadata["segment_id"] = chunk.segment_id
                            metadata["logical_candidate_id"] = f"{job.document_id}:{chunk.segment_id}"
                        if chunk.start_seconds is not None:
                            metadata["start_seconds"] = chunk.start_seconds
                        if chunk.end_seconds is not None:
                            metadata["end_seconds"] = chunk.end_seconds
                        if chunk.representative_frame is not None or chunk.modality == "video_segment":
                            metadata["representative_frame_ref"] = {
                                "source": job.object_path,
                                "segment_id": chunk.segment_id,
                                "timestamp_seconds": (
                                    (chunk.start_seconds + chunk.end_seconds) / 2
                                    if chunk.start_seconds is not None and chunk.end_seconds is not None
                                    else None
                                ),
                            }
                        if chunk.derived_text is not None:
                            metadata["derived_text"] = chunk.derived_text
                        if isinstance(chunk.content, str):
                            metadata["content"] = chunk.content
                        if embedding_model:
                            metadata["embedding_model"] = embedding_model
                        if model_revision:
                            metadata["embedding_revision"] = model_revision
                        if pipeline_revision:
                            metadata["pipeline_revision"] = pipeline_revision
                        records.append(
                            services_pb2.VectorRecord(
                                vector=vector,
                                source=job.object_path,
                                modality=metadata.get("type", "unknown"),
                                metadata_json=json.dumps(
                                    metadata, ensure_ascii=False, allow_nan=False
                                ),
                            )
                        )
                    result = await self.retrieval.Upsert(
                        services_pb2.UpsertRequest(
                            context=to_proto(context), records=records
                        ),
                        timeout=120,
                    )
                    if result.inserted != len(records):
                        raise ValueError(
                            "Retrieval service returned an unexpected insert count"
                        )
                    inserted += result.inserted
                    try:
                        await asyncio.to_thread(self.repository.update_stage, job.id, "upsert", lease_owner=self.worker_id)
                    except AttributeError:
                        pass
                    await self._update_job(
                        job.id, "running", chunks=inserted
                    )
                    start += len(selected)
                    current_job = await asyncio.to_thread(
                        self.repository.get_job, job.id
                    )
                    if current_job.status == "cancelled":
                        await self.retrieval.DeleteDocument(
                            services_pb2.DeleteDocumentRequest(
                                context=to_proto(context),
                                document_id=job.document_id,
                            ),
                            timeout=120,
                        )
                        await asyncio.to_thread(
                            self.repository.update_document_status,
                            job.document_id,
                            "uploaded",
                        )
                        return
            try:
                await asyncio.to_thread(
                    self.repository.update_stage, job.id, "completed",
                    lease_owner=self.worker_id,
                )
            except AttributeError:
                pass
            finished = await self._update_job(
                job.id, "completed", chunks=inserted
            )
            if finished.status == "cancelled":
                await self.retrieval.DeleteDocument(
                    services_pb2.DeleteDocumentRequest(
                        context=to_proto(context),
                        document_id=job.document_id,
                    ),
                    timeout=120,
                )
                await asyncio.to_thread(
                    self.repository.update_document_status,
                    job.document_id,
                    "uploaded",
                )
                return
            await asyncio.to_thread(
                self.repository.update_document_status,
                job.document_id,
                "ready",
            )
        except JobLeaseLost:
            raise
        except Exception as exc:
            error = str(exc)
            cleanup_failed = False
            if job.operation != "delete":
                cleanup_context = self._execution_context()
                try:
                    await self.retrieval.DeleteDocument(
                        services_pb2.DeleteDocumentRequest(
                            context=to_proto(cleanup_context),
                            document_id=job.document_id,
                        ),
                        timeout=120,
                    )
                except Exception as cleanup_exc:
                    cleanup_failed = True
                    error += f"; vector cleanup failed: {cleanup_exc}"
            current = await asyncio.to_thread(self.repository.get_job, job.id)
            if current.status == "cancelled":
                if cleanup_failed:
                    await asyncio.to_thread(
                        self.repository.record_job_error, job.id, error
                    )
                    await asyncio.to_thread(
                        self.repository.update_document_status,
                        job.document_id,
                        "failed",
                    )
                else:
                    await asyncio.to_thread(
                        self.repository.update_document_status,
                        job.document_id,
                        "uploaded",
                    )
                return
            failed = await self._update_job(job.id, "failed", error=error)
            try:
                await asyncio.to_thread(
                    self.repository.update_stage, job.id, "failed",
                    error_code=getattr(exc, "code", "internal_error"),
                    lease_owner=self.worker_id,
                )
            except Exception:
                pass
            if failed.status == "failed":
                await asyncio.to_thread(
                    self.repository.update_document_status,
                    job.document_id,
                    "failed",
                )

    @staticmethod
    def _embedding_modality(chunk: Any) -> str:
        """Return the embedding replica modality for a processed chunk.

        模态来自 chunk 自己声明的 ``modality``，不靠内容类型猜：视频段的 content
        是 ``tuple(PIL 帧)``，按类型判定会落到 composite。
        """
        modality = CHUNK_MODALITIES.get(getattr(chunk, "modality", None))
        if modality is None:
            raise ValueError(
                "Unsupported chunk modality "
                f"{getattr(chunk, 'modality', None)!r}"
            )
        return modality

    def _embedding_stub(self, modality: str):
        """Return the embedding stub serving ``modality``, opening it on demand."""
        targets = getattr(self, "embedding_targets", None)
        entries = getattr(self, "_embedding_entries", None)
        if targets is None or entries is None:
            # 手工构造的 worker（测试、集成脚本）只注入了一个 stub，没有拆分
            # 拓扑可言，所有模态都用它。
            return self.embedding
        target = targets.get(modality) or self.embedding_target
        entry = entries.get(target)
        if entry is None:
            channel = grpc.aio.insecure_channel(
                target, options=self._embedding_options
            )
            entry = (channel, services_pb2_grpc.EmbeddingServiceStub(channel))
            entries[target] = entry
        return entry[1]

    def _embed_requests(
        self, chunks: list[Any], context: ExecutionContext
    ) -> dict[str, tuple[services_pb2.EmbedRequest, list[int]]]:
        """Group ``chunks`` into one request per modality, keeping original indices."""
        groups: dict[str, list[int]] = {}
        for index, chunk in enumerate(chunks):
            groups.setdefault(self._embedding_modality(chunk), []).append(index)
        requests: dict[str, tuple[services_pb2.EmbedRequest, list[int]]] = {}
        for modality, indices in groups.items():
            members = [chunks[index] for index in indices]
            requests[modality] = (
                self._embed_request(members, modality, context),
                indices,
            )
        return requests

    def _embed_request(
        self, chunks: list[Any], modality: str, context: ExecutionContext
    ) -> services_pb2.EmbedRequest:
        """Build the wire request for a same-modality group of chunks.

        视频（可能还有融合项）只能用一个 part group 表达——整组帧在服务端拼成
        ``(T,H,W,3)``；其余模态走 typed_inputs，每个 chunk 一个输入。
        """
        if modality in {
            embedding_modalities.VIDEO,
            embedding_modalities.COMPOSITE,
        }:
            kwargs: dict[str, Any] = {
                "part_groups": [
                    self._embed_group(chunk.content, modality) for chunk in chunks
                ]
            }
        else:
            kwargs = {
                "typed_inputs": [
                    self._embed_input(chunk.content, modality) for chunk in chunks
                ]
            }
        return services_pb2.EmbedRequest(
            context=to_proto(context), role="document", **kwargs
        )

    async def _embed_chunks(
        self, chunks: list[Any], context: ExecutionContext
    ) -> tuple[list[Any], str, str, str]:
        """Embed one batch by routing each chunk to its modality replica.

        一个摄取批次里 text/image/audio/video 是混在一起的，拆分后它们在不同的
        Pod 上，所以这里按模态分组、逐组发请求，再按原下标把向量拼回去：上层看到
        的仍然是"一批进、一批出、顺序不变"。返回的 model/revision 取所有副本
        报告值的并集（同一份权重，正常情况下每个副本报的一样）。
        """
        selected = list(chunks)
        while True:
            requests = self._embed_requests(selected, context)
            max_message_bytes = int(
                getattr(self, "max_message_bytes", 32 * 1024 * 1024)
            )
            if not any(
                request.ByteSize() > max_message_bytes
                for request, _ in requests.values()
            ):
                break
            if len(selected) == 1:
                raise ValueError(
                    "One media segment exceeds the configured gRPC message limit"
                )
            selected = selected[:-1]
        vectors: list[Any] = [None] * len(selected)
        reported_model = ""
        reported_model_revision = ""
        reported_pipeline_revision = ""
        for modality, (request, indices) in requests.items():
            response = await self._embedding_stub(modality).Embed(
                request, timeout=120
            )
            if len(response.embeddings) != len(indices):
                raise ValueError(
                    "Embedding service returned an unexpected vector count"
                )
            reported_model = reported_model or str(
                getattr(response, "model", "") or ""
            )
            reported_model_revision = reported_model_revision or str(
                getattr(response, "model_revision", "") or ""
            )
            reported_pipeline_revision = reported_pipeline_revision or str(
                getattr(response, "pipeline_revision", "") or ""
            )
            for slot, vector in zip(indices, response.embeddings):
                vectors[slot] = vector
        return (
            vectors,
            reported_model,
            reported_model_revision,
            reported_pipeline_revision,
        )

    @staticmethod
    def _embed_group(value: Any, modality: str) -> services_pb2.EmbedPartGroup:
        """Build one part group; modality decides which part kinds are valid."""
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        video = modality == embedding_modalities.VIDEO
        parts = []
        for item in values:
            if video:
                if not isinstance(item, Image.Image):
                    raise TypeError(
                        "Video embedding expects frames, got "
                        f"{type(item).__name__}"
                    )
                parts.append(
                    services_pb2.ContentPart(
                        kind="video", media_bytes=_png_bytes(item)
                    )
                )
            elif isinstance(item, str):
                parts.append(services_pb2.ContentPart(kind="text", text=item))
            elif isinstance(item, Image.Image):
                parts.append(
                    services_pb2.ContentPart(
                        kind="image", media_bytes=_png_bytes(item)
                    )
                )
            elif isinstance(item, (bytes, bytearray, memoryview)):
                parts.append(
                    services_pb2.ContentPart(kind="audio", media_bytes=bytes(item))
                )
            elif _audio_array(item) is not None:
                parts.append(
                    services_pb2.ContentPart(
                        kind="audio", media_bytes=_wav_bytes(item)
                    )
                )
            else:
                raise TypeError(
                    f"Unsupported embedding part: {type(item).__name__}"
                )
        if not parts:
            raise TypeError("Embedding part group must not be empty")
        return services_pb2.EmbedPartGroup(parts=parts)

    @staticmethod
    def _embed_input(value: Any, modality: str) -> services_pb2.EmbedInput:
        """Build one typed input for a modality that is carried per chunk."""
        if modality == embedding_modalities.TEXT:
            if not isinstance(value, str):
                raise TypeError(
                    f"Text embedding expects str, got {type(value).__name__}"
                )
            return services_pb2.EmbedInput(text=value)
        if modality == embedding_modalities.IMAGE:
            if isinstance(value, Image.Image):
                return services_pb2.EmbedInput(image_bytes=_png_bytes(value))
            if _image_array(value) is not None:
                return services_pb2.EmbedInput(
                    image_bytes=_png_bytes(Image.fromarray(value))
                )
            raise TypeError(
                "Image embedding expects PIL.Image or (H,W,3) array, got "
                f"{type(value).__name__}"
            )
        if modality == embedding_modalities.AUDIO:
            if isinstance(value, (bytes, bytearray, memoryview)):
                return services_pb2.EmbedInput(audio_bytes=bytes(value))
            if _audio_array(value) is not None:
                return services_pb2.EmbedInput(audio_bytes=_wav_bytes(value))
            raise TypeError(
                "Audio embedding expects bytes or a 1-D waveform, got "
                f"{type(value).__name__}"
            )
        raise TypeError(
            f"{modality!r} chunks are not carried as a single typed input"
        )

    def _execution_context(self) -> ExecutionContext:
        return ExecutionContext.with_timeout(
            int(self.job_timeout_seconds * 1000),
            model_revision=getattr(self, "model_revision", ""),
            pipeline_revision=getattr(self, "pipeline_revision", ""),
        )

    async def close(self) -> None:
        # 按 id 去重：基础入口的 channel 同时登记在 _embedding_entries 里。
        channels = {
            id(channel): channel
            for channel, _stub in getattr(self, "_embedding_entries", {}).values()
        }
        if not channels:
            channels = {id(self.embedding_channel): self.embedding_channel}
        for channel in channels.values():
            await channel.close()
        await self.retrieval_channel.close()
        if self.media_channel is not None:
            await self.media_channel.close()
