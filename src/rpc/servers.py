"""gRPC servicers wrapping shared local business implementations."""

from __future__ import annotations

import asyncio
import io
import inspect
import json
import time
import os
import tempfile
from pathlib import PurePosixPath
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import grpc
import numpy as np
from loguru import logger
from PIL import Image

from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    EmbeddingTimeout,
    GenerationTimeout,
    InvalidArgument,
    ModelError,
    RagbenchError,
    RerankInternal,
    RerankInvalidArgument,
    RerankObjectNotFound,
    RerankTimeout,
    RequestCancelled,
    RetrievalTimeout,
    ResourceExhausted,
    StorageError,
)
from src.core.media_validation import MediaLimits, MediaValidator
from src.core.generation_media import image_data_url, image_url_bytes
from src.core.orchestrator import _invoke_generator
from src.embedding import modality as embedding_modalities

from .generated.ragbench.v1 import services_pb2, services_pb2_grpc
from .context import from_proto

ALLOWED_MODALITIES = {"pdf_page", "text_chunk", "text", "image", "audio_segment", "video_segment"}
ERROR_CODE_METADATA = "ragbench-error-code"
ERROR_RETRYABLE_METADATA = "ragbench-error-retryable"
MAX_METADATA_BYTES = 65_535
MAX_DOCUMENT_ID_BYTES = 1_024
MAX_SOURCE_BYTES = 4_096
MAX_MODALITY_BYTES = 128
MAX_GENERATION_QUERY_CHARS = 32_000
MAX_GENERATION_CONTEXT_CHARS = 1_000_000
MAX_IMAGE_PIXELS = 16_777_216
MAX_IMAGE_EDGE = 8192
DEFAULT_MAX_MESSAGE_BYTES = 32 * 1024 * 1024


def _decode_audio_payload(payload: bytes, *, sample_rate: int = 16_000) -> np.ndarray:
    """Decode audio bytes into finite mono float32 samples at ``sample_rate``."""
    if not payload:
        raise InvalidArgument("Embedding audio part must not be empty")
    try:
        import soundfile as sf
        audio, source_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("invalid decoded audio")
        if int(source_rate) != sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=int(source_rate), target_sr=sample_rate)
        return np.asarray(audio, dtype=np.float32)
    except (InvalidArgument, ResourceExhausted):
        raise
    except Exception as exc:
        raise InvalidArgument("Embedding audio part is invalid") from exc


@dataclass
class _EmbeddingWork:
    inputs: list[Any]
    future: asyncio.Future
    enqueued_at: float = 0.0


class HealthServicer(services_pb2_grpc.HealthServiceServicer):
    def __init__(
        self,
        service_name: str,
        readiness_target: Any | None = None,
        *,
        readiness_targets: dict[str, Any] | None = None,
    ):
        """Expose process health and aggregate registered service readiness.

        ``readiness_target`` is kept for callers that construct the servicer
        directly.  ``create_server`` uses ``readiness_targets`` so a health
        check cannot accidentally report SERVING after only one dependency has
        become ready.
        """
        self.service_name = service_name
        if readiness_targets is not None:
            self.readiness_targets = dict(readiness_targets)
        elif readiness_target is not None:
            self.readiness_targets = {service_name: readiness_target}
        else:
            self.readiness_targets = {}
        # Public compatibility attribute used by a few integrations.
        self.readiness_target = readiness_target

    async def _check_target(self, name: str, target: Any) -> None:
        checker = getattr(target, "is_ready", None)
        if not callable(checker):
            raise BackendUnavailable(f"{name} readiness checker is unavailable")
        try:
            if inspect.iscoroutinefunction(checker):
                ready = await checker()
            else:
                ready = await asyncio.to_thread(checker)
                # A synchronous wrapper may still return a coroutine/future.
                if inspect.isawaitable(ready):
                    ready = await ready
        except Exception as exc:
            raise BackendUnavailable(
                f"{name} readiness check failed: {exc}"
            ) from exc
        if not ready:
            raise BackendUnavailable(f"{name} is not ready")

    async def Check(self, request, context):
        checks = [
            self._check_target(name, target)
            for name, target in self.readiness_targets.items()
        ]
        results = await asyncio.gather(*checks, return_exceptions=True)
        for result in results:
            if isinstance(result, BackendUnavailable):
                await _abort(context, result)
                return services_pb2.HealthResponse(
                    status="NOT_SERVING", service=self.service_name
                )
        return services_pb2.HealthResponse(
            status="SERVING", service=self.service_name
        )


def _error_detail(exc: Exception) -> tuple[grpc.StatusCode, str, bool]:
    if isinstance(exc, DeadlineExceeded):
        status = grpc.StatusCode.DEADLINE_EXCEEDED
    elif isinstance(exc, RequestCancelled):
        status = grpc.StatusCode.CANCELLED
    elif isinstance(exc, ResourceExhausted):
        status = grpc.StatusCode.RESOURCE_EXHAUSTED
    elif isinstance(exc, RerankObjectNotFound):
        status = grpc.StatusCode.UNAVAILABLE
    elif isinstance(exc, BackendUnavailable):
        status = grpc.StatusCode.UNAVAILABLE
    elif isinstance(exc, (InvalidArgument, ValueError, TypeError)):
        status = grpc.StatusCode.INVALID_ARGUMENT
    else:
        status = grpc.StatusCode.INTERNAL
    code = exc.code if isinstance(exc, RagbenchError) else {
        grpc.StatusCode.INVALID_ARGUMENT: "invalid_argument",
        grpc.StatusCode.INTERNAL: "internal_error",
    }.get(status, "internal_error")
    retryable = bool(getattr(exc, "retryable", False))
    return status, code, retryable


async def _abort(context, exc: Exception) -> None:
    status, code, retryable = _error_detail(exc)
    metadata_result = context.set_trailing_metadata(
        (
            (ERROR_CODE_METADATA, code),
            (ERROR_RETRYABLE_METADATA, str(retryable).lower()),
        )
    )
    if inspect.isawaitable(metadata_result):
        await metadata_result
    await context.abort(status, str(exc))


def _service_error(exc: Exception, error_type: type[RagbenchError]) -> Exception:
    """Keep domain/validation errors and classify backend implementation errors."""
    if isinstance(exc, (RagbenchError, ValueError, TypeError)):
        return exc
    return error_type(str(exc))


def _call_with_execution_context(method, execution, *args, **kwargs):
    """Pass the propagated context to adapters that explicitly support it."""
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "execution_context" in parameters:
        kwargs["execution_context"] = execution
    elif "context" in parameters and "context" not in kwargs:
        # Reranker adapters historically called this argument ``context``.
        # Generation already uses that name for the assembled prompt, so do
        # not overwrite a business argument supplied by the handler.
        kwargs["context"] = execution
    return method(*args, **kwargs)


_STAGE_TIMEOUT_ERRORS = {
    "embedding": EmbeddingTimeout,
    "retrieval": RetrievalTimeout,
    "reranking": RerankTimeout,
    "generation": GenerationTimeout,
}


def _request_context(
    request, transport_context, service: Any | None = None
) -> Any:
    message = getattr(request, "context", None)
    if message is None:
        message = services_pb2.ExecutionContext()
    execution = from_proto(message, transport_context)
    if not execution.pipeline_revision and service is not None:
        configured_revision = getattr(service, "pipeline_revision", "")
        if isinstance(configured_revision, str):
            execution.pipeline_revision = configured_revision
    # gRPC exposes a synchronous completion callback.  Registering it lets a
    # backend observe client disconnects even when the handler is waiting on a
    # thread-backed operation that cannot be interrupted immediately.
    add_done_callback = getattr(transport_context, "add_done_callback", None)
    if callable(add_done_callback) and not inspect.iscoroutinefunction(
        add_done_callback
    ):
        try:
            add_done_callback(lambda *_args: execution.cancel())
        except (AttributeError, TypeError, RuntimeError):
            pass
    cancelled = getattr(transport_context, "cancelled", None)
    try:
        if callable(cancelled) and not inspect.iscoroutinefunction(cancelled):
            cancelled_result = cancelled()
            if isinstance(cancelled_result, bool) and cancelled_result:
                execution.cancel()
    except TypeError:
        pass
    return execution


async def _run_request_stage(
    execution,
    operation,
    stage: str,
    backend_operation: str | None = None,
):
    """Run a handler operation under the propagated remaining deadline."""
    started = time.perf_counter()
    try:
        execution.ensure_active()
        remaining = execution.remaining_seconds()
        awaitable = operation()
        if remaining is None:
            result = await awaitable
        else:
            result = await asyncio.wait_for(awaitable, timeout=remaining)
        if backend_operation:
            execution.record_backend(
                backend_operation,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        return result
    except asyncio.TimeoutError as exc:
        error_type = _STAGE_TIMEOUT_ERRORS.get(stage, DeadlineExceeded)
        error = error_type()
        if backend_operation:
            execution.record_backend(
                backend_operation,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=error,
            )
        raise error from exc
    except asyncio.CancelledError:
        execution.cancel()
        if backend_operation:
            execution.record_backend(
                backend_operation,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=RequestCancelled("Query was cancelled"),
            )
        raise
    except DeadlineExceeded as exc:
        error_type = _STAGE_TIMEOUT_ERRORS.get(stage, DeadlineExceeded)
        error = exc if isinstance(exc, error_type) else error_type(str(exc))
        if backend_operation:
            execution.record_backend(
                backend_operation,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=error,
            )
        raise error from exc
    except Exception as exc:
        if backend_operation:
            execution.record_backend(
                backend_operation,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=exc,
            )
        raise


class EmbeddingServicer(services_pb2_grpc.EmbeddingServiceServicer):
    def __init__(
        self,
        service: Any,
        max_concurrency: int = 2,
        max_batch_size: int = 16,
        batch_wait_ms: int = 5,
        queue_size: int = 128,
        max_input_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
        media_limits: MediaLimits | None = None,
        *,
        query_concurrency: int | None = None,
        document_concurrency: int | None = None,
        modality: str = embedding_modalities.ALL,
    ):
        self.service = service
        # 一个副本只服务一种模态时，别的模态打进来要**立刻报错**，而不是被模型
        # 当成另一种输入静默算出一个错的向量。默认 ``all`` = 拆分前的行为。
        self.modality = embedding_modalities.parse_serving_modality(modality)
        # 在线查询和批量摄取各自持有独立的并发额度：摄取把额度占满时，查询
        # 仍能立刻拿到自己的槽位，而不是等整批文档编码完。两个额度之和默认
        # 保持等于 ``max_concurrency``，因为增加并发推理数量会同时抬高同一个
        # MPS client 上的显存峰值，那是这里不该顺带改变的变量。
        query_slots = 1 if query_concurrency is None else query_concurrency
        document_slots = (
            max(1, max_concurrency - query_slots)
            if document_concurrency is None
            else document_concurrency
        )
        if query_slots < 1 or document_slots < 1:
            raise ValueError("embedding concurrency must be positive")
        self.concurrency = {"query": query_slots, "document": document_slots}
        self.semaphores = {
            role: asyncio.Semaphore(slots)
            for role, slots in self.concurrency.items()
        }
        self.max_batch_size = max_batch_size
        self.max_input_bytes = max_input_bytes
        self.media_validator = MediaValidator(
            media_limits or MediaLimits(max_part_bytes=max_input_bytes)
        )
        self.batch_wait_seconds = batch_wait_ms / 1000
        self.queues = {
            "query": asyncio.Queue(maxsize=queue_size),
            "document": asyncio.Queue(maxsize=queue_size),
        }
        self.workers: dict[str, asyncio.Task] = {}
        self.pending_futures: set[asyncio.Future] = set()

    async def _submit(self, role: str, inputs: list[Any]):
        queue = self.queues[role]
        if role not in self.workers or self.workers[role].done():
            self.workers[role] = asyncio.create_task(self._batch_loop(role))
        future = asyncio.get_running_loop().create_future()
        self.pending_futures.add(future)
        try:
            queue.put_nowait(
                _EmbeddingWork(inputs, future, asyncio.get_running_loop().time())
            )
        except asyncio.QueueFull as exc:
            self.pending_futures.discard(future)
            raise ResourceExhausted("Embedding queue is full") from exc
        try:
            return await future
        except asyncio.CancelledError:
            # The queue item may still be waiting for a batch.  Marking its
            # future cancelled lets the batch loop discard it before invoking
            # the model, so a disconnected caller does not consume inference
            # capacity.
            self.pending_futures.discard(future)
            if not future.done():
                future.cancel()
            raise

    async def _batch_loop(self, role: str) -> None:
        queue = self.queues[role]
        while True:
            first = await queue.get()
            batch = [first]
            input_count = len(first.inputs)
            deadline = asyncio.get_running_loop().time() + self.batch_wait_seconds
            while input_count < self.max_batch_size:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), remaining)
                # asyncio.wait_for 抛的是 asyncio.TimeoutError；在 3.10 上它和
                # 内建 TimeoutError 不是同一个类，写成裸 except TimeoutError
                # 会让异常逃出去打死整个 batch loop，请求的 future 永远不 resolve。
                except asyncio.TimeoutError:
                    break
                if item.future.cancelled():
                    self.pending_futures.discard(item.future)
                    continue
                if input_count + len(item.inputs) > self.max_batch_size:
                    try:
                        queue.put_nowait(item)
                    except asyncio.QueueFull as exc:
                        if not item.future.done():
                            item.future.set_exception(
                                ResourceExhausted("Embedding queue is full")
                            )
                        self.pending_futures.discard(item.future)
                    break
                batch.append(item)
                input_count += len(item.inputs)
            # A request can be cancelled after it was dequeued (for example,
            # when its gRPC client disconnects).  Do not send such work to the
            # model, and avoid leaving its future in the pending set.
            batch = [item for item in batch if not item.future.cancelled()]
            if not batch:
                continue
            merged_batch = [value for item in batch for value in item.inputs]
            batch_started = asyncio.get_running_loop().time()
            try:
                async with self.semaphores[role]:
                    embeddings = await asyncio.to_thread(
                        self._encode_batch, role, merged_batch
                    )
                offset = 0
                for item in batch:
                    size = len(item.inputs)
                    if not item.future.cancelled():
                        item.future.set_result(
                            (
                                embeddings[offset : offset + size],
                                (batch_started - item.enqueued_at) * 1000,
                            )
                        )
                    self.pending_futures.discard(item.future)
                    offset += size
            except Exception as exc:
                for item in batch:
                    if not item.future.cancelled():
                        item.future.set_exception(exc)
                    self.pending_futures.discard(item.future)

    def _encode_batch(self, role: str, merged: list[Any]):
        """Encode one merged batch through the entry point for this replica.

        ``modality`` 只在副本被限制到单一模态时才显式传给服务实现：默认的
        ``all`` 副本保持原调用签名，自定义/测试用的 embedder 不必跟着改。
        """
        modality = (
            None
            if self.modality == embedding_modalities.ALL
            else self.modality
        )
        if role == "document":
            if modality is None:
                return self.service.encode_documents(merged)
            return self.service.encode_documents(merged, modality=modality)
        if modality is None:
            return self.service.encode_queries(merged)
        return self.service.encode_queries(merged, modality=modality)

    async def close(self) -> None:
        workers = list(self.workers.values())
        for future in list(self.pending_futures):
            if not future.done():
                future.cancel()
        self.pending_futures.clear()
        for queue in self.queues.values():
            while True:
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if not item.future.done():
                    item.future.set_exception(
                        BackendUnavailable("Embedding service is shutting down")
                    )
        for worker in workers:
            worker.cancel()
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self.workers.clear()

    async def Embed(self, request, context):
        execution = _request_context(request, context, self.service)
        log = logger.bind(
            request_id=execution.request_id,
            trace_id=execution.trace_id,
            run_id=execution.run_id,
            stage="embedding",
        )
        started = time.perf_counter()
        try:
            log.info("embedding request started")
            if request.role not in {"query", "document"}:
                raise InvalidArgument("Embedding role must be query or document")
            if request.ByteSize() > self.max_input_bytes:
                raise ResourceExhausted(
                    "Embedding request exceeds the message size limit"
                )
            inputs = list(request.inputs)
            total_input_bytes = sum(
                len(value.encode("utf-8")) for value in inputs
            )
            if request.parts:
                if inputs or request.typed_inputs:
                    raise InvalidArgument("Embedding inputs, typed_inputs and parts cannot be combined")
                parts = []
                for part in request.parts:
                    kind = part.kind.lower()
                    if kind == "text":
                        if not part.text.strip():
                            raise InvalidArgument("Embedding text part must not be empty")
                        parts.append(part.text)
                        total_input_bytes += len(part.text.encode("utf-8"))
                    elif kind in {"image", "audio", "video"}:
                        if kind == "video":
                            # 单个 video part 没有"其余帧"可拼，混在融合项里也没有
                            # 语义（模型把 tuple 当**一个**融合项）。视频只能通过
                            # part_groups 用整组 video part 表达。
                            raise InvalidArgument(
                                "Video embedding requires a part group of video frames"
                            )
                        payload = bytes(part.media_bytes)
                        if not payload:
                            raise InvalidArgument("Embedding media part must not be empty")
                        self.media_validator.validate(kind, payload, None)
                        total_input_bytes += len(payload)
                        if kind == "image":
                            try:
                                image = Image.open(io.BytesIO(payload)).convert("RGB"); image.load()
                                parts.append(image)
                            except Exception as exc:
                                raise InvalidArgument("Embedding image part is invalid") from exc
                        else:
                            parts.append(_decode_audio_payload(payload))
                    else:
                        raise InvalidArgument("Unsupported embedding part kind")
                inputs = [tuple(parts)]
            if request.part_groups:
                if inputs or request.typed_inputs or request.parts:
                    raise InvalidArgument("Embedding inputs, typed_inputs, parts and part_groups cannot be combined")
                inputs = []
                total_input_bytes = 0
                for group in request.part_groups:
                    if not group.parts:
                        raise InvalidArgument("Embedding part group must not be empty")
                    values = []
                    kinds: set[str] = set()
                    for part in group.parts:
                        kind = part.kind.lower()
                        if kind not in {"text", "image", "audio", "video"}:
                            raise InvalidArgument("Unsupported embedding part kind")
                        kinds.add(kind)
                        if kind == "text":
                            if not part.text.strip():
                                raise InvalidArgument("Embedding text part must not be empty")
                            values.append(part.text)
                            total_input_bytes += len(part.text.encode("utf-8"))
                        elif kind in {"image", "video"}:
                            # video 组的每一 part 就是一帧（PNG），和 image 走同一套
                            # 解码/校验；区别只在整组拼成 (T,H,W,3) 还是融合项。
                            payload = bytes(part.media_bytes)
                            if not payload:
                                raise InvalidArgument("Embedding media part must not be empty")
                            try:
                                image = Image.open(io.BytesIO(payload)).convert("RGB")
                                image.load()
                            except Exception as exc:
                                raise InvalidArgument("Embedding media part is invalid") from exc
                            values.append(image)
                            total_input_bytes += len(payload)
                        elif kind == "audio":
                            payload = bytes(part.media_bytes)
                            if not payload:
                                raise InvalidArgument("Embedding audio part must not be empty")
                            self.media_validator.validate("audio", payload, None)
                            values.append(_decode_audio_payload(payload))
                            total_input_bytes += len(payload)
                    if kinds == {"video"}:
                        # 拼成 (T,H,W,3)：模型把 tuple 当**一个融合项**，而一段视频
                        # 需要走视频入口，不能靠"几张 PIL 摞在一起"来暗示。
                        inputs.append(
                            np.stack(
                                [
                                    np.array(frame, dtype=np.uint8)
                                    for frame in values
                                ],
                                axis=0,
                            )
                        )
                    elif "video" in kinds:
                        raise InvalidArgument(
                            "Embedding video frames cannot be fused with other modalities"
                        )
                    else:
                        inputs.append(tuple(values))
            if request.typed_inputs:
                if inputs:
                    raise InvalidArgument(
                        "Embedding inputs and typed_inputs cannot be combined"
                    )
                inputs = []
                total_input_bytes = 0
                for item in request.typed_inputs:
                    if item.HasField("text"):
                        if not item.text.strip():
                            raise InvalidArgument("Embedding text must not be empty")
                        input_bytes = len(item.text.encode("utf-8"))
                        if input_bytes > self.max_input_bytes:
                            raise ResourceExhausted(
                                "Embedding text exceeds the message size limit"
                            )
                        total_input_bytes += input_bytes
                        inputs.append(item.text)
                    elif item.HasField("image_bytes"):
                        input_bytes = len(item.image_bytes)
                        if input_bytes > self.max_input_bytes:
                            raise ResourceExhausted(
                                "Embedding image exceeds the message size limit"
                            )
                        total_input_bytes += input_bytes
                        try:
                            self.media_validator.validate("image", item.image_bytes, "image/*")
                            image = Image.open(
                                io.BytesIO(item.image_bytes)
                            ).convert("RGB")
                            image.load()
                            if (
                                image.width > MAX_IMAGE_EDGE
                                or image.height > MAX_IMAGE_EDGE
                                or image.width * image.height > MAX_IMAGE_PIXELS
                            ):
                                raise ResourceExhausted(
                                    "Embedding image dimensions exceed the limit"
                                )
                        except ResourceExhausted:
                            raise
                        except Exception as exc:
                            raise InvalidArgument(
                                "Embedding image input is invalid"
                            ) from exc
                        inputs.append(image)
                    elif item.HasField("audio_bytes"):
                        input_bytes = len(item.audio_bytes)
                        if input_bytes > self.max_input_bytes:
                            raise ResourceExhausted("Embedding audio exceeds the message size limit")
                        self.media_validator.validate("audio", item.audio_bytes, None)
                        inputs.append(_decode_audio_payload(item.audio_bytes))
                        total_input_bytes += input_bytes
                    elif item.HasField("video_bytes"):
                        raise InvalidArgument("Video embedding requires preprocessing into frames")
                    else:
                        raise InvalidArgument("Embedding input value is required")
            if not inputs:
                raise InvalidArgument("Embedding inputs must not be empty")
            if self.modality != embedding_modalities.ALL:
                # 一个副本只服务一种模态时，把判定结果提前暴露成 InvalidArgument：
                # 报错要落在路由上（调用方打错了目标），而不是等模型算出一个
                # 形状或语义都不对的向量。composite 是独立的一种，融合项不会
                # 被"顺带"当成单一模态处理。
                try:
                    request_modalities = {
                        embedding_modalities.infer_modality(value)
                        for value in inputs
                    }
                except TypeError as exc:
                    raise InvalidArgument(str(exc)) from exc
                if request_modalities != {self.modality}:
                    raise InvalidArgument(
                        f"Embedding replica serves modality {self.modality!r} "
                        f"but the request contains "
                        f"{', '.join(sorted(request_modalities))}"
                    )
            if total_input_bytes > self.max_input_bytes:
                raise ResourceExhausted(
                    "Embedding inputs exceed the message size limit"
                )
            if any(isinstance(value, str) and not value.strip() for value in inputs):
                raise InvalidArgument("Embedding text must not be empty")
            if any(
                isinstance(value, str)
                and len(value.encode("utf-8")) > self.max_input_bytes
                for value in inputs
            ):
                raise ResourceExhausted(
                    "Embedding text exceeds the message size limit"
                )
            if len(inputs) > self.max_batch_size:
                raise ResourceExhausted(
                    "Embedding request contains "
                    f"{len(inputs)} inputs; maximum is "
                    f"{self.max_batch_size}"
                )
            role = request.role
            embeddings_result = await _run_request_stage(
                execution,
                lambda: self._submit(role, inputs),
                "embedding",
                "embedding.inference",
            )
            if isinstance(embeddings_result, tuple) and len(embeddings_result) == 2:
                embeddings, queue_wait_ms = embeddings_result
            else:  # Compatibility with a custom _submit implementation.
                embeddings, queue_wait_ms = embeddings_result, 0.0
            execution.record_backend(
                "embedding.queue_wait", elapsed_ms=float(queue_wait_ms)
            )
            if embeddings is None or len(embeddings) != len(inputs):
                raise ModelError("Embedding service returned an invalid vector count")
            try:
                matrix = np.asarray(embeddings, dtype=np.float32)
                if (
                    matrix.ndim != 2
                    or matrix.shape[0] != len(inputs)
                    or matrix.shape[1] <= 0
                ):
                    raise ValueError("inconsistent vector dimensions")
                if not np.isfinite(matrix).all():
                    raise ModelError(
                        "Embedding service returned non-finite values"
                    )
            except (TypeError, ValueError) as exc:
                raise ModelError(
                    "Embedding service returned invalid vectors"
                ) from exc
            expected_dimension = getattr(self.service, "embedding_dim", None)
            if isinstance(expected_dimension, (int, np.integer)) and len(embeddings) > 0:
                if matrix.shape[1] != int(expected_dimension):
                    raise ModelError(
                        "Embedding service returned an unexpected vector dimension"
                    )
            log.info(
                "embedding request completed in %.2f ms",
                (time.perf_counter() - started) * 1000,
            )
            return services_pb2.EmbedResponse(
                embeddings=[
                    services_pb2.Vector(
                        values=[float(value) for value in vector]
                    )
                    for vector in embeddings
                ],
                model=str(
                    getattr(self.service, "model_name", None)
                    or getattr(self.service, "model_path", "embedding")
                ),
                dimension=len(embeddings[0]) if len(embeddings) else 0,
                model_revision=(
                    (
                        getattr(self.service, "revision", "")
                        if isinstance(getattr(self.service, "revision", ""), str)
                        else ""
                    )
                    or execution.model_revision
                ),
                pipeline_revision=(
                    (
                        getattr(self.service, "pipeline_revision", "")
                        if isinstance(
                            getattr(self.service, "pipeline_revision", ""), str
                        )
                        else ""
                    )
                    or execution.pipeline_revision
                ),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                queue_wait_ms=max(0, int(queue_wait_ms)),
            )
        except Exception as exc:
            await _abort(context, _service_error(exc, ModelError))

class RetrievalServicer(services_pb2_grpc.RetrievalServiceServicer):
    def __init__(
        self,
        store: Any,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        self.store = store
        self.max_message_bytes = int(max_message_bytes)

    async def Retrieve(self, request, context):
        execution = _request_context(request, context, self.store)
        log = logger.bind(
            request_id=execution.request_id,
            trace_id=execution.trace_id,
            run_id=execution.run_id,
            stage="retrieval",
        )
        started = time.perf_counter()
        try:
            if request.ByteSize() > self.max_message_bytes:
                raise ResourceExhausted(
                    "Retrieval request exceeds the message size limit"
                )
            if not request.query_embedding.values:
                raise InvalidArgument("Query embedding must not be empty")
            if request.top_k < 1 or request.top_k > 100:
                raise InvalidArgument("top_k must be between 1 and 100")
            query_vector = np.asarray(
                list(request.query_embedding.values), dtype=np.float32
            )
            if query_vector.ndim != 1 or not np.isfinite(query_vector).all():
                raise InvalidArgument("Query embedding must be a finite vector")
            expected_dimension = getattr(self.store, "dim", None)
            if (
                isinstance(expected_dimension, (int, np.integer))
                and query_vector.shape[0] != int(expected_dimension)
            ):
                raise InvalidArgument(
                    f"Query embedding dimension is {query_vector.shape[0]}; "
                    f"expected {expected_dimension}"
                )
            if (
                request.modality_filter
                and request.modality_filter not in ALLOWED_MODALITIES
            ):
                raise ValueError("Unsupported modality filter")
            filter_expr = (
                f'modality == "{request.modality_filter}"'
                if request.modality_filter
                else None
            )
            hits = await _run_request_stage(
                execution,
                lambda: asyncio.to_thread(
                    self.store.search,
                    query_vector.tolist(),
                    request.top_k,
                    filter_expr,
                ),
                "retrieval",
                "milvus.search",
            )
            # Keep physical route rows intact.  The gateway orchestrator knows
            # which query vector produced each response and performs weighted
            # RRF aggregation across fusion/part routes.
            log.info("retrieval request completed")
            candidates = []
            for hit in hits or []:
                if not isinstance(hit, dict):
                    raise StorageError("Retrieval backend returned an invalid hit")
                try:
                    identifier = int(hit["id"])
                    score = float(hit["score"])
                    retrieval_score = float(hit.get("retrieval_score", score))
                    source = str(hit.get("source", ""))
                    modality = str(hit.get("modality", "unknown"))
                    raw_metadata = hit.get("metadata", {})
                    metadata = {} if raw_metadata is None else raw_metadata
                    if not isinstance(metadata, dict):
                        raise TypeError("metadata is not an object")
                    if not np.isfinite(score) or not np.isfinite(retrieval_score):
                        raise ValueError("score is not finite")
                    metadata_json = json.dumps(
                        metadata, ensure_ascii=False, allow_nan=False
                    )
                    if len(metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
                        raise ValueError(
                            f"metadata exceeds the {MAX_METADATA_BYTES}-byte limit"
                        )
                    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
                        raise ValueError(
                            f"source exceeds the {MAX_SOURCE_BYTES}-byte limit"
                        )
                    if len(modality.encode("utf-8")) > MAX_MODALITY_BYTES:
                        raise ValueError(
                            f"modality exceeds the {MAX_MODALITY_BYTES}-byte limit"
                        )
                except (KeyError, TypeError, ValueError) as exc:
                    raise StorageError(
                        "Retrieval backend returned an invalid hit"
                    ) from exc
                candidates.append(
                    services_pb2.Candidate(
                        id=identifier,
                        score=score,
                        source=source,
                        modality=modality,
                        metadata_json=metadata_json,
                        retrieval_score=retrieval_score,
                    )
                )
            if len(candidates) > request.top_k:
                raise StorageError(
                    "Retrieval backend returned more candidates than requested"
                )
            return services_pb2.RetrieveResponse(
                candidates=candidates,
                model=(
                    getattr(self.store, "embedding_model", "")
                    if isinstance(getattr(self.store, "embedding_model", ""), str)
                    else ""
                ),
                model_revision=(
                    getattr(self.store, "embedding_revision", "")
                    if isinstance(
                        getattr(self.store, "embedding_revision", ""), str
                    )
                    else ""
                ),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                backend_timings_json=json.dumps(
                    execution.backend_timings_ms, allow_nan=False
                ),
            )
        except Exception as exc:
            await _abort(context, _service_error(exc, StorageError))

    async def Upsert(self, request, context):
        execution = _request_context(request, context, self.store)
        log = logger.bind(
            request_id=execution.request_id,
            trace_id=execution.trace_id,
            run_id=execution.run_id,
            stage="ingestion",
        )
        started = time.perf_counter()
        try:
            if request.ByteSize() > self.max_message_bytes:
                raise ResourceExhausted(
                    "Upsert request exceeds the message size limit"
                )
            if not request.records:
                raise InvalidArgument("Upsert records must not be empty")
            if len(request.records) > 1000:
                raise ResourceExhausted("Upsert record count exceeds 1000")
            if any(not record.vector.values for record in request.records):
                raise InvalidArgument("Upsert vectors must not be empty")
            embeddings = np.asarray(
                [list(record.vector.values) for record in request.records],
                dtype=np.float32,
            )
            if embeddings.ndim != 2 or embeddings.shape[0] != len(request.records):
                raise InvalidArgument("Upsert vectors must form a rectangular matrix")
            if not np.isfinite(embeddings).all():
                raise InvalidArgument("Upsert vectors must contain finite values")
            dimensions = getattr(self.store, "dim", None)
            if isinstance(dimensions, (int, np.integer)) and embeddings.shape[1] != int(dimensions):
                raise InvalidArgument(
                    f"Upsert vector dimension is {embeddings.shape[1]}; expected {dimensions}"
                )
            metadata = []
            for record in request.records:
                if len(record.metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
                    raise ResourceExhausted(
                        f"Upsert metadata exceeds the {MAX_METADATA_BYTES}-byte limit"
                    )
                try:
                    parsed = json.loads(record.metadata_json or "{}")
                except (TypeError, ValueError) as exc:
                    raise InvalidArgument("Upsert metadata must be valid JSON") from exc
                if not isinstance(parsed, dict):
                    raise InvalidArgument("Upsert metadata must be an object")
                if not record.source:
                    raise InvalidArgument("Upsert source must not be empty")
                if record.modality and record.modality not in ALLOWED_MODALITIES:
                    raise InvalidArgument("Unsupported upsert modality")
                if len(record.source.encode("utf-8")) > MAX_SOURCE_BYTES:
                    raise ResourceExhausted(
                        f"Upsert source exceeds the {MAX_SOURCE_BYTES}-byte limit"
                    )
                if len(record.modality.encode("utf-8")) > MAX_MODALITY_BYTES:
                    raise ResourceExhausted(
                        f"Upsert modality exceeds the {MAX_MODALITY_BYTES}-byte limit"
                    )
                metadata.append({
                    **parsed,
                    "source": record.source,
                    "type": record.modality or parsed.get("type", "unknown"),
                })
            ids = await _run_request_stage(
                execution,
                lambda: asyncio.to_thread(self.store.insert, embeddings, metadata),
                "retrieval",
                "milvus.insert",
            )
            if ids is None or len(ids) != len(request.records):
                raise StorageError("Vector store returned an invalid insert count")
            log.info("upsert completed: {} records", len(ids))
            return services_pb2.UpsertResponse(
                inserted=len(ids),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                backend_timings_json=json.dumps(
                    execution.backend_timings_ms, allow_nan=False
                ),
            )
        except Exception as exc:
            await _abort(context, _service_error(exc, StorageError))

    async def DeleteDocument(self, request, context):
        execution = _request_context(request, context, self.store)
        started = time.perf_counter()
        try:
            if not request.document_id:
                raise InvalidArgument("document_id must not be empty")
            deleted = await _run_request_stage(
                execution,
                lambda: asyncio.to_thread(
                    self.store.delete_by_document_id, request.document_id
                ),
                "retrieval",
                "milvus.delete",
            )
            return services_pb2.DeleteDocumentResponse(
                deleted=deleted,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            await _abort(context, _service_error(exc, StorageError))

    async def CollectionStats(self, request, context):
        execution = _request_context(request, context, self.store)
        started = time.perf_counter()
        try:
            stats = await _run_request_stage(
                execution,
                lambda: asyncio.to_thread(self.store.get_collection_stats),
                "retrieval",
                "milvus.stats",
            )
            return services_pb2.CollectionStatsResponse(
                stats_json=json.dumps(stats, allow_nan=False),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            await _abort(context, _service_error(exc, StorageError))


class GenerationServicer(services_pb2_grpc.GenerationServiceServicer):
    def __init__(
        self,
        generator: Any,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        self.generator = generator
        self.max_message_bytes = int(max_message_bytes)

    def _validate_request_size(self, query: str, context: str) -> None:
        if (
            len(query.encode("utf-8")) + len(context.encode("utf-8"))
            > self.max_message_bytes
        ):
            raise ResourceExhausted(
                "Generation request exceeds the message size limit"
            )

    @staticmethod
    def _parts_query(parts) -> str:
        values = []
        for part in parts:
            kind = (part.kind or "media").lower()
            if kind == "text":
                if part.text.strip():
                    values.append(part.text.strip())
            else:
                values.append(f"[{kind} query part]")
        return "\n".join(values).strip()

    def _image_urls(self, request):
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted("Generation request exceeds the message size limit")
        urls = []
        for part in request.parts:
            if part.kind.lower() != "image":
                continue
            if part.media_bytes:
                urls.append(image_data_url(part.media_bytes))
            elif part.HasField("media_ref") and part.media_ref.data_url:
                image_url_bytes(part.media_ref.data_url)
                urls.append(part.media_ref.data_url)
            else:
                raise InvalidArgument("Generation image references must be resolved before sending")
        if len(urls) > 16 or sum(len(url) for url in urls) > 32_000_000:
            raise ResourceExhausted("Generation images exceed size/count limit")
        return urls

    async def Generate(self, request, context):
        execution = _request_context(request, context, self.generator)
        started = time.perf_counter()
        log = logger.bind(
            request_id=execution.request_id,
            trace_id=execution.trace_id,
            run_id=execution.run_id,
            stage="generation",
        )
        try:
            query = request.query.strip() if request.query else self._parts_query(request.parts)
            if not query:
                raise InvalidArgument("Generation query must not be empty")
            if len(query) > MAX_GENERATION_QUERY_CHARS:
                raise ResourceExhausted("Generation query exceeds size limit")
            if len(request.assembled_context) > MAX_GENERATION_CONTEXT_CHARS:
                raise ResourceExhausted("Generation context exceeds size limit")
            self._validate_request_size(query, request.assembled_context)
            image_urls = self._image_urls(request)
            result = await _run_request_stage(
                execution,
                lambda: _invoke_generator(
                    self.generator.generate,
                    execution,
                    query=query,
                    context=request.assembled_context,
                    image_urls=image_urls,
                ),
                "generation",
                "generation.inference",
            )
            if not isinstance(result.answer, str) or not isinstance(
                result.model, str
            ) or not isinstance(result.usage, dict):
                raise ModelError("Generation service returned an invalid result")
            log.info("generation request completed")
            return services_pb2.GenerateResponse(
                answer=result.answer,
                model=result.model,
                usage_json=json.dumps(result.usage, allow_nan=False),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            await _abort(context, _service_error(exc, ModelError))


    async def GenerateStream(
        self, request, context
    ) -> AsyncIterator[services_pb2.GenerateChunk]:
        execution = _request_context(request, context, self.generator)
        started = time.perf_counter()
        iterator = None
        try:
            query = request.query.strip() if request.query else self._parts_query(request.parts)
            if not query:
                raise InvalidArgument("Generation query must not be empty")
            if len(query) > MAX_GENERATION_QUERY_CHARS:
                raise ResourceExhausted("Generation query exceeds size limit")
            if len(request.assembled_context) > MAX_GENERATION_CONTEXT_CHARS:
                raise ResourceExhausted("Generation context exceeds size limit")
            self._validate_request_size(query, request.assembled_context)
            image_urls = self._image_urls(request)
            stream_method = getattr(self.generator, "stream", None)
            if callable(stream_method):
                stream = _invoke_generator(
                    stream_method,
                    execution,
                    query=query, context=request.assembled_context, image_urls=image_urls
                )
                iterator = stream.__aiter__()
                while True:
                    execution.ensure_active()
                    try:
                        remaining = execution.remaining_seconds()
                        if remaining is None:
                            token = await iterator.__anext__()
                        else:
                            token = await asyncio.wait_for(
                                iterator.__anext__(), timeout=remaining
                            )
                    except StopAsyncIteration:
                        break
                    yield services_pb2.GenerateChunk(text=token)
            else:
                result = await _run_request_stage(
                    execution,
                    lambda: _invoke_generator(
                        self.generator.generate,
                        execution,
                        query=query,
                        context=request.assembled_context,
                        image_urls=image_urls,
                    ),
                    "generation",
                    "generation.inference",
                )
                yield services_pb2.GenerateChunk(text=result.answer)
            yield services_pb2.GenerateChunk(
                done=True,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
            execution.record_backend(
                "generation.inference",
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
            execution.record_stage(
                "generation",
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        except asyncio.CancelledError:
            execution.cancel()
            execution.record_stage(
                "generation",
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=RequestCancelled("Query was cancelled"),
            )
            raise
        except Exception as exc:
            if isinstance(exc, asyncio.TimeoutError):
                mapped = GenerationTimeout()
            else:
                mapped = _service_error(exc, ModelError)
            if isinstance(mapped, DeadlineExceeded) and not isinstance(
                mapped, GenerationTimeout
            ):
                mapped = GenerationTimeout(str(mapped))
            execution.record_backend(
                "generation.inference",
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=mapped,
            )
            execution.record_stage(
                "generation",
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=mapped,
            )
            _, code, retryable = _error_detail(mapped)
            yield services_pb2.GenerateChunk(
                done=True,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
                error=services_pb2.ErrorDetail(
                    code=code, message=str(mapped), retryable=retryable
                ),
            )
        finally:
            if "generation.inference" not in execution.backend_timings_ms:
                execution.record_backend(
                    "generation.inference",
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                )
            if iterator is not None:
                close_stream = getattr(iterator, "aclose", None)
                if close_stream is not None:
                    try:
                        await close_stream()
                    except Exception:
                        pass


class RerankerServicer(services_pb2_grpc.RerankerServiceServicer):
    def __init__(
        self,
        service: Any,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        self.service = service
        self.max_message_bytes = int(max_message_bytes)

    async def Rerank(self, request, context):
        from src.core.contracts import Candidate
        execution = _request_context(request, context, self.service)
        log = logger.bind(
            request_id=execution.request_id,
            trace_id=execution.trace_id,
            run_id=execution.run_id,
            stage="reranking",
        )
        started = time.perf_counter()
        try:
            log.info("rerank request started")
            if not request.HasField("query") or not request.candidates:
                raise RerankInvalidArgument(
                    "Rerank query and candidates are required"
                )
            if request.ByteSize() > self.max_message_bytes:
                raise ResourceExhausted(
                    "Rerank request exceeds the message size limit"
                )
            if request.top_k < 1 or request.top_k > len(request.candidates):
                raise RerankInvalidArgument(
                    "top_k must be within candidate count"
                )
            if request.query.HasField("text"):
                query = request.query.text
                if not query.strip():
                    raise RerankInvalidArgument(
                        "Rerank query text must not be empty"
                    )
            elif request.query.HasField("image_bytes"):
                if len(request.query.image_bytes) > 16 * 1024 * 1024:
                    raise ResourceExhausted("Rerank query image is too large")
                try:
                    query = Image.open(
                        io.BytesIO(request.query.image_bytes)
                    ).convert("RGB")
                    query.load()
                    if (
                        query.width > MAX_IMAGE_EDGE
                        or query.height > MAX_IMAGE_EDGE
                        or query.width * query.height > MAX_IMAGE_PIXELS
                    ):
                        raise ResourceExhausted(
                            "Rerank query image dimensions exceed the limit"
                        )
                except ResourceExhausted:
                    raise
                except Exception as exc:
                    raise RerankInvalidArgument(
                        "Rerank query image is invalid"
                    ) from exc
            else:
                raise RerankInvalidArgument(
                    "Rerank query value is required"
                )
            candidates = []
            candidate_ids: set[int] = set()
            for item in request.candidates:
                if item.id in candidate_ids:
                    raise RerankInvalidArgument(
                        "Rerank candidates must have unique IDs"
                    )
                candidate_ids.add(item.id)
                if len(item.metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
                    raise ResourceExhausted(
                        "Rerank candidate metadata exceeds the "
                        f"{MAX_METADATA_BYTES}-byte limit"
                    )
                if len(item.source.encode("utf-8")) > MAX_SOURCE_BYTES:
                    raise ResourceExhausted(
                        f"Rerank candidate source exceeds the {MAX_SOURCE_BYTES}-byte limit"
                    )
                if len(item.modality.encode("utf-8")) > MAX_MODALITY_BYTES:
                    raise ResourceExhausted(
                        "Rerank candidate modality exceeds the "
                        f"{MAX_MODALITY_BYTES}-byte limit"
                    )
                try:
                    metadata = json.loads(item.metadata_json or "{}")
                except (TypeError, ValueError) as exc:
                    raise RerankInvalidArgument(
                        f"Candidate {item.id} metadata is invalid"
                    ) from exc
                if not isinstance(metadata, dict):
                    raise RerankInvalidArgument(
                        f"Candidate {item.id} metadata must be an object"
                    )
                if not np.isfinite(float(item.retrieval_score)):
                    raise RerankInvalidArgument(
                        f"Candidate {item.id} retrieval score must be finite"
                    )
                candidates.append(Candidate(
                    id=item.id,
                    score=item.retrieval_score,
                    source=item.source,
                    modality=item.modality,
                    metadata=metadata,
                    retrieval_score=item.retrieval_score,
                ))
            result = await _run_request_stage(
                execution,
                lambda: _call_with_execution_context(
                    self.service.rerank,
                    execution,
                    query,
                    candidates,
                    request.top_k,
                ),
                "reranking",
                "reranker.inference",
            )
            if not isinstance(result, (list, tuple)):
                raise RerankInternal("Reranker returned an invalid result")
            if len(result) > request.top_k or len(result) > len(candidates):
                raise RerankInternal("Reranker returned an invalid result count")
            positions = {item.id: index for index, item in enumerate(candidates)}
            seen_result_ids: set[int] = set()
            log.info(
                "rerank request completed in %.2f ms",
                (time.perf_counter() - started) * 1000,
            )
            return services_pb2.RerankResponse(
                candidates=[
                    self._to_reranked_candidate(
                        item,
                        positions=positions,
                        seen_ids=seen_result_ids,
                    )
                    for item in result
                ],
                model=str(getattr(self.service, "model", "reranker")),
                model_revision=str(getattr(self.service, "revision", "")),
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        except asyncio.CancelledError:
            execution.cancel()
            raise
        except Exception as exc:
            await _abort(context, _service_error(exc, RerankInternal))

    @staticmethod
    def _to_reranked_candidate(item, *, positions: dict[int, int], seen_ids: set[int]):
        """Validate a model result before exposing it on the wire."""
        from src.core.contracts import Candidate

        if not isinstance(item, Candidate):
            raise RerankInternal("Reranker returned an invalid candidate")
        if item.id not in positions:
            raise RerankInternal("Reranker returned an unknown candidate")
        if item.id in seen_ids:
            raise RerankInternal("Reranker returned duplicate candidates")
        seen_ids.add(item.id)
        retrieval_score = (
            item.retrieval_score
            if item.retrieval_score is not None
            else item.metadata.get("retrieval_score", item.score)
        )
        rerank_score = item.rerank_score if item.rerank_score is not None else item.score
        try:
            retrieval_score = float(retrieval_score)
            rerank_score = float(rerank_score)
            metadata_json = json.dumps(
                item.metadata, ensure_ascii=False, allow_nan=False
            )
        except (TypeError, ValueError) as exc:
            raise RerankInternal("Reranker returned invalid candidate scores") from exc
        if not np.isfinite(retrieval_score) or not np.isfinite(rerank_score):
            raise RerankInternal("Reranker returned non-finite candidate scores")
        if len(metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
            raise ResourceExhausted("Reranker returned oversized candidate metadata")
        if len(item.source.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ResourceExhausted(
                f"Reranker returned oversized candidate source ({MAX_SOURCE_BYTES}-byte limit)"
            )
        if len(item.modality.encode("utf-8")) > MAX_MODALITY_BYTES:
            raise ResourceExhausted(
                "Reranker returned oversized candidate modality "
                f"({MAX_MODALITY_BYTES}-byte limit)"
            )
        return services_pb2.RerankedCandidate(
            id=item.id,
            source=item.source,
            modality=item.modality,
            metadata_json=metadata_json,
            retrieval_score=retrieval_score,
            rerank_score=rerank_score,
            # Ranks are one-based on the public wire contract.
            original_rank=positions[item.id] + 1,
        )


class MediaPreprocessServicer(services_pb2_grpc.MediaPreprocessServiceServicer):
    """gRPC boundary for the injectable media preprocessing service."""

    def __init__(self, service, max_message_bytes=DEFAULT_MAX_MESSAGE_BYTES,
                 media_limits: MediaLimits | None = None,
                 max_concurrency: int = 1):
        self.service = service
        self.max_message_bytes = int(max_message_bytes)
        self.validator = MediaValidator(media_limits or MediaLimits(max_part_bytes=self.max_message_bytes))
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("media preprocessing max_concurrency must be positive")
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def Preprocess(self, request, context):
        execution = _request_context(request, context, self.service)
        started = time.perf_counter()
        try:
            if not request.media_bytes:
                raise InvalidArgument("media_bytes is required")
            if request.object_key:
                key_path = PurePosixPath(request.object_key)
                if key_path.is_absolute() or ".." in key_path.parts:
                    raise InvalidArgument("object_key is invalid")
            if len(request.media_bytes) > self.max_message_bytes:
                raise ResourceExhausted("Media preprocessing request is too large")
            suffix = ".bin"
            mime = request.mime_type or ""
            kind = mime.split("/", 1)[0] or "audio"
            if mime.lower() == "application/pdf":
                kind = "pdf"
            self.validator.validate(kind, request.media_bytes, mime)
            if "audio" in mime:
                suffix = {
                    "audio/wav": ".wav", "audio/x-wav": ".wav",
                    "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
                    "audio/flac": ".flac", "audio/mp4": ".m4a",
                    "audio/x-m4a": ".m4a",
                }.get(mime.lower(), ".wav")
            elif "video" in mime:
                suffix = {"video/quicktime": ".mov", "video/x-matroska": ".mkv"}.get(mime.lower(), ".mp4")
            elif "image" in mime:
                suffix = ".png"
            elif "pdf" in mime:
                suffix = ".pdf"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(request.media_bytes)
                path = handle.name
            try:
                async with self._semaphore:
                    result = await _run_request_stage(
                        execution,
                        lambda: asyncio.to_thread(
                            self.service.process, path, (mime.split("/", 1)[0] or None)
                        ),
                        "media_preprocess",
                        "media_preprocess.process",
                    )
            finally:
                os.unlink(path)
            chunks = []
            for chunk in result.chunks:
                metadata_json = json.dumps(chunk.metadata, ensure_ascii=False, allow_nan=False)
                content_bytes = b""
                if isinstance(chunk.content, (bytes, bytearray, memoryview)):
                    content_bytes = bytes(chunk.content)
                elif isinstance(chunk.content, np.ndarray):
                    content_bytes = chunk.content.astype(np.float32).tobytes()
                frame_bytes = b""
                frame_payloads = []
                visual = chunk.representative_frame if isinstance(chunk.representative_frame, Image.Image) else (chunk.content if isinstance(chunk.content, Image.Image) else None)
                if visual is not None:
                    buffer = io.BytesIO(); visual.save(buffer, format="PNG"); frame_bytes = buffer.getvalue()
                if isinstance(chunk.content, (list, tuple)):
                    for frame in chunk.content:
                        if isinstance(frame, Image.Image):
                            buffer = io.BytesIO(); frame.save(buffer, format="PNG"); frame_payloads.append(buffer.getvalue())
                chunks.append(services_pb2.PreprocessedChunk(
                    modality=chunk.modality, content_bytes=content_bytes,
                    derived_text=chunk.derived_text or "", start_seconds=chunk.start_seconds or 0,
                    end_seconds=chunk.end_seconds or 0, segment_id=chunk.segment_id or "",
                    representative_frame=frame_bytes, frames=frame_payloads, metadata_json=metadata_json,
                ))
            response = services_pb2.MediaPreprocessResponse(
                chunks=chunks, pipeline_revision=result.pipeline_revision,
                model_revision=result.model_revision,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
            if response.ByteSize() > self.max_message_bytes:
                raise ResourceExhausted("Media preprocessing response is too large")
            return response
        except Exception as exc:
            await _abort(context, _service_error(exc, InvalidArgument))

async def create_server(
    *,
    embedding: Any | None = None,
    retrieval: Any | None = None,
    generation: Any | None = None,
    reranker: Any | None = None,
    media_preprocess: Any | None = None,
    embedding_max_concurrency: int = 2,
    embedding_max_batch_size: int = 16,
    embedding_batch_wait_ms: int = 5,
    embedding_queue_size: int = 128,
    embedding_query_concurrency: int = 1,
    embedding_document_concurrency: int | None = None,
    embedding_modality: str = embedding_modalities.ALL,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    media_limits: MediaLimits | None = None,
    media_preprocess_max_concurrency: int = 1,
) -> grpc.aio.Server:
    server = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", max_message_bytes),
            ("grpc.max_send_message_length", max_message_bytes),
        ]
    )
    service_names = []
    managed_servicers = []
    if embedding is not None:
        service_names.append("embedding")
        embedding_servicer = EmbeddingServicer(
            embedding,
            embedding_max_concurrency,
            embedding_max_batch_size,
            embedding_batch_wait_ms,
            embedding_queue_size,
            max_message_bytes,
            media_limits,
            query_concurrency=embedding_query_concurrency,
            document_concurrency=embedding_document_concurrency,
            modality=embedding_modality,
        )
        managed_servicers.append(embedding_servicer)
        services_pb2_grpc.add_EmbeddingServiceServicer_to_server(
            embedding_servicer,
            server,
        )
    if retrieval is not None:
        service_names.append("retrieval")
        services_pb2_grpc.add_RetrievalServiceServicer_to_server(
            RetrievalServicer(retrieval, max_message_bytes), server
        )
    if generation is not None:
        service_names.append("generation")
        services_pb2_grpc.add_GenerationServiceServicer_to_server(
            GenerationServicer(generation, max_message_bytes), server
        )
    if reranker is not None:
        service_names.append("reranker")
        services_pb2_grpc.add_RerankerServiceServicer_to_server(
            RerankerServicer(reranker, max_message_bytes), server
        )
    if media_preprocess is not None:
        service_names.append("media-preprocess")
        services_pb2_grpc.add_MediaPreprocessServiceServicer_to_server(
            MediaPreprocessServicer(
                media_preprocess, max_message_bytes, media_limits,
                media_preprocess_max_concurrency,
            ), server
        )
    # Every registered dependency participates in readiness.  A service that
    # does not expose ``is_ready`` must fail closed instead of being silently
    # omitted from the aggregate health result.
    readiness_targets = {
        name: service
        for name, service in (
            ("embedding", embedding),
            ("retrieval", retrieval),
            ("generation", generation),
            ("reranker", reranker),
            ("media-preprocess", media_preprocess),
        )
        if service is not None
    }
    services_pb2_grpc.add_HealthServiceServicer_to_server(
        HealthServicer(",".join(service_names), readiness_targets=readiness_targets),
        server,
    )
    server.ragbench_managed_servicers = managed_servicers
    return server
