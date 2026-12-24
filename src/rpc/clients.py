"""Remote implementations of core service protocols."""

from __future__ import annotations

import asyncio
import io
import json
import math
from collections.abc import AsyncIterator, Mapping
from time import perf_counter
from typing import Any

import grpc
import numpy as np
from PIL import Image

from src.embedding import modality as embedding_modalities
from src.core.contracts import (
    Candidate,
    ExecutionContext,
    GenerationResult,
    QueryInput,
)
from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    EmbeddingTimeout,
    GenerationTimeout,
    InvalidArgument,
    ModelError,
    RerankInternal,
    RerankInvalidArgument,
    RerankModelUnavailable,
    RerankObjectNotFound,
    RerankTimeout,
    RemoteServiceError,
    RequestCancelled,
    RetrievalTimeout,
    ResourceExhausted,
    StorageError,
)

from .context import rpc_timeout, to_proto
from .generated.ragbench.v1 import services_pb2, services_pb2_grpc
from src.core.generation_media import image_url_bytes, image_data_url

ERROR_CODE_METADATA = "ragbench-error-code"
ERROR_RETRYABLE_METADATA = "ragbench-error-retryable"
MAX_IMAGE_PIXELS = 16_777_216
MAX_IMAGE_EDGE = 8192
MAX_RERANK_IMAGE_BYTES = 16 * 1024 * 1024
MAX_GENERATION_QUERY_CHARS = 32_000
MAX_GENERATION_CONTEXT_CHARS = 1_000_000
MAX_METADATA_BYTES = 65_535
MAX_SOURCE_BYTES = 4_096
MAX_MODALITY_BYTES = 128


def _audio_array_to_wav(value: Any) -> bytes:
    """Serialize decoded audio samples for the multimodal gRPC contract.

    The wire schema carries media bytes (rather than an in-memory ndarray),
    so query-side resampling must be encoded before sending it to the
    embedding worker.  ``soundfile`` is a declared runtime dependency and
    preserves the sample rate/channel semantics expected by the worker.
    """
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 2:
        # soundfile accepts (frames, channels); keep mono/stereo as supplied.
        pass
    elif array.ndim == 1:
        pass
    else:
        raise InvalidArgument("Audio samples must be a one- or two-dimensional array")
    if array.size == 0 or not np.isfinite(array).all():
        raise InvalidArgument("Audio samples must be finite and non-empty")
    try:
        import soundfile as sf
        buffer = io.BytesIO()
        sf.write(buffer, array, 16_000, format="WAV", subtype="PCM_16")
        return buffer.getvalue()
    except Exception as exc:
        raise InvalidArgument("Unable to serialize audio query") from exc


async def _await_rpc(call, execution: ExecutionContext, operation: str):
    started = perf_counter()
    try:
        return await call
    except asyncio.CancelledError:
        # ``asyncio`` cancellation is raised directly by an interrupted
        # await, rather than as a gRPC status error.  Record the stable domain
        # error before propagating cancellation to the request handler.
        execution.record_backend(
            operation,
            elapsed_ms=(perf_counter() - started) * 1000,
            error=RequestCancelled("RPC was cancelled"),
        )
        raise
    except grpc.aio.AioRpcError as exc:
        # Record the same stable domain code that the public client API will
        # raise.  Keeping the raw transport exception here makes backend
        # telemetry depend on grpc internals (and reports ``internal_error``).
        stage = (
            "embedding"
            if operation.startswith("embedding")
            else "retrieval"
            if operation.startswith("retrieval")
            else "generation"
            if operation.startswith("generation")
            else "reranking"
            if operation.startswith("rerank")
            else ""
        )
        mapped = _map_rpc_error_for_stage(exc, stage) if stage else _map_rpc_error(exc)
        execution.record_backend(
            operation,
            elapsed_ms=(perf_counter() - started) * 1000,
            error=mapped,
        )
        raise
    except Exception as exc:
        execution.record_backend(
            operation,
            elapsed_ms=(perf_counter() - started) * 1000,
            error=exc,
        )
        raise
    finally:
        if operation not in execution.backend_timings_ms:
            execution.record_backend(
                operation,
                elapsed_ms=(perf_counter() - started) * 1000,
            )


async def check_target(target: str, timeout: float = 2.0) -> None:
    channel = grpc.aio.insecure_channel(target)
    try:
        stub = services_pb2_grpc.HealthServiceStub(channel)
        response = await stub.Check(services_pb2.HealthRequest(), timeout=timeout)
        if response.status != "SERVING":
            raise BackendUnavailable(f"{target} is {response.status}")
    except grpc.aio.AioRpcError as error:
        raise _map_rpc_error(error) from error
    finally:
        await channel.close()


async def check_target_reachable(target: str, timeout: float = 2.0) -> None:
    """Check that a gRPC process accepts connections, regardless of readiness."""
    channel = grpc.aio.insecure_channel(target)
    try:
        await asyncio.wait_for(channel.channel_ready(), timeout=timeout)
    except asyncio.TimeoutError as error:
        raise BackendUnavailable(f"{target} is not reachable") from error
    finally:
        await channel.close()


def _map_rpc_error(error: grpc.aio.AioRpcError) -> Exception:
    metadata = dict(error.trailing_metadata() or ())
    status = error.code()
    code = metadata.get(ERROR_CODE_METADATA)
    retryable = metadata.get(ERROR_RETRYABLE_METADATA, "false") == "true"
    message = error.details() or status.name
    if code == "RERANK_TIMEOUT":
        return RerankTimeout(message)
    if code == "RERANK_INVALID_ARGUMENT":
        return RerankInvalidArgument(message)
    if code == "RERANK_MODEL_UNAVAILABLE":
        return RerankModelUnavailable(message)
    if code == "RERANK_OBJECT_NOT_FOUND":
        return RerankObjectNotFound(message)
    if code == "RERANK_INTERNAL":
        return RerankInternal(message)
    if code == "embedding_timeout":
        return EmbeddingTimeout(message)
    if code == "retrieval_timeout":
        return RetrievalTimeout(message)
    if code == "generation_timeout":
        return GenerationTimeout(message)
    if code == "deadline_exceeded" or status == grpc.StatusCode.DEADLINE_EXCEEDED:
        return DeadlineExceeded(message)
    if code == "invalid_argument" or status == grpc.StatusCode.INVALID_ARGUMENT:
        return InvalidArgument(message)
    if code == "backend_unavailable" or status == grpc.StatusCode.UNAVAILABLE:
        return BackendUnavailable(message)
    if code == "resource_exhausted" or status == grpc.StatusCode.RESOURCE_EXHAUSTED:
        return ResourceExhausted(message)
    if code == "model_error":
        return ModelError(message)
    if code == "storage_error":
        return StorageError(message)
    if code == "cancelled" or status == grpc.StatusCode.CANCELLED:
        return RequestCancelled(message)
    return RemoteServiceError(code or "internal_error", message, retryable)


def _map_error_detail(detail) -> Exception:
    if detail.code == "RERANK_TIMEOUT":
        return RerankTimeout(detail.message)
    if detail.code == "RERANK_INVALID_ARGUMENT":
        return RerankInvalidArgument(detail.message)
    if detail.code == "RERANK_MODEL_UNAVAILABLE":
        return RerankModelUnavailable(detail.message)
    if detail.code == "RERANK_OBJECT_NOT_FOUND":
        return RerankObjectNotFound(detail.message)
    if detail.code == "RERANK_INTERNAL":
        return RerankInternal(detail.message)
    if detail.code == "embedding_timeout":
        return EmbeddingTimeout(detail.message)
    if detail.code == "retrieval_timeout":
        return RetrievalTimeout(detail.message)
    if detail.code == "generation_timeout":
        return GenerationTimeout(detail.message)
    if detail.code == "deadline_exceeded":
        return DeadlineExceeded(detail.message)
    if detail.code == "invalid_argument":
        return InvalidArgument(detail.message)
    if detail.code == "backend_unavailable":
        return BackendUnavailable(detail.message)
    if detail.code == "resource_exhausted":
        return ResourceExhausted(detail.message)
    if detail.code == "model_error":
        return ModelError(detail.message)
    if detail.code == "storage_error":
        return StorageError(detail.message)
    if detail.code == "cancelled":
        return RequestCancelled(detail.message)
    return RemoteServiceError(
        detail.code or "internal_error",
        detail.message,
        detail.retryable,
    )


def _map_rpc_error_for_stage(
    error: grpc.aio.AioRpcError, stage: str
) -> Exception:
    """Attach a concrete stage to transport-level deadline failures."""
    mapped = _map_rpc_error(error)
    if not isinstance(mapped, DeadlineExceeded):
        return mapped
    timeout_types = {
        "embedding": EmbeddingTimeout,
        "retrieval": RetrievalTimeout,
        "generation": GenerationTimeout,
        "reranking": RerankTimeout,
    }
    error_type = timeout_types.get(stage)
    return error_type(str(mapped)) if error_type else mapped


class GrpcEmbedder:
    """Embedding client that fans a batch out across per-modality replicas.

    一个批次里可以混着不同模态（批量摄取就是这样），而拆分后每个模态在自己的
    Pod 上。客户端按 :mod:`src.embedding.modality` 的唯一一套规则给每个输入判定
    模态，分别发到对应副本，再按原下标把向量拼回去 —— 调用方看到的仍然是
    "一批进、一批出、顺序不变"。

    调用方知道得比类型更准时（例如视频段在 Python 里就是一个 PIL 元组，和"融合
    项"同形）可以用 ``modalities=`` 直接声明，也可以把帧序列包成
    :class:`~src.embedding.modality.VideoFrames`——两条路客户端都不再自行判定。
    """

    def __init__(
        self,
        target: str,
        context: ExecutionContext | None = None,
        max_message_bytes=32 * 1024 * 1024,
        *,
        targets: Mapping[str, str] | None = None,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        max_message_bytes = int(max_message_bytes)
        self.max_message_bytes = max_message_bytes
        self.target = target
        # 没单独配的模态回退到总入口，所以拆分前的部署行为完全不变。
        self.targets = {
            modality: (targets or {}).get(modality) or target
            for modality in embedding_modalities.SERVEABLE_MODALITIES
        }
        self.channel = self._open_channel(target)
        self.stub = services_pb2_grpc.EmbeddingServiceStub(self.channel)
        self._entries: dict[str, tuple[Any, Any]] = {target: (self.channel, self.stub)}
        self.context = context or ExecutionContext()

    def _open_channel(self, target: str):
        return grpc.aio.insecure_channel(
            target,
            options=[
                ("grpc.max_receive_message_length", self.max_message_bytes),
                ("grpc.max_send_message_length", self.max_message_bytes),
            ],
        )

    def _stub_for(self, modality: str):
        """Return the stub serving ``modality``, opening its channel on demand."""
        target = self.targets.get(modality) or self.target
        entry = self._entries.get(target)
        if entry is None:
            channel = self._open_channel(target)
            entry = (channel, services_pb2_grpc.EmbeddingServiceStub(channel))
            self._entries[target] = entry
        return entry[1]

    def _build_request(self, inputs: list[Any], execution: ExecutionContext, role: str):
        typed_inputs = []
        part_messages = []
        part_groups = []
        request_payload_bytes = 0
        for item in inputs:
            if isinstance(item, (tuple, list)):
                if not item:
                    raise InvalidArgument("Embedding parts must not be empty")
                # 一个 tuple 默认是"融合项"（composite）；包成 VideoFrames 才是
                # 一段视频。两者的区别必须在线上就表达出来：服务端按 part 的
                # kind 决定"这一组是拼成 (T,H,W,3) 还是融合成一个向量"。
                video_group = isinstance(item, embedding_modalities.VideoFrames)
                group_parts = []
                for part in item:
                    if video_group and not isinstance(part, Image.Image):
                        raise TypeError(
                            "Video frames must all be PIL images, got "
                            f"{type(part).__name__}"
                        )
                    if isinstance(part, str):
                        group_parts.append(services_pb2.ContentPart(kind="text", text=part))
                        request_payload_bytes += len(part.encode("utf-8"))
                    elif isinstance(part, Image.Image):
                        if (
                            part.width > MAX_IMAGE_EDGE
                            or part.height > MAX_IMAGE_EDGE
                            or part.width * part.height > MAX_IMAGE_PIXELS
                        ):
                            raise ResourceExhausted(
                                "Embedding image dimensions exceed the limit"
                            )
                        buffer = io.BytesIO(); part.save(buffer, format="PNG")
                        kind = "video" if video_group else "image"
                        group_parts.append(services_pb2.ContentPart(kind=kind, media_bytes=buffer.getvalue()))
                        request_payload_bytes += buffer.tell()
                    elif isinstance(part, (bytes, bytearray, memoryview)):
                        payload = bytes(part)
                        group_parts.append(services_pb2.ContentPart(kind="audio", media_bytes=payload))
                        request_payload_bytes += len(payload)
                    elif isinstance(part, np.ndarray):
                        payload = _audio_array_to_wav(part)
                        group_parts.append(services_pb2.ContentPart(kind="audio", media_bytes=payload))
                        request_payload_bytes += len(payload)
                    else:
                        raise TypeError(f"Unsupported embedding part: {type(part).__name__}")
                part_groups.append(services_pb2.EmbedPartGroup(parts=group_parts))
                continue
            if isinstance(item, str):
                if not item.strip():
                    raise InvalidArgument("Embedding text must not be empty")
                encoded = item.encode("utf-8")
                if len(encoded) > self.max_message_bytes:
                    raise ResourceExhausted(
                        "Embedding text exceeds the message size limit"
                    )
                request_payload_bytes += len(encoded)
                typed_inputs.append(services_pb2.EmbedInput(text=item))
            elif isinstance(item, Image.Image):
                if (
                    item.width > MAX_IMAGE_EDGE
                    or item.height > MAX_IMAGE_EDGE
                    or item.width * item.height > MAX_IMAGE_PIXELS
                ):
                    raise ResourceExhausted(
                        "Embedding image dimensions exceed the limit"
                    )
                buffer = io.BytesIO()
                item.save(buffer, format="PNG")
                if buffer.tell() > self.max_message_bytes:
                    raise ResourceExhausted(
                        "Embedding image exceeds the message size limit"
                    )
                typed_inputs.append(
                    services_pb2.EmbedInput(image_bytes=buffer.getvalue())
                )
                request_payload_bytes += buffer.tell()
            elif isinstance(item, (bytes, bytearray, memoryview)):
                payload = bytes(item)
                if len(payload) > self.max_message_bytes:
                    raise ResourceExhausted("Embedding media exceeds the message size limit")
                # Raw media bytes are carried as an opaque audio payload; the
                # dedicated preprocessing service normally decodes them first.
                typed_inputs.append(services_pb2.EmbedInput(audio_bytes=payload))
                request_payload_bytes += len(payload)
            elif isinstance(item, np.ndarray):
                payload = _audio_array_to_wav(item)
                if len(payload) > self.max_message_bytes:
                    raise ResourceExhausted("Embedding audio exceeds the message size limit")
                typed_inputs.append(services_pb2.EmbedInput(audio_bytes=payload))
                request_payload_bytes += len(payload)
            else:
                raise TypeError(
                    f"Unsupported remote embedding input: {type(item).__name__}"
                )
        if request_payload_bytes > self.max_message_bytes:
            raise ResourceExhausted(
                "Embedding request exceeds the message size limit"
            )
        request = services_pb2.EmbedRequest(
            context=to_proto(execution),
            role=role,
            typed_inputs=typed_inputs,
            parts=part_messages,
            part_groups=part_groups,
        )
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted(
                "Embedding request exceeds the message size limit"
            )
        return request

    async def _embed_once(
        self,
        stub,
        request,
        execution: ExecutionContext,
        expected: int,
    ) -> list[list[float]]:
        call = stub.Embed(request, timeout=rpc_timeout(execution))
        try:
            response = await _await_rpc(call, execution, "embedding.rpc")
        except asyncio.CancelledError:
            execution.cancel()
            call.cancel()
            raise
        except grpc.aio.AioRpcError as error:
            raise _map_rpc_error_for_stage(error, "embedding") from error
        if len(response.embeddings) != expected:
            raise ModelError(
                "Embedding service returned an unexpected vector count"
            )
        if response.model_revision:
            execution.model_revision = response.model_revision
        # ``uint64`` timing fields do not have proto3 presence semantics.  A
        # zero value is still a valid measurement (for example, an immediate
        # queue admission), so retain it instead of treating it as missing.
        # 拆分成多个副本后每个模态各回一份耗时，这里累加，得到一个批次的总额。
        execution.backend_timings_ms["embedding.inference"] = (
            execution.backend_timings_ms.get("embedding.inference", 0.0)
            + float(response.elapsed_ms)
        )
        execution.backend_timings_ms["embedding.queue_wait"] = (
            execution.backend_timings_ms.get("embedding.queue_wait", 0.0)
            + float(response.queue_wait_ms)
        )
        vectors = [list(vector.values) for vector in response.embeddings]
        if vectors:
            dimension = response.dimension or len(vectors[0])
            if dimension <= 0:
                raise ModelError("Embedding service returned empty vectors")
            if any(len(vector) != dimension for vector in vectors):
                raise ModelError("Embedding service returned inconsistent dimensions")
            try:
                if not all(math.isfinite(float(value)) for vector in vectors for value in vector):
                    raise ModelError("Embedding service returned non-finite values")
            except (TypeError, ValueError) as exc:
                raise ModelError("Embedding service returned invalid vectors") from exc
        return vectors

    async def encode_queries(
        self, inputs: list[Any], *, context: ExecutionContext | None = None,
        role: str = "query", modalities: list[str] | None = None,
    ) -> list[list[float]]:
        execution = context or self.context
        execution.ensure_active()
        if not inputs:
            raise InvalidArgument("Embedding inputs must not be empty")
        if modalities is None:
            try:
                grouped = embedding_modalities.group_indices_by_modality(inputs)
            except TypeError as exc:
                raise InvalidArgument(str(exc)) from exc
        else:
            if len(modalities) != len(inputs):
                raise InvalidArgument(
                    "modalities must provide one entry per embedding input"
                )
            grouped: dict[str, list[int]] = {}
            for index, modality in enumerate(modalities):
                grouped.setdefault(modality, []).append(index)
        if len(grouped) == 1:
            modality, indices = next(iter(grouped.items()))
            request = self._build_request(
                [inputs[index] for index in indices], execution, role
            )
            return await self._embed_once(
                self._stub_for(modality), request, execution, len(indices)
            )
        merged: list[Any] = [None] * len(inputs)
        for modality, indices in grouped.items():
            request = self._build_request(
                [inputs[index] for index in indices], execution, role
            )
            vectors = await self._embed_once(
                self._stub_for(modality), request, execution, len(indices)
            )
            for slot, vector in zip(indices, vectors):
                merged[slot] = vector
        return merged

    async def encode_documents(
        self,
        inputs: list[Any],
        *,
        context: ExecutionContext | None = None,
        modalities: list[str] | None = None,
    ):
        return await self.encode_queries(
            inputs, context=context, role="document", modalities=modalities
        )

    def bind(self, context: ExecutionContext):
        return _BoundEmbedder(self, context)

    async def close(self) -> None:
        for channel, _stub in self._entries.values():
            await channel.close()


class GrpcRetriever:
    def __init__(
        self,
        target: str,
        context: ExecutionContext | None = None,
        max_message_bytes=32 * 1024 * 1024,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        max_message_bytes = int(max_message_bytes)
        self.max_message_bytes = max_message_bytes
        self.channel = grpc.aio.insecure_channel(
            target,
            options=[
                ("grpc.max_receive_message_length", max_message_bytes),
                ("grpc.max_send_message_length", max_message_bytes),
            ],
        )
        self.stub = services_pb2_grpc.RetrievalServiceStub(self.channel)
        self.context = context or ExecutionContext()

    async def search(
        self,
        query_embedding: Any,
        top_k: int = 10,
        filter_expr: str | None = None,
        *,
        context: ExecutionContext | None = None,
    ) -> list[dict[str, Any]]:
        execution = context or self.context
        execution.ensure_active()
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise InvalidArgument("top_k must be between 1 and 100")
        try:
            query_values = [float(value) for value in query_embedding]
        except (TypeError, ValueError) as exc:
            raise InvalidArgument("Query embedding must be numeric") from exc
        if not query_values or not all(math.isfinite(value) for value in query_values):
            raise InvalidArgument("Query embedding must be a finite vector")
        modality_filter = ""
        if filter_expr:
            prefix = 'modality == "'
            if not (
                filter_expr.startswith(prefix)
                and filter_expr.endswith('"')
                and len(filter_expr) > len(prefix)
            ):
                raise InvalidArgument("Unsupported modality filter expression")
            modality_filter = filter_expr[len(prefix) : -1]
        request = services_pb2.RetrieveRequest(
            context=to_proto(execution),
            query_embedding=services_pb2.Vector(values=query_values),
            top_k=top_k,
            modality_filter=modality_filter,
        )
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted(
                "Retrieval request exceeds the message size limit"
            )
        call = self.stub.Retrieve(request, timeout=rpc_timeout(execution))
        try:
            response = await _await_rpc(call, execution, "retrieval.rpc")
        except asyncio.CancelledError:
            execution.cancel()
            call.cancel()
            raise
        except grpc.aio.AioRpcError as error:
            raise _map_rpc_error_for_stage(error, "retrieval") from error
        if response.model_revision:
            execution.model_revision = response.model_revision
        execution.backend_timings_ms["milvus.search"] = float(response.elapsed_ms)
        if response.backend_timings_json:
            try:
                backend_timings = json.loads(response.backend_timings_json)
                if isinstance(backend_timings, dict):
                    execution.backend_timings_ms.update(
                        {
                            str(key): float(value)
                            for key, value in backend_timings.items()
                            if isinstance(value, (int, float))
                        }
                    )
            except (TypeError, ValueError):
                # The response is still usable; malformed optional metrics
                # must not hide otherwise valid retrieval candidates.
                pass
        results = []
        if len(response.candidates) > top_k:
            raise StorageError(
                "Retrieval service returned more candidates than requested"
            )
        for item in response.candidates:
            if len(item.metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
                raise StorageError("Retrieval returned oversized metadata")
            if len(item.source.encode("utf-8")) > MAX_SOURCE_BYTES:
                raise StorageError("Retrieval returned oversized source")
            if len(item.modality.encode("utf-8")) > MAX_MODALITY_BYTES:
                raise StorageError("Retrieval returned oversized modality")
            try:
                metadata = json.loads(item.metadata_json or "{}")
            except (TypeError, ValueError) as exc:
                raise StorageError("Retrieval returned invalid metadata") from exc
            if not isinstance(metadata, dict):
                raise StorageError("Retrieval returned invalid metadata")
            try:
                score = float(item.score)
                # ``retrieval_score`` is an explicit field in the current
                # contract.  Do not use the scalar default as an "unset"
                # marker: zero is a valid similarity score.
                retrieval_score = float(item.retrieval_score)
            except (TypeError, ValueError, OverflowError) as exc:
                raise StorageError("Retrieval returned invalid scores") from exc
            # Older servers predate field 6 and therefore serialize the
            # proto3 scalar default.  Retrieval responses historically used
            # ``score`` for this value, so recover it when the new field is
            # absent in practice while preserving legitimate zero scores.
            if retrieval_score == 0.0 and score != 0.0:
                retrieval_score = score
            if not math.isfinite(score) or not math.isfinite(retrieval_score):
                raise StorageError("Retrieval returned non-finite scores")
            results.append(
                {
                    "id": item.id,
                    "score": score,
                    "retrieval_score": retrieval_score,
                    "source": item.source,
                    "modality": item.modality,
                    "metadata": metadata,
                }
            )
        return results

    async def get_collection_stats(
        self, *, context: ExecutionContext | None = None
    ) -> dict[str, Any]:
        execution = context or self.context
        execution.ensure_active()
        request = services_pb2.CollectionStatsRequest(
            context=to_proto(execution)
        )
        call = self.stub.CollectionStats(
            request, timeout=rpc_timeout(execution)
        )
        try:
            response = await _await_rpc(call, execution, "retrieval.stats_rpc")
        except asyncio.CancelledError:
            execution.cancel()
            call.cancel()
            raise
        except grpc.aio.AioRpcError as error:
            raise _map_rpc_error_for_stage(error, "retrieval") from error
        execution.backend_timings_ms["milvus.stats"] = float(response.elapsed_ms)
        try:
            stats = json.loads(response.stats_json or "{}")
        except (TypeError, ValueError) as exc:
            raise StorageError("Retrieval returned invalid collection stats") from exc
        if not isinstance(stats, dict):
            raise StorageError("Retrieval returned invalid collection stats")
        return stats

    async def close(self) -> None:
        await self.channel.close()

    def bind(self, context: ExecutionContext):
        return _BoundRetriever(self, context)


class GrpcReranker:
    def __init__(
        self,
        target: str,
        context: ExecutionContext | None = None,
        max_message_bytes: int = 32 * 1024 * 1024,
        timeout_seconds: float = 15.0,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        max_message_bytes = int(max_message_bytes)
        self.max_message_bytes = max_message_bytes
        self.channel = grpc.aio.insecure_channel(
            target,
            options=[
                ("grpc.max_receive_message_length", max_message_bytes),
                ("grpc.max_send_message_length", max_message_bytes),
            ],
        )
        self.stub = services_pb2_grpc.RerankerServiceStub(self.channel)
        self.context = context or ExecutionContext()
        self.timeout_seconds = float(timeout_seconds)

    async def rerank(
        self,
        query: Any,
        candidates: list[Candidate],
        top_k: int = 10,
        *,
        context: ExecutionContext | None = None,
    ) -> list[Candidate]:
        execution = context or self.context
        execution.ensure_active()
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
            or top_k > 100
        ):
            raise RerankInvalidArgument("top_k must be an integer")
        if not candidates or not 1 <= top_k <= len(candidates):
            raise RerankInvalidArgument("top_k must be within candidate count")
        if isinstance(query, str):
            if not query.strip():
                raise RerankInvalidArgument("Rerank query text must not be empty")
            query_message = services_pb2.RerankQuery(text=query)
        elif isinstance(query, Image.Image):
            if (
                query.width > MAX_IMAGE_EDGE
                or query.height > MAX_IMAGE_EDGE
                or query.width * query.height > MAX_IMAGE_PIXELS
            ):
                raise ResourceExhausted("Rerank query image dimensions exceed the limit")
            buffer = io.BytesIO()
            query.save(buffer, format="PNG")
            if buffer.tell() > MAX_RERANK_IMAGE_BYTES:
                raise ResourceExhausted("Rerank query image is too large")
            query_message = services_pb2.RerankQuery(image_bytes=buffer.getvalue())
        else:
            raise TypeError(f"Unsupported remote reranking input: {type(query).__name__}")
        try:
            candidate_ids = set()
            rerank_candidates = [
                self._to_rerank_request_candidate(item, candidate_ids)
                for item in candidates
            ]
        except (TypeError, ValueError, OverflowError) as exc:
            raise RerankInvalidArgument(
                "Candidate metadata is not JSON serializable"
            ) from exc
        request_payload_bytes = len(query_message.SerializeToString()) + sum(
            len(item.source.encode("utf-8"))
            + len(item.modality.encode("utf-8"))
            + len(item.metadata_json.encode("utf-8"))
            for item in rerank_candidates
        )
        if request_payload_bytes > self.max_message_bytes:
            raise ResourceExhausted("Rerank request exceeds the message size limit")
        request = services_pb2.RerankRequest(
            context=to_proto(execution), query=query_message, top_k=top_k,
            candidates=rerank_candidates,
        )
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted(
                "Rerank request exceeds the message size limit"
            )
        request_timeout = rpc_timeout(execution)
        timeout = (
            self.timeout_seconds
            if request_timeout is None
            else min(request_timeout, self.timeout_seconds)
        )
        call = self.stub.Rerank(request, timeout=timeout)
        try:
            response = await _await_rpc(call, execution, "rerank.rpc")
        except asyncio.CancelledError:
            execution.cancel()
            call.cancel()
            raise
        except grpc.aio.AioRpcError as error:
            mapped = _map_rpc_error(error)
            if isinstance(mapped, DeadlineExceeded):
                mapped = RerankTimeout(str(mapped))
            elif isinstance(mapped, BackendUnavailable):
                mapped = RerankModelUnavailable(str(mapped))
            elif isinstance(mapped, StorageError):
                mapped = RerankObjectNotFound(str(mapped))
            elif isinstance(mapped, ModelError):
                mapped = RerankInternal(str(mapped))
            raise mapped from error
        # Preserve the server-side inference measurement before validating the
        # candidate payload so malformed responses still retain diagnostics.
        execution.backend_timings_ms["reranker.inference"] = float(
            response.elapsed_ms
        )
        ranked: list[Candidate] = []
        if len(response.candidates) > top_k:
            raise RerankInternal("Reranker returned too many candidates")
        seen_ids: set[int] = set()
        candidate_ids = {candidate.id for candidate in candidates}
        original_retrieval_scores = {
            candidate.id: float(
                candidate.retrieval_score
                if candidate.retrieval_score is not None
                else candidate.score
            )
            for candidate in candidates
        }
        for item in response.candidates:
            if item.id in seen_ids:
                raise RerankInternal("Reranker returned duplicate candidates")
            seen_ids.add(item.id)
            try:
                metadata = json.loads(item.metadata_json or "{}")
            except (TypeError, ValueError) as exc:
                raise RerankInternal("Reranker returned invalid metadata") from exc
            if not isinstance(metadata, dict):
                raise RerankInternal("Reranker returned invalid metadata")
            if len(item.metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
                raise RerankInternal("Reranker returned oversized metadata")
            if len(item.source.encode("utf-8")) > MAX_SOURCE_BYTES:
                raise RerankInternal("Reranker returned oversized source")
            if len(item.modality.encode("utf-8")) > MAX_MODALITY_BYTES:
                raise RerankInternal("Reranker returned oversized modality")
            if item.id not in candidate_ids:
                raise RerankInternal("Reranker returned an unknown candidate")
            try:
                retrieval_score = float(item.retrieval_score)
                rerank_score = float(item.rerank_score)
            except (TypeError, ValueError, OverflowError) as exc:
                raise RerankInternal("Reranker returned invalid scores") from exc
            if retrieval_score == 0.0 and original_retrieval_scores.get(item.id, 0.0) != 0.0:
                retrieval_score = original_retrieval_scores[item.id]
            if not math.isfinite(retrieval_score) or not math.isfinite(rerank_score):
                raise RerankInternal("Reranker returned non-finite scores")
            metadata["retrieval_score"] = retrieval_score
            ranked.append(
                Candidate(
                    id=item.id,
                    score=rerank_score,
                    source=item.source,
                    modality=item.modality,
                    metadata=metadata,
                    retrieval_score=retrieval_score,
                    rerank_score=rerank_score,
                )
            )
        if response.model_revision:
            execution.model_revision = response.model_revision
        return ranked

    async def rerank_multimodal(self, query, candidates, top_k=10, *, context=None):
        from src.reranker.projector import RerankInputProjector
        # 纯文本查询（/query/text 以及没有 QueryInput 契约的 /queries）传进来的是
        # str，/query/image 传进来的是解码后的 PIL 图片；projector 只接受
        # QueryInput，这里统一归一化，避免图片查询在 __post_init__ 之后炸掉。
        if not isinstance(query, QueryInput):
            query = QueryInput.normalize(query)
        projected = RerankInputProjector().project(query, candidates)
        # Image/video material is loaded by the remote reranker from object
        # storage; only audio candidates need a persisted transcript before
        # they can be sent through the text-only fallback route.
        accepted = [
            candidate for candidate in candidates
            if candidate.modality not in {"audio_segment"}
            or candidate.metadata.get("derived_text")
            or candidate.metadata.get("transcript")
            or candidate.metadata.get("caption")
        ]
        if not accepted:
            return list(candidates)[:top_k]
        query_value = projected.query
        if isinstance(query_value, tuple):
            query_value = "\n".join(str(value) for value in query_value)
        ranked = await self.rerank(query_value, accepted, min(top_k, len(accepted)), context=context)
        ranked_ids = {item.id for item in ranked}
        for candidate in candidates:
            if candidate.id not in ranked_ids:
                metadata = dict(candidate.metadata)
                metadata["rerank_skipped_reason"] = projected.skipped.get(candidate.id, "not_selected")
                ranked.append(Candidate(candidate.id, candidate.score, candidate.source, candidate.modality,
                    metadata, retrieval_score=candidate.retrieval_score))
        return ranked[:top_k]

    def bind(self, context: ExecutionContext):
        return _BoundReranker(self, context)

    async def close(self) -> None:
        await self.channel.close()

    @staticmethod
    def _to_rerank_request_candidate(item: Candidate, seen_ids: set[int]):
        if item.id in seen_ids:
            raise RerankInvalidArgument("Rerank candidates must have unique IDs")
        seen_ids.add(item.id)
        metadata_json = json.dumps(
            item.metadata, ensure_ascii=False, allow_nan=False
        )
        if len(metadata_json.encode("utf-8")) > MAX_METADATA_BYTES:
            raise ResourceExhausted(
                f"Candidate metadata exceeds the {MAX_METADATA_BYTES}-byte limit"
            )
        if len(item.source.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ResourceExhausted(
                f"Candidate source exceeds the {MAX_SOURCE_BYTES}-byte limit"
            )
        if len(item.modality.encode("utf-8")) > MAX_MODALITY_BYTES:
            raise ResourceExhausted(
                f"Candidate modality exceeds the {MAX_MODALITY_BYTES}-byte limit"
            )
        retrieval_score = (
            item.retrieval_score if item.retrieval_score is not None else item.score
        )
        if not math.isfinite(float(retrieval_score)):
            raise RerankInvalidArgument("Candidate retrieval score must be finite")
        return services_pb2.RerankCandidate(
            id=item.id,
            source=item.source,
            modality=item.modality,
            metadata_json=metadata_json,
            retrieval_score=float(retrieval_score),
        )



class GrpcMediaPreprocessor:
    """Client for the standalone media preprocessing service.

    The client intentionally returns the same ``ProcessedChunk`` contract as
    the local processor, allowing ingestion workers to switch transport
    without changing metadata or embedding behavior.
    """

    def __init__(self, target: str, context: ExecutionContext | None = None,
                 max_message_bytes: int = 32 * 1024 * 1024,
                 timeout_seconds: float = 120.0, retries: int = 2):
        if not isinstance(target, str) or not target.strip():
            raise ValueError("media preprocessing target must not be empty")
        if max_message_bytes < 1 or timeout_seconds <= 0 or retries < 0:
            raise ValueError("invalid media preprocessing client limits")
        self.max_message_bytes = int(max_message_bytes)
        self.timeout_seconds = float(timeout_seconds)
        self.retries = int(retries)
        self.context = context or ExecutionContext()
        self.channel = grpc.aio.insecure_channel(
            target,
            options=[
                ("grpc.max_receive_message_length", self.max_message_bytes),
                ("grpc.max_send_message_length", self.max_message_bytes),
            ],
        )
        self.stub = services_pb2_grpc.MediaPreprocessServiceStub(self.channel)

    async def preprocess(self, media_bytes: bytes, *, mime_type: str = "",
                         object_key: str = "", document_id: str = "",
                         context: ExecutionContext | None = None):
        execution = context or self.context
        execution.ensure_active()
        payload = bytes(media_bytes)
        if not payload:
            raise InvalidArgument("media_bytes is required")
        if len(payload) > self.max_message_bytes:
            raise ResourceExhausted("Media preprocessing request is too large")
        request = services_pb2.MediaPreprocessRequest(
            context=to_proto(execution), object_key=object_key,
            mime_type=mime_type, media_bytes=payload, document_id=document_id,
            pipeline_revision=execution.pipeline_revision,
        )
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted("Media preprocessing request is too large")
        timeout = rpc_timeout(execution)
        timeout = self.timeout_seconds if timeout is None else min(timeout, self.timeout_seconds)
        response = None
        for attempt in range(self.retries + 1):
            call = self.stub.Preprocess(request, timeout=timeout)
            try:
                response = await _await_rpc(call, execution, "media_preprocess.rpc")
                break
            except asyncio.CancelledError:
                execution.cancel(); call.cancel(); raise
            except grpc.aio.AioRpcError as exc:
                if exc.code() not in {
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.StatusCode.DEADLINE_EXCEEDED,
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                } or attempt >= self.retries:
                    raise _map_rpc_error(exc) from exc
                await asyncio.sleep(min(2 ** attempt, 5))
        if response is None:
            raise BackendUnavailable("Media preprocessing returned no response")
        from src.document_processor.base import ProcessedChunk
        chunks = []
        for item in response.chunks:
            metadata = json.loads(item.metadata_json or "{}")
            if not isinstance(metadata, dict):
                raise StorageError("Media preprocessing returned invalid metadata")
            content: Any = []
            if item.frames:
                frames = []
                for frame_payload in item.frames:
                    try:
                        image = Image.open(io.BytesIO(frame_payload)).convert("RGB")
                        image.load(); frames.append(image)
                    except Exception as exc:
                        raise StorageError("Media preprocessing returned invalid frame") from exc
                content = tuple(frames)
            elif item.representative_frame:
                try:
                    content = Image.open(io.BytesIO(item.representative_frame)).convert("RGB")
                    content.load()
                except Exception as exc:
                    raise StorageError("Media preprocessing returned invalid frame") from exc
            elif item.content_bytes:
                content = np.frombuffer(item.content_bytes, dtype=np.float32)
            chunks.append(ProcessedChunk(
                content, item.modality, metadata,
                document_id=document_id or None,
                segment_id=item.segment_id or None,
                start_seconds=item.start_seconds,
                end_seconds=item.end_seconds,
                derived_text=item.derived_text or None,
                representative_frame=(content[len(content)//2] if isinstance(content, tuple) and content else content if isinstance(content, Image.Image) else None),
                model_revision=response.model_revision,
                pipeline_revision=response.pipeline_revision,
            ))
        return chunks

    def bind(self, context: ExecutionContext):
        return _BoundMediaPreprocessor(self, context)

    async def close(self) -> None:
        await self.channel.close()



class GrpcGenerator:
    def __init__(
        self,
        target: str,
        context: ExecutionContext | None = None,
        max_message_bytes=32 * 1024 * 1024,
    ):
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, (int, float))
            or max_message_bytes < 1
        ):
            raise ValueError("max_message_bytes must be positive")
        max_message_bytes = int(max_message_bytes)
        self.max_message_bytes = max_message_bytes
        self.channel = grpc.aio.insecure_channel(
            target,
            options=[
                ("grpc.max_receive_message_length", max_message_bytes),
                ("grpc.max_send_message_length", max_message_bytes),
            ],
        )
        self.stub = services_pb2_grpc.GenerationServiceStub(self.channel)
        self.context = context or ExecutionContext()

    async def generate(
        self,
        *,
        query: str,
        context: str,
        parts: list[Any] | None = None,
        execution_context: ExecutionContext | None = None,
        image_urls: list[str] | None = None,
    ) -> GenerationResult:
        execution = execution_context or self.context
        execution.ensure_active()
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgument("Generation query must not be empty")
        if len(query) > MAX_GENERATION_QUERY_CHARS:
            raise ResourceExhausted("Generation query exceeds size limit")
        if not isinstance(context, str) or len(context) > MAX_GENERATION_CONTEXT_CHARS:
            raise ResourceExhausted("Generation context exceeds size limit")
        if len(query.encode("utf-8")) + len(context.encode("utf-8")) > self.max_message_bytes:
            raise ResourceExhausted("Generation request exceeds the message size limit")
        request = services_pb2.GenerateRequest(
            context=to_proto(execution),
            query=query,
            assembled_context=context,
            parts=self._generation_parts(parts, image_urls),
        )
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted(
                "Generation request exceeds the message size limit"
            )
        call = self.stub.Generate(request, timeout=rpc_timeout(execution))
        try:
            response = await _await_rpc(call, execution, "generation.rpc")
        except asyncio.CancelledError:
            execution.cancel()
            call.cancel()
            raise
        except grpc.aio.AioRpcError as error:
            raise _map_rpc_error_for_stage(error, "generation") from error
        execution.backend_timings_ms["generation.inference"] = float(
            response.elapsed_ms
        )
        try:
            usage = json.loads(response.usage_json or "{}")
        except (TypeError, ValueError) as exc:
            raise ModelError("Generation returned invalid usage metadata") from exc
        if not isinstance(usage, dict):
            raise ModelError("Generation returned invalid usage metadata")
        if not isinstance(response.answer, str) or not isinstance(response.model, str):
            raise ModelError("Generation returned invalid result")
        return GenerationResult(
            answer=response.answer,
            model=response.model,
            usage=usage,
        )

    async def stream(
        self,
        *,
        query: str,
        context: str,
        parts: list[Any] | None = None,
        execution_context: ExecutionContext | None = None,
        image_urls: list[str] | None = None,
    ) -> AsyncIterator[str]:
        execution = execution_context or self.context
        execution.ensure_active()
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgument("Generation query must not be empty")
        if len(query) > MAX_GENERATION_QUERY_CHARS:
            raise ResourceExhausted("Generation query exceeds size limit")
        if not isinstance(context, str) or len(context) > MAX_GENERATION_CONTEXT_CHARS:
            raise ResourceExhausted("Generation context exceeds size limit")
        if len(query.encode("utf-8")) + len(context.encode("utf-8")) > self.max_message_bytes:
            raise ResourceExhausted("Generation request exceeds the message size limit")
        request = services_pb2.GenerateRequest(
            context=to_proto(execution),
            query=query,
            assembled_context=context,
            stream=True,
            parts=self._generation_parts(parts, image_urls),
        )
        if request.ByteSize() > self.max_message_bytes:
            raise ResourceExhausted(
                "Generation request exceeds the message size limit"
            )
        call = self.stub.GenerateStream(
            request, timeout=rpc_timeout(execution)
        )
        started = perf_counter()
        try:
            async for chunk in call:
                # Only the terminal chunk carries the server-side inference
                # duration.  A non-terminal elapsed field must never replace
                # that value with a partial/token duration.
                if chunk.done:
                    execution.backend_timings_ms["generation.inference"] = float(
                        chunk.elapsed_ms
                    )
                if chunk.HasField("error"):
                    raise _map_error_detail(chunk.error)
                if chunk.text:
                    yield chunk.text
        except asyncio.CancelledError:
            execution.record_backend(
                "generation.stream_rpc",
                elapsed_ms=(perf_counter() - started) * 1000,
                error=RequestCancelled("Generation stream was cancelled"),
            )
            execution.cancel()
            call.cancel()
            raise
        except grpc.aio.AioRpcError as error:
            mapped = _map_rpc_error_for_stage(error, "generation")
            execution.record_backend(
                "generation.stream_rpc",
                elapsed_ms=(perf_counter() - started) * 1000,
                error=mapped,
            )
            raise mapped from error
        except Exception as error:
            # Stream-level ErrorDetail messages are converted to domain
            # exceptions in the loop above, so capture those failures here as
            # well instead of reporting a successful transport call.
            execution.record_backend(
                "generation.stream_rpc",
                elapsed_ms=(perf_counter() - started) * 1000,
                error=error,
            )
            raise
        finally:
            if "generation.stream_rpc" not in execution.backend_timings_ms:
                execution.record_backend(
                    "generation.stream_rpc",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            call.cancel()

    async def close(self) -> None:
        await self.channel.close()

    @staticmethod
    def _generation_parts(parts: list[Any] | None, image_urls: list[str] | None = None):
        """Preserve image content on the existing ContentPart wire contract."""
        messages = []
        for part in parts or []:
            kind = getattr(part, "kind", "media")
            value = getattr(part, "value", None)
            if kind == "text":
                messages.append(services_pb2.ContentPart(kind="text", text=str(value or "")))
            elif kind == "image":
                ref = getattr(part, "media_ref", None)
                if value is not None:
                    messages.append(services_pb2.ContentPart(kind="image", media_bytes=image_url_bytes(image_data_url(value))))
                elif ref is not None and ref.data_url:
                    messages.append(services_pb2.ContentPart(kind="image", media_bytes=image_url_bytes(ref.data_url)))
                else:
                    raise InvalidArgument("Generation image references must be resolved before sending")
            else:
                messages.append(services_pb2.ContentPart(kind=str(kind)))
        for url in image_urls or []:
            messages.append(services_pb2.ContentPart(kind="image", media_bytes=image_url_bytes(url)))
        if sum(message.kind == "image" for message in messages) > 16:
            raise ResourceExhausted("Generation image count exceeds limit")
        return messages

    def bind(self, context: ExecutionContext):
        return _BoundGenerator(self, context)


class _BoundEmbedder:
    """Per-request view over a shared gRPC embedding client."""

    def __init__(self, client: GrpcEmbedder, context: ExecutionContext):
        self.client = client
        self.context = context

    async def encode_queries(
        self, inputs: list[Any], *, modalities: list[str] | None = None
    ):
        return await self.client.encode_queries(
            inputs, context=self.context, modalities=modalities
        )

    async def encode_documents(
        self, inputs: list[Any], *, modalities: list[str] | None = None
    ):
        return await self.client.encode_documents(
            inputs, context=self.context, modalities=modalities
        )

    async def close(self) -> None:
        # The pool owns the channel; request cleanup must not close it.
        return None


class _BoundRetriever:
    def __init__(self, client: GrpcRetriever, context: ExecutionContext):
        self.client = client
        self.context = context

    async def search(self, query_embedding, top_k=10, filter_expr=None):
        return await self.client.search(
            query_embedding,
            top_k=top_k,
            filter_expr=filter_expr,
            context=self.context,
        )

    async def get_collection_stats(self):
        return await self.client.get_collection_stats(context=self.context)

    async def close(self) -> None:
        return None


class _BoundReranker:
    def __init__(self, client: GrpcReranker, context: ExecutionContext):
        self.client = client
        self.context = context

    async def rerank(self, query, candidates, top_k=10):
        return await self.client.rerank(
            query, candidates, top_k=top_k, context=self.context
        )

    async def rerank_multimodal(self, query, candidates, top_k=10):
        return await self.client.rerank_multimodal(
            query, candidates, top_k=top_k, context=self.context
        )

    async def close(self) -> None:
        return None


class _BoundMediaPreprocessor:
    def __init__(self, client: GrpcMediaPreprocessor, context: ExecutionContext):
        self.client = client
        self.context = context

    async def preprocess(self, media_bytes: bytes, **kwargs):
        return await self.client.preprocess(
            media_bytes, context=self.context, **kwargs
        )

    async def close(self) -> None:
        return None


class _BoundGenerator:
    def __init__(self, client: GrpcGenerator, context: ExecutionContext):
        self.client = client
        self.context = context

    async def generate(self, *, query: str, context: str, image_urls: list[str] | None = None):
        return await self.client.generate(
            query=query, context=context, execution_context=self.context, image_urls=image_urls
        )

    async def stream(self, *, query: str, context: str, image_urls: list[str] | None = None):
        async for token in self.client.stream(
            query=query, context=context, execution_context=self.context, image_urls=image_urls
        ):
            yield token

    async def close(self) -> None:
        return None


class GrpcClientPool:
    """Own long-lived channels and expose request-bound protocol adapters."""

    def __init__(
        self,
        *,
        embedding_target: str,
        retrieval_target: str,
        reranker_target: str | None = None,
        generation_target: str | None = None,
        reranker_enabled: bool = False,
        reranker_timeout_seconds: float = 15.0,
        max_message_bytes: int = 32 * 1024 * 1024,
        embedding_targets: Mapping[str, str] | None = None,
    ):
        if reranker_enabled and (
            not isinstance(reranker_target, str) or not reranker_target.strip()
        ):
            raise ValueError(
                "reranker_target is required when reranker_enabled is true"
            )
        self.embedding = GrpcEmbedder(
            embedding_target,
            None,
            max_message_bytes,
            targets=embedding_targets,
        )
        self.retrieval = GrpcRetriever(
            retrieval_target, None, max_message_bytes
        )
        self._health_stubs = {
            "embedding": services_pb2_grpc.HealthServiceStub(
                self.embedding.channel
            ),
            "retrieval": services_pb2_grpc.HealthServiceStub(
                self.retrieval.channel
            ),
        }
        self.targets = {
            "embedding": embedding_target,
            "retrieval": retrieval_target,
        }
        # health 只探总入口：拆分部署时它指向某个真实副本的 Service，语义是
        # "embedding 这一层有没有人"，逐模态的健康度由各自的请求暴露。
        self.embedding_targets = dict(self.embedding.targets)
        self.reranker = None
        if reranker_enabled:
            self.reranker = GrpcReranker(
                reranker_target,
                None,
                max_message_bytes,
                reranker_timeout_seconds,
            )
            self._health_stubs["reranker"] = services_pb2_grpc.HealthServiceStub(
                self.reranker.channel
            )
            self.targets["reranker"] = reranker_target
        self.generation = None
        if generation_target:
            self.generation = GrpcGenerator(
                generation_target, None, max_message_bytes
            )
            self._health_stubs["generation"] = services_pb2_grpc.HealthServiceStub(
                self.generation.channel
            )
            self.targets["generation"] = generation_target

    async def check(self, name: str, timeout: float = 2.0) -> None:
        """Check service readiness using the pool's existing channel."""
        stub = self._health_stubs[name]
        try:
            response = await stub.Check(
                services_pb2.HealthRequest(), timeout=timeout
            )
        except grpc.aio.AioRpcError as error:
            raise _map_rpc_error(error) from error
        if response.status != "SERVING":
            raise BackendUnavailable(f"{self.targets[name]} is {response.status}")

    def bind(self, context: ExecutionContext):
        return (
            self.embedding.bind(context),
            self.retrieval.bind(context),
            self.reranker.bind(context) if self.reranker else None,
            self.generation.bind(context) if self.generation else None,
        )

    async def close(self) -> None:
        clients = [self.embedding, self.retrieval, self.reranker, self.generation]
        for client in clients:
            if client is not None:
                await client.close()
