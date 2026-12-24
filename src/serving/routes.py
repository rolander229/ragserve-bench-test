"""API route definitions."""

import asyncio
from contextvars import ContextVar
import hashlib
import io
import json
import tempfile
import base64
from collections.abc import AsyncIterator
from pathlib import Path
from pathlib import PurePosixPath

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Header,
    HTTPException,
    UploadFile,
    Query,
)
from fastapi.responses import StreamingResponse
from loguru import logger
from PIL import Image

from src.core import (
    ExecutionContext,
    GenerationCompleter,
    LlmNextHopPlanner,
    LocalEmbedderAdapter,
    LocalRetrieverAdapter,
    MultiHopOrchestrator,
    QueryInput,
    QueryOrchestrator,
    RetrievalPolicy,
    MediaValidator,
)
from src.core.errors import (
    ActiveJobConflict,
    BackendUnavailable,
    DeadlineExceeded,
    EmbeddingTimeout,
    GenerationTimeout,
    IdempotencyConflict,
    InvalidArgument,
    JobNotCancellable,
    JobNotRetryable,
    ModelError,
    RagbenchError,
    RequestCancelled,
    RetrievalTimeout,
    RerankInternal,
    ResourceExhausted,
    StorageError,
)
from src.core.storage import MetadataRepository, ObjectStore
from src.embedding import EmbeddingService
from src.ingestion import IngestPipeline
from src.rpc.clients import (
    GrpcEmbedder,
    GrpcClientPool,
    GrpcRetriever,
    GrpcReranker,
    check_target,
    check_target_reachable,
)
from src.vectorstore import MilvusVectorStore

from .generation import DisabledGenerationAdapter, GenerationAdapter
from .schemas import (
    DocumentAcceptedResponse,
    DocumentListResponse,
    DocumentResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    JobListResponse,
    JobResponse,
    QueryRequest,
    QueryResponse,
    SearchResponse,
    SearchResult,
    TextQueryRequest,
    Modality,
)

router = APIRouter()

# These will be injected by app.py during lifespan
embedding_service: EmbeddingService | None = None
vector_store: MilvusVectorStore | None = None
ingest_pipeline: IngestPipeline | None = None
document_root: str = "/data/documents"
generation_adapter: GenerationAdapter = DisabledGenerationAdapter()
generation_enable_vision: bool = False
job_repository: MetadataRepository | None = None
object_store_root: str = "/data/objects"
object_store: ObjectStore | None = None
deployment_mode: str = "local"
embedding_grpc_target: str = "embedding:50051"
#: 模态 -> gRPC target。拆分后 ``embedding_grpc_target`` 只是总入口（本环境指向
#: text 副本），单探它无法判断另外四个副本的死活，所以把整张路由表也注入进来，
#: 让 /health 能逐副本上报。空字典 = 拆分前的单副本部署。
embedding_modality_targets: dict[str, str] = {}
retrieval_grpc_target: str = "retrieval:50052"
media_preprocess_grpc_target: str = ""
generation_grpc_target: str = "generation:50053"
reranker_grpc_target: str = "reranker:50054"
reranker_enabled: bool = False
reranker_timeout_seconds: float = 15.0
reranker_candidate_k: int = 10
context_max_chars: int = 12_000
rrf_k0: int = 60
rrf_fusion_weight: float = 2.0
multihop_saturation_threshold: float | None = None
multihop_drift_threshold: float | None = None
grpc_max_message_bytes: int = 32 * 1024 * 1024
max_upload_bytes: int = 256 * 1024 * 1024
max_image_pixels: int = 16_777_216
max_image_edge: int = 8192
max_query_chars: int = 32_000
media_validator = MediaValidator()
model_revision: str = ""
pipeline_revision: str = ""
generation_active_probe: bool = False
generation_probe_timeout_seconds: float = 2.0
remote_client_pool: GrpcClientPool | None = None
request_id_context: ContextVar[str | None] = ContextVar(
    "ragbench_request_id", default=None
)
trace_id_context: ContextVar[str | None] = ContextVar(
    "ragbench_trace_id", default=None
)


def _sse_event(event: str, data: dict) -> str:
    return (
        f"event: {event}\ndata: "
        f"{json.dumps(data, ensure_ascii=False, allow_nan=False)}\n\n"
    )


def _error_payload(
    exc: Exception,
    *,
    request_id: str | None = None,
    trace_id: str | None = None,
) -> dict:
    payload = {
        "code": getattr(exc, "code", "internal_error"),
        "message": str(exc),
        "retryable": bool(getattr(exc, "retryable", False)),
    }
    # Keep the legacy fields stable while allowing callers that have a
    # request context to attach correlation identifiers.
    if request_id:
        payload["request_id"] = request_id
    if trace_id:
        payload["trace_id"] = trace_id
    execution = getattr(exc, "execution_context", None)
    if execution is not None:
        payload.setdefault("request_id", execution.request_id)
        payload.setdefault("trace_id", execution.trace_id)
        payload["timings_ms"] = dict(execution.timings_ms)
        payload["backend_timings_ms"] = dict(execution.backend_timings_ms)
        payload["backend_errors"] = list(execution.backend_errors)
    return payload


def _domain_http_error(exc: RagbenchError) -> HTTPException:
    if isinstance(exc, DeadlineExceeded):
        status_code = 504
    elif isinstance(exc, RequestCancelled):
        status_code = 499
    elif isinstance(exc, ResourceExhausted):
        status_code = 429
    elif isinstance(exc, BackendUnavailable):
        status_code = 503
    elif isinstance(exc, RerankInternal):
        status_code = 503
    elif isinstance(exc, ModelError):
        status_code = 502
    elif isinstance(exc, StorageError):
        status_code = 503
    elif isinstance(exc, InvalidArgument):
        status_code = 400
    elif isinstance(
        exc,
        (
            ActiveJobConflict,
            IdempotencyConflict,
            JobNotCancellable,
            JobNotRetryable,
        ),
    ):
        status_code = 409
    else:
        status_code = 500
    return HTTPException(status_code=status_code, detail=_error_payload(exc))


def _attach_execution_context(exc: Exception, execution: ExecutionContext) -> None:
    """Expose partial stage telemetry when a query fails before its response."""
    try:
        setattr(exc, "execution_context", execution)
    except (AttributeError, TypeError):
        # A third-party exception may disallow arbitrary attributes.  The
        # original exception remains the useful failure signal in that case.
        pass


def _coerce_domain_error(exc: Exception) -> RagbenchError:
    """Map arbitrary adapter failures without dropping query telemetry."""
    if isinstance(exc, RagbenchError):
        return exc
    mapped = InvalidArgument(str(exc))
    execution = getattr(exc, "execution_context", None)
    if isinstance(execution, ExecutionContext):
        _attach_execution_context(mapped, execution)
    return mapped


def _http_error(
    status_code: int,
    message: str,
    *,
    code: str = "internal_error",
    retryable: bool = False,
) -> HTTPException:
    """Create a structured HTTP error for route-level validation failures."""
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "retryable": retryable},
    )


def _job_response(job) -> JobResponse:
    return JobResponse(
        job_id=job.id,
        document_id=job.document_id,
        status=job.status,
        chunks=job.chunks,
        error=job.error,
        stage=getattr(job, "stage", "preprocess"),
        attempt=getattr(job, "attempt", 0),
        error_code=getattr(job, "error_code", None),
        document_filename=getattr(job, "document_filename", None),
        created_at=getattr(job, "created_at", None),
        updated_at=getattr(job, "updated_at", None),
    )


def _document_response(document) -> DocumentResponse:
    return DocumentResponse(
        document_id=document.id,
        filename=document.filename,
        object_key=document.object_key,
        checksum=document.checksum,
        status=document.status,
        created_at=getattr(document, "created_at", None),
        updated_at=getattr(document, "updated_at", None),
    )


def _search_result(candidate) -> SearchResult:
    """Map a domain candidate while preserving both score semantics."""
    return SearchResult(
        id=candidate.id,
        score=candidate.score,
        source=candidate.source,
        modality=candidate.modality,
        metadata=candidate.metadata,
        retrieval_score=candidate.retrieval_score,
        rerank_score=candidate.rerank_score,
    )


async def _persistence_call(operation, *args, **kwargs):
    try:
        return await asyncio.to_thread(operation, *args, **kwargs)
    except (KeyError, RagbenchError):
        raise
    except Exception as exc:
        raise _domain_http_error(StorageError(str(exc))) from exc


def _run_local_job(job_id: str) -> None:
    if job_repository is None or ingest_pipeline is None:
        return
    if job_repository.get_job(job_id).status == "cancelled":
        return
    job = job_repository.update_job(job_id, "running")
    if job.status != "running":
        return
    job_repository.update_document_status(job.document_id, "processing")
    try:
        if hasattr(job_repository, "update_stage"):
            job_repository.update_stage(job_id, "preprocess")
        if vector_store is None:
            raise BackendUnavailable("Vector store is not initialized")
        vector_store.delete_by_document_id(job.document_id)
        if job.operation == "delete":
            if object_store is None:
                raise BackendUnavailable("Object store is not initialized")
            object_store.delete(job.object_path)
            if hasattr(job_repository, "update_stage"):
                job_repository.update_stage(job_id, "completed")
            finished = job_repository.update_job(job_id, "completed", chunks=0)
            if finished.status == "completed":
                job_repository.update_document_status(job.document_id, "deleted")
            elif finished.status == "cancelled":
                job_repository.update_document_status(job.document_id, "uploaded")
            return
        local_path = str(Path(object_store_root) / job.object_path)
        if hasattr(job_repository, "update_stage"):
            job_repository.update_stage(job_id, "embedding")
        chunks = ingest_pipeline.ingest_file(
            local_path,
            document_id=job.document_id,
            source=job.object_path,
        )
        if hasattr(job_repository, "update_stage"):
            job_repository.update_stage(job_id, "upsert")
            job_repository.update_stage(job_id, "completed")
        finished = job_repository.update_job(job_id, "completed", chunks=chunks)
        if finished.status == "completed":
            job_repository.update_document_status(job.document_id, "ready")
        elif finished.status == "cancelled":
            vector_store.delete_by_document_id(job.document_id)
            job_repository.update_document_status(job.document_id, "uploaded")
    except Exception as exc:
        logger.exception("Ingestion job {} failed", job_id)
        error = str(exc)
        cleanup_failed = False
        if job.operation != "delete" and vector_store is not None:
            try:
                vector_store.delete_by_document_id(job.document_id)
            except Exception as cleanup_exc:
                cleanup_failed = True
                error += f"; vector cleanup failed: {cleanup_exc}"
        failed = job_repository.update_job(
            job_id, "failed", error=error,
        )
        if hasattr(job_repository, "update_stage") and failed.status == "failed":
            try:
                job_repository.update_stage(job_id, "failed", error_code=getattr(exc, "code", "internal_error"))
            except Exception:
                logger.warning("Unable to persist failed stage for job {}", job_id)
        if failed.status == "failed":
            job_repository.update_document_status(job.document_id, "failed")
        elif failed.status == "cancelled":
            if cleanup_failed:
                job_repository.record_job_error(job_id, error)
                job_repository.update_document_status(job.document_id, "failed")
            else:
                job_repository.update_document_status(job.document_id, "uploaded")


def _schedule_local_job(background_tasks: BackgroundTasks, job) -> None:
    if deployment_mode == "local" and job.status == "pending":
        background_tasks.add_task(_run_local_job, job.id)


def _query_context(request: QueryRequest) -> ExecutionContext:
    fields = {
        "run_id": request.run_id or "",
        "pipeline_revision": request.pipeline_revision or pipeline_revision,
        "model_revision": request.model_revision or model_revision,
        "project_id": request.project_id or "",
        "dataset_id": request.dataset_id or "",
    }
    request_id = request_id_context.get()
    trace_id = trace_id_context.get()
    if request_id:
        fields["request_id"] = request_id
    if trace_id:
        fields["trace_id"] = trace_id
    return ExecutionContext.with_timeout(request.timeout_ms, **fields)


def _decode_audio_query(payload: bytes, filename: str | None = None):
    """Decode an audio query into mono float32 samples at the configured rate."""
    try:
        import numpy as np
        import soundfile as sf

        audio, sample_rate = sf.read(
            io.BytesIO(payload), dtype="float32", always_2d=False
        )
        if getattr(audio, "ndim", 1) > 1:
            audio = np.mean(audio, axis=1)
        target_rate = media_validator.limits.sample_rate
        if int(sample_rate) != target_rate:
            import librosa

            audio = librosa.resample(
                np.asarray(audio, dtype=np.float32),
                orig_sr=int(sample_rate),
                target_sr=target_rate,
            )
        return np.asarray(audio, dtype=np.float32)
    except Exception as first_error:
        # libsndfile cannot decode several common compressed containers (MP3,
        # M4A).  Fall back to librosa/audioread through a suffix-aware temp
        # file so those formats remain valid query inputs.
        try:
            import librosa

            suffix = Path(filename or "query.wav").suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix) as handle:
                handle.write(payload)
                handle.flush()
                audio, _ = librosa.load(
                    handle.name,
                    sr=media_validator.limits.sample_rate,
                    mono=True,
                )
            return np.asarray(audio, dtype=np.float32)
        except Exception as exc:
            label = f" ({filename})" if filename else ""
            raise InvalidArgument(f"Invalid media audio payload{label}") from first_error


def _request_query_text(request: QueryRequest):
    """Build an orchestrator query value from a request."""
    if request.query:
        return request.query
    if request.parts:
        for part in request.parts:
            if part.media and part.media.object_key:
                prefix = f"{request.tenant_id or request.project_id or ''}/"
                if not prefix.strip("/") or not part.media.object_key.startswith(prefix):
                    raise InvalidArgument("object_key is not authorized for this tenant/project")
                key_path = PurePosixPath(part.media.object_key)
                if key_path.is_absolute() or ".." in key_path.parts:
                    raise InvalidArgument("object_key is invalid")
        from src.core import ContentPart
        parts = []
        for part in request.parts:
            if part.kind == "text":
                parts.append(ContentPart("text", part.text or ""))
            elif part.media is not None:
                # Media bytes/object-store resolution is performed by the
                # dedicated preprocessing service; preserve the reference in
                # the domain contract for remote adapters.
                from src.core import MediaRef
                value = None
                raw_media = None
                if part.media.data_url:
                    try:
                        header, encoded = part.media.data_url.split(",", 1)
                        if not header.lower().startswith("data:") or ";base64" not in header.lower():
                            raise InvalidArgument("data_url must be base64 encoded")
                        declared_mime = header[5:].split(";", 1)[0].strip()
                        if declared_mime and part.media.mime_type and declared_mime.lower() != part.media.mime_type.lower():
                            raise InvalidArgument("data_url MIME type does not match mime_type")
                        if declared_mime and "/" in declared_mime and declared_mime.split("/", 1)[0] != part.kind:
                            raise InvalidArgument("data_url MIME type does not match part kind")
                        value = base64.b64decode(encoded, validate=True)
                        raw_media = value
                        if len(value) > max_upload_bytes:
                            raise ResourceExhausted("Media data URL exceeds upload limit")
                        media_validator.validate(part.kind, value, part.media.mime_type)
                        if part.kind == "image":
                            value = Image.open(io.BytesIO(value)).convert("RGB")
                        elif part.kind == "audio":
                            value = _decode_audio_query(value, part.media.filename)
                    except RagbenchError:
                        raise
                    except Exception as exc:
                        raise InvalidArgument("Invalid media data URL") from exc
                elif part.media.object_key:
                    if object_store is None:
                        raise BackendUnavailable("Object store is not initialized")
                    with tempfile.NamedTemporaryFile(suffix=Path(part.media.filename or "media").suffix) as handle:
                        try:
                            object_store.download(part.media.object_key, handle.name)
                            value = Path(handle.name).read_bytes()
                            raw_media = value
                            media_validator.validate(part.kind, value, part.media.mime_type)
                            if part.kind == "image":
                                value = Image.open(io.BytesIO(value)).convert("RGB")
                            elif part.kind == "audio":
                                value = _decode_audio_query(value, part.media.filename)
                        except RagbenchError:
                            raise
                        except Exception as exc:
                            raise InvalidArgument("Unable to load referenced media") from exc
                if raw_media is not None and part.media.byte_size is not None and len(raw_media) != part.media.byte_size:
                    raise InvalidArgument("Media byte_size does not match payload")
                if raw_media is not None and part.media.sha256 is not None:
                    digest = hashlib.sha256(raw_media).hexdigest()
                    if digest.lower() != part.media.sha256.lower():
                        raise InvalidArgument("Media sha256 does not match payload")
                if part.kind == "video":
                    # Omni query encoding consumes image frames rather than
                    # an encoded video container. Decode the frames of the
                    # segment the request asks for; ingestion indexes the same
                    # 10s/8-frame segments, so querying with the same frame set
                    # lands in the same place in the vector space. A single
                    # frame would also be rejected outright — the model
                    # requires ``T > temporal_factor`` (2).
                    try:
                        from src.document_processor import VideoProcessor
                        limits = media_validator.limits
                        processor = VideoProcessor(
                            max_duration_seconds=limits.max_video_seconds,
                            max_fps=limits.max_video_fps,
                        )
                        with tempfile.NamedTemporaryFile(suffix=Path(part.media.filename or "query.mp4").suffix or ".mp4") as handle:
                            handle.write(value)
                            handle.flush()
                            decoded = processor.process(handle.name)
                        requested_start = part.media.start_seconds or 0.0
                        requested_end = part.media.end_seconds
                        matched = next((
                            chunk for chunk in decoded
                            if chunk.content
                            and (requested_end is None or chunk.start_seconds < requested_end)
                            and (chunk.end_seconds is None or chunk.end_seconds > requested_start)
                        ), None)
                        if matched is None:
                            raise ValueError("video contains no decodable frame")
                        value = tuple(matched.content)
                    except RagbenchError:
                        raise
                    except Exception as exc:
                        raise InvalidArgument("Unable to decode video query") from exc
                parts.append(ContentPart(part.kind, value, part.media.mime_type,
                    part.media.filename, MediaRef(**part.media.model_dump())))
        return QueryInput.from_parts(parts)
    raise InvalidArgument("query or parts must be provided")


def _request_query_length(request: QueryRequest) -> int:
    if request.query:
        return len(request.query)
    return sum(len(part.text or "") for part in (request.parts or []))


async def _execute_rag(request: QueryRequest):
    execution = _query_context(request)
    remote_adapters = []
    try:
        embedder, retriever, generator, reranker, remote_adapters = _build_adapters(
            execution
        )
        generator = _request_generator(generator, request)
        selected_context_limit = (
            request.context_max_chars
            if request.context_max_chars is not None
            else context_max_chars
        )
        use_llm_judge = request.stop_policy in {"l3", "l1l3"}
        enable_l2 = request.stop_policy in {"l2", "l3"}
        saturation_threshold = (request.saturation_threshold if request.saturation_threshold is not None else multihop_saturation_threshold) if enable_l2 else None
        drift_threshold = (request.drift_threshold if request.drift_threshold is not None else multihop_drift_threshold) if enable_l2 else None
        # L2 and L3 explicitly request the threshold layer, so an uncalibrated
        # deployment must fail loudly instead of silently degrading to L1.
        # ``l3`` adds the judge on top of it, ``l1l3`` adds the judge *without*
        # it. L1L3 intentionally needs no calibrated threshold.
        # Both layers only run inside the loop, so validate them only when the
        # request actually enters it (``max_rounds > 1``).
        if (
            request.max_rounds > 1
            and request.stop_policy in {"l2", "l3"}
            and saturation_threshold is None
            and drift_threshold is None
        ):
            raise InvalidArgument(
                "L2/L3 requires a request threshold or "
                "RAG_MULTIHOP_SATURATION_THRESHOLD or "
                "RAG_MULTIHOP_DRIFT_THRESHOLD to be configured"
            )
        planner = (
            _llm_planner(
                generator, execution, ask_can_answer=use_llm_judge, rrf_k0=rrf_k0
            )
            if request.max_rounds > 1
            else None
        )
        if use_llm_judge and request.max_rounds > 1 and planner is None:
            raise InvalidArgument(
                f"stop_policy='{request.stop_policy}' requires a configured "
                "generation backend"
            )
        orchestrator = MultiHopOrchestrator(
            embedder,
            retriever,
            generator,
            reranker,
            reranker_candidate_k=reranker_candidate_k,
            context_max_chars=selected_context_limit,
            rrf_k0=rrf_k0,
            rrf_fusion_weight=rrf_fusion_weight,
            planner=planner,
            saturation_threshold=saturation_threshold,
            drift_threshold=drift_threshold,
            use_llm_judge=use_llm_judge,
            generation_enable_vision=generation_enable_vision,
            visual_loader=_generation_visual_loader(),
        )
        policy = RetrievalPolicy(
            top_k=request.top_k,
            candidate_k=(
                request.candidate_k
                if request.candidate_k is not None
                else (reranker_candidate_k if reranker is not None else request.top_k)
            ),
            modality_filter=request.modality_filter,
            context_max_chars=selected_context_limit,
        )
        return await orchestrator.execute(
            _request_query_text(request),
            top_k=request.top_k,
            modality_filter=request.modality_filter,
            context=execution,
            policy=policy,
            max_rounds=request.max_rounds,
        )
    except Exception as exc:
        _attach_execution_context(exc, execution)
        raise
    finally:
        for adapter in remote_adapters:
            await adapter.close()


def _generation_visual_loader():
    if not generation_enable_vision or object_store is None:
        return None
    from src.document_processor.media_loader import VisualCandidateLoader
    return VisualCandidateLoader(object_store)


def _llm_planner(
    generator,
    execution: ExecutionContext,
    *,
    ask_can_answer: bool = True,
    rrf_k0: int = 60,
):
    """Build the LLM next-hop planner when a usable generation backend exists."""
    is_ready = getattr(generator, "is_ready", None)
    if callable(is_ready):
        try:
            if not is_ready():
                return None
        except Exception:
            return None
    if not callable(getattr(generator, "generate", None)):
        return None
    return LlmNextHopPlanner(
        GenerationCompleter(generator, execution, visual_loader=_generation_visual_loader(),
                            enable_vision=generation_enable_vision),
        ask_can_answer=ask_can_answer,
        rrf_k0=rrf_k0,
    )


def _request_generator(generator, request: QueryRequest):
    """Copy the HTTP adapter so concurrent requests never share overrides."""
    from copy import copy
    from .generation import OpenAICompatibleAdapter

    if request.generation is None:
        return generator
    options = request.generation.model_dump(exclude_none=True)
    if not options:
        return generator
    if not isinstance(generator, OpenAICompatibleAdapter):
        raise InvalidArgument("Generation overrides require an HTTP OpenAI-compatible backend")
    selected = copy(generator)
    selected.extra_body = dict(generator.extra_body)
    for key, value in options.items():
        if key in {"model", "max_tokens"}:
            setattr(selected, key, value)
        else:
            selected.extra_body[key] = value
    return selected


def _build_adapters(execution: ExecutionContext):
    embedder, retriever, reranker, remote_adapters = _build_retrieval_adapters(
        execution
    )
    generator = generation_adapter
    # A deployment may expose Generation over gRPC instead of configuring an
    # external OpenAI-compatible URL.  The pool owns that channel, so bind a
    # request-scoped view when it is available.
    if deployment_mode == "remote" and remote_client_pool is not None:
        if remote_client_pool.generation is not None:
            generator = remote_client_pool.generation.bind(execution)
    return (
        embedder,
        retriever,
        generator,
        reranker,
        remote_adapters,
    )


def _build_retrieval_adapters(execution: ExecutionContext):
    reranker = None
    if deployment_mode == "remote":
        if reranker_enabled and (
            not isinstance(reranker_grpc_target, str)
            or not reranker_grpc_target.strip()
        ):
            raise BackendUnavailable(
                "Reranker is enabled but no gRPC target is configured"
            )
        if remote_client_pool is not None:
            embedder, retriever, reranker, _ = remote_client_pool.bind(execution)
            return embedder, retriever, reranker, []
        embedder = GrpcEmbedder(
            embedding_grpc_target, execution, grpc_max_message_bytes
        )
        retriever = GrpcRetriever(
            retrieval_grpc_target, execution, grpc_max_message_bytes
        )
        remote_adapters = [embedder, retriever]
        if reranker_enabled:
            reranker = GrpcReranker(
                reranker_grpc_target,
                execution,
                grpc_max_message_bytes,
                reranker_timeout_seconds,
            )
            remote_adapters.append(reranker)
    else:
        if embedding_service is None or vector_store is None:
            raise _http_error(
                503,
                "Service not initialized",
                code="backend_unavailable",
                retryable=True,
            )
        embedder = LocalEmbedderAdapter(embedding_service, execution)
        retriever = LocalRetrieverAdapter(vector_store, execution)
        remote_adapters = []
    return embedder, retriever, reranker, remote_adapters


async def _execute_retrieval(
    query_input,
    *,
    top_k: int,
    modality_filter: str | None = None,
    timeout_ms: int | None = None,
    candidate_k: int | None = None,
    context: ExecutionContext | None = None,
):
    if context is None:
        fields = {
            "pipeline_revision": pipeline_revision,
            "model_revision": model_revision,
        }
        if request_id_context.get():
            fields["request_id"] = request_id_context.get()
        if trace_id_context.get():
            fields["trace_id"] = trace_id_context.get()
        execution = ExecutionContext.with_timeout(timeout_ms, **fields)
    else:
        execution = context
    remote_adapters = []
    try:
        embedder, retriever, reranker, remote_adapters = _build_retrieval_adapters(
            execution
        )
        selected_policy = RetrievalPolicy(
            top_k=top_k,
            candidate_k=(
                candidate_k
                if candidate_k is not None
                else (reranker_candidate_k if reranker else top_k)
            ),
            modality_filter=modality_filter,
            context_max_chars=context_max_chars,
        )
        return await QueryOrchestrator(
            embedder,
            retriever,
            generation_adapter,
            reranker,
            reranker_candidate_k=reranker_candidate_k,
            context_max_chars=context_max_chars,
            rrf_k0=rrf_k0,
            rrf_fusion_weight=rrf_fusion_weight,
        ).retrieve(
            query_input,
            top_k=top_k,
            modality_filter=modality_filter,
            context=execution,
            policy=selected_policy,
        )
    except Exception as exc:
        _attach_execution_context(exc, execution)
        raise
    finally:
        for adapter in remote_adapters:
            await adapter.close()


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
)
async def health_check():
    """Return process health and dependency-specific state.

    This endpoint is intentionally non-gating: dependency failures are
    represented in ``dependencies`` while ``/health/ready`` decides whether
    traffic should be admitted.
    """
    if deployment_mode != "remote":
        try:
            stats = vector_store.get_collection_stats() if vector_store else {}
        except Exception as exc:
            stats = {"error": str(exc)}
        model_ready = False
        if embedding_service is not None:
            checker = getattr(embedding_service, "is_ready", None)
            model_ready = bool(checker()) if callable(checker) else True
        def sync_ready(component) -> bool:
            if component is None:
                return False
            try:
                return bool(component.is_ready())
            except Exception:
                return False

        retrieval_ready = sync_ready(vector_store)
        generation = await _generation_health_status()

        dependencies = {
            "embedding": {"status": "ready" if model_ready else "unavailable"},
            "retrieval": {
                "status": "ready" if retrieval_ready else "unavailable",
                "collection_stats": stats,
            },
            "metadata": {
                "status": "ready"
                if sync_ready(job_repository) else "unavailable"
            },
            "object_store": {
                "status": "ready"
                if sync_ready(object_store) else "unavailable"
            },
            "generation": generation,
        }
        return HealthResponse(
            status="healthy",
            model_loaded=model_ready,
            collection_stats=stats,
            mode="local",
            dependencies=dependencies,
        )

    async def probe_target(name: str, target: str) -> dict:
        try:
            await _check_grpc_dependency(name, target)
            return {"status": "ready", "target": target}
        except Exception as exc:
            return {
                "status": "unavailable",
                "target": target,
                "code": getattr(exc, "code", "backend_unavailable"),
                "message": str(exc),
            }

    dependencies: dict[str, dict] = {}
    async def persistence_ready(component) -> bool:
        if component is None:
            return False
        try:
            return bool(await asyncio.to_thread(component.is_ready))
        except Exception:
            return False

    persistence = await asyncio.gather(
        persistence_ready(job_repository), persistence_ready(object_store)
    )
    dependencies["metadata"] = {
        "status": "ready" if persistence[0] else "unavailable"
    }
    dependencies["object_store"] = {
        "status": "ready" if persistence[1] else "unavailable"
    }
    target_results = await asyncio.gather(
        probe_target("embedding", embedding_grpc_target),
        probe_target("retrieval", retrieval_grpc_target),
        *(
            [probe_target("media_preprocess", media_preprocess_grpc_target)]
            if media_preprocess_grpc_target.strip()
            else []
        ),
        *(
            [probe_target("reranker", reranker_grpc_target)]
            if reranker_enabled
            else []
        ),
    )
    dependencies["embedding"] = target_results[0]
    dependencies["retrieval"] = target_results[1]
    target_index = 2
    if media_preprocess_grpc_target.strip():
        dependencies["media_preprocess"] = target_results[target_index]
        target_index += 1
    if reranker_enabled:
        dependencies["reranker"] = target_results[target_index]
    if embedding_modality_targets:
        # 逐个模态单独探一次。用同一把 probe_target，所以失败时同样带 code/message，
        # 控制台可以直接把哪个副本挂了指出来。
        modality_probes = await asyncio.gather(
            *(
                probe_target(f"embedding_{modality}", target)
                for modality, target in embedding_modality_targets.items()
            )
        )
        dependencies["embedding_modalities"] = dict(
            zip(embedding_modality_targets, modality_probes)
        )
    generation_status = await _generation_health_status()
    dependencies["generation"] = generation_status
    return HealthResponse(
        status="healthy",
        model_loaded=None,
        collection_stats=None,
        mode="remote",
        dependencies=dependencies,
    )


@router.get("/health/live")
async def liveness_check():
    """Report that the HTTP process is running."""
    return {"status": "alive"}


@router.get("/health/ready")
async def readiness_check():
    """Report whether the model and vector store are ready for traffic."""
    if deployment_mode == "remote":
        try:
            if job_repository is None or object_store is None:
                raise BackendUnavailable("Persistence is not initialized")
            async def readiness_call(component) -> bool:
                try:
                    return bool(await asyncio.to_thread(component.is_ready))
                except Exception:
                    return False

            repository_ready, object_store_ready = await asyncio.gather(
                readiness_call(job_repository), readiness_call(object_store)
            )
            if not repository_ready:
                raise BackendUnavailable("Metadata repository is not ready")
            if not object_store_ready:
                raise BackendUnavailable("Object store is not ready")
            await _check_grpc_dependency("embedding", embedding_grpc_target)
            await _check_grpc_dependency("retrieval", retrieval_grpc_target)
            if media_preprocess_grpc_target.strip():
                await check_target(media_preprocess_grpc_target)
            if reranker_enabled:
                await _check_grpc_dependency("reranker", reranker_grpc_target)
            generation = await _generation_health_status()
            if generation["status"] == "unavailable":
                raise BackendUnavailable(
                    generation.get("message", "Generation backend is not ready")
                )
        except RagbenchError as exc:
            raise _domain_http_error(exc)
        return {"status": "ready", "mode": "remote"}
    if embedding_service is None or vector_store is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    model_checker = getattr(embedding_service, "is_ready", None)
    if callable(model_checker) and not await asyncio.to_thread(model_checker):
        raise _http_error(503, "Embedding model not ready", code="backend_unavailable", retryable=True)
    try:
        vector_ready = bool(await asyncio.to_thread(vector_store.is_ready))
    except Exception:
        vector_ready = False
    if not vector_ready:
        raise _http_error(503, "Vector store not ready", code="backend_unavailable", retryable=True)
    try:
        metadata_ready = bool(
            job_repository is not None
            and await asyncio.to_thread(job_repository.is_ready)
        )
    except Exception:
        metadata_ready = False
    if not metadata_ready:
        raise _http_error(503, "Metadata repository not ready", code="backend_unavailable", retryable=True)
    try:
        object_ready = bool(
            object_store is not None
            and await asyncio.to_thread(object_store.is_ready)
        )
    except Exception:
        object_ready = False
    if not object_ready:
        raise _http_error(503, "Object store not ready", code="backend_unavailable", retryable=True)
    # The disabled generation adapter is an intentional local development
    # mode.  A configured external adapter is admitted when active probing is
    # disabled; ``/health`` still reports ``configured`` so operators can
    # distinguish that state from a successful probe.
    if generation_adapter.__class__.__name__ != "DisabledGenerationAdapter":
        generation = await _generation_health_status()
        if generation["status"] == "unavailable":
            raise _http_error(503, "Generation backend not ready", code="backend_unavailable", retryable=True)
    return {"status": "ready"}


async def _generation_health_status() -> dict:
    """Return configured/ready/unavailable without conflating the states."""
    if deployment_mode == "remote" and remote_client_pool is not None:
        if remote_client_pool.generation is not None:
            try:
                await remote_client_pool.check("generation")
            except Exception as exc:
                return {
                    "status": "unavailable",
                    "code": getattr(exc, "code", "backend_unavailable"),
                    "message": str(exc),
                }
            return {"status": "ready", "target": remote_client_pool.targets["generation"]}
    adapter = generation_adapter
    status_method = getattr(adapter, "health_status", None)
    if callable(status_method):
        try:
            result = status_method(
                active_probe=generation_active_probe,
                timeout=generation_probe_timeout_seconds,
            )
            if hasattr(result, "__await__"):
                result = await result
            if not isinstance(result, dict):
                raise TypeError("Generation health status must be an object")
            return dict(result)
        except Exception as exc:
            return {
                "status": "unavailable",
                "code": getattr(exc, "code", "backend_unavailable"),
                "message": str(exc),
            }
    try:
        ready = adapter.is_ready()
        if hasattr(ready, "__await__"):
            ready = await ready
        ready = bool(ready)
    except Exception as exc:
        return {"status": "unavailable", "message": str(exc)}
    return {"status": "ready" if ready else "configured" if adapter else "unavailable"}


async def _check_grpc_dependency(name: str, target: str) -> None:
    """Use a pooled channel when available, with a test/early-start fallback."""
    if remote_client_pool is not None and name in remote_client_pool.targets:
        await remote_client_pool.check(name)
    else:
        # During tests and very early startup a pool may not exist yet.  Use
        # the one-shot health check rather than recursively calling this
        # helper (which would otherwise overflow the stack).
        await check_target(target)


@router.post("/query/text", response_model=SearchResponse, deprecated=True)
async def query_by_text(request: TextQueryRequest):
    """Retrieve documents by text query."""
    if deployment_mode == "local" and (
        embedding_service is None or vector_store is None
    ):
        raise _http_error(
            503,
            "Service not initialized",
            code="backend_unavailable",
            retryable=True,
        )

    logger.info(f"Text query: '{request.query}' (top_k={request.top_k})")
    if len(request.query) > max_query_chars:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "resource_exhausted",
                "message": f"Query exceeds {max_query_chars} characters",
                "retryable": False,
            },
        )

    try:
        retrieval = await _execute_retrieval(
            request.query,
            top_k=request.top_k,
            modality_filter=request.modality_filter,
            timeout_ms=request.timeout_ms,
            candidate_k=request.candidate_k,
        )
    except (RagbenchError, ValueError, TypeError) as exc:
        raise _domain_http_error(_coerce_domain_error(exc))

    # Search endpoints expose the final ranked citations.  The unified RAG
    # endpoint additionally exposes the broader candidate pool separately.
    results = [
        _search_result(item)
        for item in (retrieval.citations or retrieval.candidates[: request.top_k])
    ]

    return SearchResponse(
        query=request.query,
        results=results,
        total=len(results),
        request_id=retrieval.context.request_id,
        trace_id=retrieval.context.trace_id,
        timings_ms=retrieval.context.timings_ms,
        backend_timings_ms=retrieval.context.backend_timings_ms,
        backend_errors=retrieval.context.backend_errors,
    )


@router.post("/queries", response_model=QueryResponse)
async def execute_query(request: QueryRequest):
    """Execute retrieval and generation through the unified RAG contract."""
    if _request_query_length(request) > max_query_chars:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "resource_exhausted",
                "message": f"Query exceeds {max_query_chars} characters",
                "retryable": False,
            },
        )
    try:
        result = await _execute_rag(request)
    except (RagbenchError, ValueError, TypeError) as exc:
        raise _domain_http_error(_coerce_domain_error(exc))
    candidates = [_search_result(candidate) for candidate in result.candidates]
    citations = [
        _search_result(candidate)
        for candidate in (result.citations or result.candidates[: request.top_k])
    ]
    return QueryResponse(
        request_id=result.context.request_id,
        trace_id=result.context.trace_id,
        run_id=result.context.run_id or None,
        answer=result.answer,
        citations=citations,
        candidates=candidates,
        hop_trace=[record.as_dict() for record in result.hop_trace],
        timings_ms=result.context.timings_ms,
        backend_timings_ms=result.context.backend_timings_ms,
        backend_errors=result.context.backend_errors,
        model=result.model,
    )


@router.post(
    "/queries/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": (
                "Server-Sent Events (`text/event-stream`). Each message uses "
                "`event: <name>` and a JSON `data:` line. Events are emitted in "
                "this order where applicable: `status` (started and request IDs), "
                "`citations` (final citation list), repeated `token` (text delta), "
                "then `done` (IDs and timing summary). Runtime failures after the "
                "stream opens arrive as an `error` event; failures before it opens "
                "are JSON HTTP errors. Multi-hop requests (`max_rounds > 1`) are "
                "rejected; this endpoint supports one retrieval round."
            ),
            "content": {
                "text/event-stream": {
                    "schema": {
                        "type": "string",
                        "description": (
                            "SSE frames: `event: status\\ndata: {stage, request_id, "
                            "trace_id}`, `event: citations\\ndata: {citations: "
                            "SearchResult[]}`, `event: token\\ndata: {text}`, "
                            "`event: done\\ndata: {request_id, trace_id, run_id, "
                            "timings_ms, backend_timings_ms, backend_errors}`, or "
                            "`event: error\\ndata: {code, message, retryable, "
                            "request_id, trace_id}`. Frames end with a blank line."
                        ),
                    }
                }
            },
        },
        400: {"description": "Invalid query or unsupported multi-hop stream request."},
        413: {"description": "Query exceeds the configured size limit."},
        422: {"description": "Request validation failed."},
        429: {"description": "A resource or request budget was exhausted."},
        502: {"description": "A model backend returned an error."},
        503: {"description": "A required backend is unavailable."},
        504: {"description": "The request exceeded its deadline."},
    },
)
async def stream_query(request: QueryRequest):
    """Execute a query and return a stable SSE event sequence."""
    if _request_query_length(request) > max_query_chars:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "resource_exhausted",
                "message": f"Query exceeds {max_query_chars} characters",
                "retryable": False,
            },
        )
    if request.max_rounds > 1:
        # Step 1 wires the loop into the non-streaming contract only; refusing
        # here keeps the SSE event sequence exactly as it was before.
        raise _domain_http_error(
            InvalidArgument(
                "max_rounds > 1 is not supported on the streaming endpoint"
            )
        )
    async def events() -> AsyncIterator[str]:
        remote_adapters = []
        execution = _query_context(request)
        yield _sse_event(
            "status",
            {
                "stage": "started",
                "request_id": execution.request_id,
                "trace_id": execution.trace_id,
            },
        )
        try:
            (
                embedder,
                retriever,
                generator,
                reranker,
                remote_adapters,
            ) = _build_adapters(execution)
            generator = _request_generator(generator, request)
            orchestrator = QueryOrchestrator(
                embedder,
                retriever,
                generator,
                reranker,
                reranker_candidate_k=reranker_candidate_k,
                context_max_chars=(
                    request.context_max_chars
                    if request.context_max_chars is not None
                    else context_max_chars
                ),
                rrf_k0=rrf_k0,
                rrf_fusion_weight=rrf_fusion_weight,
                generation_enable_vision=generation_enable_vision,
                visual_loader=_generation_visual_loader(),
            )
            policy = RetrievalPolicy(
                top_k=request.top_k,
                candidate_k=(
                    request.candidate_k
                    if request.candidate_k is not None
                    else (
                        reranker_candidate_k
                        if reranker is not None
                        else request.top_k
                    )
                ),
                modality_filter=request.modality_filter,
                context_max_chars=(
                    request.context_max_chars
                    if request.context_max_chars is not None
                    else context_max_chars
                ),
            )
            async for event in orchestrator.stream(
                _request_query_text(request),
                top_k=request.top_k,
                modality_filter=request.modality_filter,
                context=execution,
                policy=policy,
            ):
                if event.kind == "citations":
                    citations = [
                        {
                            "id": item.id,
                            "score": item.score,
                            "source": item.source,
                            "modality": item.modality,
                            "metadata": item.metadata,
                            "retrieval_score": item.retrieval_score,
                            "rerank_score": item.rerank_score,
                        }
                        for item in event.candidates
                    ]
                    yield _sse_event(
                        "citations", {"citations": citations}
                    )
                elif event.kind == "token":
                    yield _sse_event("token", {"text": event.text})
                elif event.kind == "done":
                    yield _sse_event(
                        "done",
                        {
                            "request_id": event.context.request_id,
                            "trace_id": event.context.trace_id,
                            "run_id": event.context.run_id or None,
                            "timings_ms": event.context.timings_ms,
                            "backend_timings_ms": event.context.backend_timings_ms,
                            "backend_errors": event.context.backend_errors,
                        },
                    )
        except asyncio.CancelledError:
            execution.cancel()
            raise
        except Exception as exc:
            logger.exception("Streaming query failed")
            _attach_execution_context(exc, execution)
            yield _sse_event(
                "error",
                _error_payload(
                    exc,
                    request_id=execution.request_id,
                    trace_id=execution.trace_id,
                ),
            )
        finally:
            for adapter in remote_adapters:
                await adapter.close()

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/query/image", response_model=SearchResponse, deprecated=True)
async def query_by_image(
    image: UploadFile = File(..., description="Image file for query"),
    top_k: int = Query(10, ge=1, le=100),
    timeout_ms: int | None = Query(default=None, ge=1, le=120_000),
    modality_filter: Modality | None = Query(default=None),
    candidate_k: int | None = Query(default=None, ge=1, le=100),
):
    """Retrieve documents by image query."""
    if deployment_mode == "local" and (
        embedding_service is None or vector_store is None
    ):
        raise _http_error(
            503,
            "Service not initialized",
            code="backend_unavailable",
            retryable=True,
        )

    logger.info(f"Image query: {image.filename} (top_k={top_k})")

    # Read and decode image
    content = await image.read()
    if len(content) > max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "resource_exhausted",
                "message": f"Image exceeds {max_upload_bytes} bytes",
                "retryable": False,
            },
        )
    try:
        if image.content_type and not image.content_type.startswith("image/"):
            raise ValueError("uploaded content is not an image")
        image_object = Image.open(io.BytesIO(content))
        image_object.verify()
        img = Image.open(io.BytesIO(content)).convert("RGB")
        img.load()
        if img.width > max_image_edge or img.height > max_image_edge:
            raise ResourceExhausted(
                f"Image edge exceeds {max_image_edge} pixels"
            )
        if img.width * img.height > max_image_pixels:
            raise ResourceExhausted(
                f"Image exceeds {max_image_pixels} pixels"
            )
    except Exception as e:
        if isinstance(e, ResourceExhausted):
            raise _http_error(413, str(e), code=e.code, retryable=e.retryable)
        raise HTTPException(
            status_code=400,
            detail={
                "code": "invalid_argument",
                "message": f"Invalid image: {e}",
                "retryable": False,
            },
        )

    try:
        retrieval = await _execute_retrieval(
            img,
            top_k=top_k,
            modality_filter=modality_filter,
            timeout_ms=timeout_ms,
            candidate_k=candidate_k,
        )
    except (RagbenchError, ValueError, TypeError) as exc:
        raise _domain_http_error(_coerce_domain_error(exc))

    results = [
        _search_result(item)
        for item in (retrieval.citations or retrieval.candidates[:top_k])
    ]

    return SearchResponse(
        query=f"[image: {image.filename}]",
        results=results,
        total=len(results),
        request_id=retrieval.context.request_id,
        trace_id=retrieval.context.trace_id,
        timings_ms=retrieval.context.timings_ms,
        backend_timings_ms=retrieval.context.backend_timings_ms,
        backend_errors=retrieval.context.backend_errors,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """Trigger document ingestion."""
    if ingest_pipeline is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)

    requested_path = Path(request.path).expanduser().resolve()
    allowed_root = Path(document_root).expanduser().resolve()
    if not requested_path.is_relative_to(allowed_root):
        raise _http_error(
            403,
            f"Path must be within the document root: {allowed_root}",
            code="invalid_argument",
        )

    if not requested_path.exists():
        raise _http_error(404, f"Path not found: {requested_path}", code="not_found")

    logger.info(f"Ingestion request: {requested_path}")

    try:
        if requested_path.is_file():
            count = ingest_pipeline.ingest_file(str(requested_path))
            return IngestResponse(
                status="completed",
                total_files=1,
                total_chunks=count,
                skipped=0,
            )
        else:
            stats = ingest_pipeline.ingest_directory(str(requested_path))
            return IngestResponse(status="completed", **stats)
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise _http_error(500, f"Ingestion failed: {e}", code="internal_error")


@router.post(
    "/documents",
    response_model=DocumentAcceptedResponse,
    status_code=202,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    document: UploadFile = File(...),
):
    """Persist an uploaded document and create an ingestion job."""
    if job_repository is None or object_store is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    filename = Path(document.filename or "document").name
    extension = Path(filename).suffix.lower()
    supported_extensions = set(IngestPipeline.SUPPORTED_EXTENSIONS)
    if deployment_mode == "remote" and extension not in supported_extensions:
        raise HTTPException(
            status_code=415,
            detail={
                "code": "invalid_argument",
                "message": "Unsupported document type",
                "retryable": False,
            },
        )
    digest = hashlib.sha256()
    length = 0
    with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as temporary:
        while chunk := await document.read(1024 * 1024):
            length += len(chunk)
            if length > max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail={
                        "code": "resource_exhausted",
                        "message": (
                            f"Upload exceeds {max_upload_bytes} bytes"
                        ),
                        "retryable": False,
                    },
                )
            digest.update(chunk)
            temporary.write(chunk)
        if deployment_mode == "remote" and extension in {".txt", ".md"}:
            temporary.seek(0)
            try:
                temporary.read().decode("utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "code": "invalid_argument",
                        "message": "Text documents must be valid UTF-8",
                        "retryable": False,
                    },
                ) from exc
        temporary.seek(0)
        checksum = digest.hexdigest()
        object_key = f"documents/{checksum}/{filename}"
        stored_document = await _persistence_call(
            job_repository.create_document, filename, object_key, checksum
        )
        await _persistence_call(
            object_store.put, stored_document.object_key, temporary, length
        )
    try:
        job = await _persistence_call(
            job_repository.create_job,
            stored_document.id,
            stored_document.object_key,
        )
    except (ActiveJobConflict, IdempotencyConflict) as exc:
        raise _domain_http_error(exc)
    if deployment_mode == "local" and job.status == "pending":
        _schedule_local_job(background_tasks, job)
    return DocumentAcceptedResponse(
        document_id=stored_document.id,
        job_id=job.id,
        status=job.status,
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    status: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
):
    """List persisted documents, newest first."""
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    documents = await _persistence_call(
        job_repository.list_documents, limit=limit, status=status
    )
    return DocumentListResponse(
        documents=[_document_response(document) for document in documents],
        total=len(documents),
    )


@router.get("/documents/{document_id}", response_model=DocumentResponse)
async def get_document(document_id: str):
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    try:
        document = await _persistence_call(
            job_repository.get_document, document_id
        )
    except KeyError:
        raise _http_error(404, "Document not found", code="not_found")
    return _document_response(document)


@router.post(
    "/documents/{document_id}/reindex",
    response_model=DocumentAcceptedResponse,
    status_code=202,
)
async def reindex_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", min_length=1, max_length=128
    ),
):
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    try:
        document = await _persistence_call(
            job_repository.get_document, document_id
        )
    except KeyError:
        raise _http_error(404, "Document not found", code="not_found")
    try:
        job = await _persistence_call(
            job_repository.create_job,
            document.id,
            document.object_key,
            "reindex",
            idempotency_key,
        )
    except (ActiveJobConflict, IdempotencyConflict) as exc:
        raise _domain_http_error(exc)
    _schedule_local_job(background_tasks, job)
    return DocumentAcceptedResponse(
        document_id=document.id, job_id=job.id, status=job.status
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentAcceptedResponse,
    status_code=202,
)
async def delete_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", min_length=1, max_length=128
    ),
):
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    try:
        document = await _persistence_call(
            job_repository.get_document, document_id
        )
    except KeyError:
        raise _http_error(404, "Document not found", code="not_found")
    try:
        job = await _persistence_call(
            job_repository.create_job,
            document.id,
            document.object_key,
            "delete",
            idempotency_key,
        )
    except (ActiveJobConflict, IdempotencyConflict) as exc:
        raise _domain_http_error(exc)
    _schedule_local_job(background_tasks, job)
    return DocumentAcceptedResponse(
        document_id=document.id, job_id=job.id, status=job.status
    )


@router.get("/jobs", response_model=JobListResponse)
async def list_jobs(
    status: str | None = Query(default=None, max_length=64),
    document_id: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
):
    """List ingestion jobs, newest first."""
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    jobs = await _persistence_call(
        job_repository.list_jobs,
        limit=limit,
        status=status,
        document_id=document_id,
    )
    return JobListResponse(
        jobs=[_job_response(job) for job in jobs],
        total=len(jobs),
    )


@router.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str):
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    try:
        job = await _persistence_call(job_repository.get_job, job_id)
        return _job_response(job)
    except KeyError:
        raise _http_error(404, "Job not found", code="not_found")


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse)
async def cancel_job(job_id: str):
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    try:
        job = await _persistence_call(job_repository.cancel_job, job_id)
        return _job_response(job)
    except KeyError:
        raise _http_error(404, "Job not found", code="not_found")
    except JobNotCancellable as exc:
        raise _domain_http_error(exc)


@router.post(
    "/jobs/{job_id}/retry",
    response_model=DocumentAcceptedResponse,
    status_code=202,
)
async def retry_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(
        default=None, alias="Idempotency-Key", min_length=1, max_length=128
    ),
):
    if job_repository is None:
        raise _http_error(503, "Service not initialized", code="backend_unavailable", retryable=True)
    try:
        previous = await _persistence_call(job_repository.get_job, job_id)
    except KeyError:
        raise _http_error(404, "Job not found", code="not_found")
    if previous.status not in {"failed", "cancelled"}:
        raise _domain_http_error(JobNotRetryable(previous.status))
    try:
        job = await _persistence_call(
            job_repository.create_job,
            previous.document_id,
            previous.object_path,
            previous.operation,
            idempotency_key,
        )
    except (ActiveJobConflict, IdempotencyConflict) as exc:
        raise _domain_http_error(exc)
    _schedule_local_job(background_tasks, job)
    return DocumentAcceptedResponse(
        document_id=job.document_id,
        job_id=job.id,
        status=job.status,
    )
