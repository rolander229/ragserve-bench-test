"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from loguru import logger

from config.settings import Settings
from src.core.jobs import SQLiteJobRepository
from src.embedding import EmbeddingService
from src.ingestion import IngestPipeline, SmolVLMVision, WhisperASR
from src.rpc.clients import GrpcClientPool
from src.serving import routes, webui
from src.serving.schemas import APIErrorResponse
from src.storage.filesystem import FileSystemObjectStore
from src.vectorstore import MilvusVectorStore

from .generation import DisabledGenerationAdapter, OpenAICompatibleAdapter

MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def _reset_route_dependencies() -> None:
    routes.embedding_service = None
    routes.vector_store = None
    routes.ingest_pipeline = None
    routes.generation_adapter = DisabledGenerationAdapter()
    routes.job_repository = None
    routes.object_store = None
    routes.remote_client_pool = None
    routes.media_preprocess_grpc_target = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load model and connect to vector store on startup."""
    settings = Settings()
    _reset_route_dependencies()

    routes.deployment_mode = settings.deployment_mode
    routes.embedding_grpc_target = settings.embedding_grpc_target
    routes.embedding_modality_targets = settings.embedding_targets()
    routes.retrieval_grpc_target = settings.retrieval_grpc_target
    routes.media_preprocess_grpc_target = settings.media_preprocess_grpc_target
    routes.generation_grpc_target = settings.generation_grpc_target
    routes.reranker_grpc_target = settings.reranker_grpc_target
    routes.reranker_enabled = settings.reranker_enabled
    routes.reranker_timeout_seconds = settings.reranker_timeout_seconds
    routes.reranker_candidate_k = settings.reranker_max_candidates
    routes.context_max_chars = settings.context_max_chars
    routes.rrf_k0 = settings.rrf_k0
    routes.rrf_fusion_weight = settings.rrf_fusion_weight
    routes.multihop_saturation_threshold = settings.multihop_saturation_threshold
    routes.multihop_drift_threshold = settings.multihop_drift_threshold
    routes.model_revision = settings.model_revision
    routes.pipeline_revision = settings.pipeline_revision
    routes.generation_active_probe = settings.generation_active_probe
    routes.generation_enable_vision = settings.generation_enable_vision
    routes.generation_probe_timeout_seconds = (
        settings.generation_probe_timeout_seconds
    )
    routes.grpc_max_message_bytes = settings.grpc_max_message_bytes
    routes.max_upload_bytes = settings.max_upload_bytes
    routes.max_query_chars = settings.max_query_chars
    from src.core.media_validation import MediaLimits, MediaValidator
    routes.media_validator = MediaValidator(MediaLimits(
        max_part_bytes=settings.media_max_part_bytes,
        max_image_pixels=settings.media_max_image_pixels,
        max_image_edge=settings.media_max_image_edge,
        max_audio_seconds=settings.media_max_audio_seconds,
        max_video_seconds=settings.media_max_video_seconds,
        max_video_fps=settings.media_max_video_fps,
        sample_rate=settings.media_sample_rate,
    ))
    routes.document_root = settings.document_root
    routes.object_store_root = settings.object_store_root
    if settings.metadata_backend == "postgres":
        if not settings.postgres_dsn:
            raise ValueError("RAG_POSTGRES_DSN is required for PostgreSQL")
        from src.storage.postgres import PostgresMetadataRepository

        repository = PostgresMetadataRepository(settings.postgres_dsn)
        repository.initialize()
    else:
        repository = SQLiteJobRepository(settings.metadata_db_path)
    if settings.object_store_backend == "postgres":
        if not settings.postgres_dsn:
            raise ValueError("RAG_POSTGRES_DSN is required for PostgreSQL")
        from src.storage.postgres_objects import PostgresObjectStore

        object_store = PostgresObjectStore(settings.postgres_dsn)
        object_store.initialize()
    elif settings.object_store_backend == "minio":
        if not settings.minio_access_key or not settings.minio_secret_key:
            raise ValueError("MinIO access and secret keys are required")
        from src.storage.minio_store import MinioObjectStore

        object_store = MinioObjectStore(
            settings.minio_endpoint,
            settings.minio_access_key,
            settings.minio_secret_key,
            settings.minio_bucket,
            secure=settings.minio_secure,
        )
    else:
        object_store = FileSystemObjectStore(settings.object_store_root)
    routes.job_repository = repository
    routes.object_store = object_store

    if settings.generation_base_url:
        routes.generation_adapter = OpenAICompatibleAdapter(
            settings.generation_base_url,
            settings.generation_model,
            settings.generation_api_key,
            settings.generation_timeout_seconds,
            max_tokens=settings.generation_max_tokens,
            extra_body=settings.generation_extra_body,
        )
        routes.generation_adapter.active_probe = settings.generation_active_probe
        routes.generation_adapter.probe_timeout = (
            settings.generation_probe_timeout_seconds
        )

    if settings.deployment_mode == "remote":
        # Prefer the configured HTTP-compatible backend when present.  A gRPC
        # Generation service is optional and should only be wired when the
        # deployment explicitly relies on it; the default target is otherwise
        # just a placeholder and would make readiness fail spuriously.
        generation_target = (
            settings.generation_grpc_target
            if not settings.generation_base_url
            else None
        )
        routes.remote_client_pool = GrpcClientPool(
            embedding_target=settings.embedding_grpc_target,
            embedding_targets=settings.embedding_targets(),
            retrieval_target=settings.retrieval_grpc_target,
            reranker_target=settings.reranker_grpc_target,
            generation_target=generation_target,
            reranker_enabled=settings.reranker_enabled,
            reranker_timeout_seconds=settings.reranker_timeout_seconds,
            max_message_bytes=settings.grpc_max_message_bytes,
        )
        logger.info("Gateway startup complete in remote service mode")
        try:
            yield
        finally:
            if routes.remote_client_pool is not None:
                await routes.remote_client_pool.close()
            _reset_route_dependencies()
        return

    # Initialize embedding service
    logger.info(f"Loading embedding model: {settings.model_path}")
    embedding_service = EmbeddingService(
        model_path=settings.model_path,
        device=settings.device,
        model_name=settings.embedding_model,
        expected_revision=settings.model_revision or None,
        pipeline_revision=settings.pipeline_revision,
    )
    actual_embedding_dim = getattr(embedding_service, "embedding_dim", None)
    if (
        isinstance(actual_embedding_dim, int)
        and actual_embedding_dim != settings.embedding_dim
    ):
        raise ValueError(
            "Embedding model dimension does not match configured dimension: "
            f"loaded {actual_embedding_dim}, expected {settings.embedding_dim}"
        )

    # Initialize vector store
    logger.info(f"Connecting to Milvus: {settings.vector_store_uri}")
    vector_store = MilvusVectorStore(
        uri=settings.vector_store_uri,
        collection_name=settings.collection_name,
        image_text_enabled=settings.image_text_retrieval_enabled,
        dim=settings.embedding_dim,
        token=settings.vector_store_token,
        db_name=settings.vector_store_db_name,
        secure=settings.vector_store_secure,
        timeout=settings.vector_store_timeout_seconds,
        embedding_model=(
            getattr(embedding_service, "model_name", None)
            if isinstance(getattr(embedding_service, "model_name", None), str)
            else None
        ),
        embedding_revision=(
            getattr(embedding_service, "revision", None)
            or settings.model_revision
        ),
        pipeline_revision=settings.pipeline_revision,
    )

    media_device = settings.device if settings.device != "auto" else "cpu"
    asr = (
        WhisperASR(
            settings.media_asr_model,
            media_device,
            expected_revision=settings.media_asr_revision,
        )
        if settings.media_enable_asr else None
    )
    vision = (
        SmolVLMVision(
            settings.media_vision_model,
            media_device,
            expected_revision=settings.media_vision_revision,
        )
        if settings.media_enable_vision else None
    )

    # Initialize ingestion pipeline
    ingest_pipeline = IngestPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
        batch_size=settings.batch_size,
        text_chunk_size=settings.text_chunk_size,
        text_chunk_overlap=settings.text_chunk_overlap,
        pdf_dpi=settings.pdf_dpi,
        media_segment_seconds=settings.media_segment_seconds,
        media_overlap_seconds=settings.media_overlap_seconds,
        media_frames_per_segment=settings.media_frames_per_segment,
        media_sample_rate=settings.media_sample_rate,
        media_max_audio_seconds=settings.media_max_audio_seconds,
        media_max_video_seconds=settings.media_max_video_seconds,
        media_max_video_fps=settings.media_max_video_fps,
        asr=asr,
        vision=vision,
        model_revision=(
            getattr(embedding_service, "revision", None)
            or settings.model_revision
        ),
        pipeline_revision=settings.pipeline_revision,
    )

    # Inject dependencies into routes
    routes.embedding_service = embedding_service
    if not settings.model_revision:
        actual_revision = getattr(embedding_service, "revision", None)
        if isinstance(actual_revision, str):
            routes.model_revision = actual_revision
    routes.vector_store = vector_store
    routes.ingest_pipeline = ingest_pipeline
    logger.info("Service startup complete ✓")
    try:
        yield
    finally:
        _reset_route_dependencies()
        logger.info("Service shutdown")


app = FastAPI(
    title="RAGBench Multimodal Retrieval API",
    description=(
        "Multimodal RAG retrieval service based on "
        "Jina Embeddings v5 Omni Nano. Supports text, image, PDF, "
        "audio and video queries against a Milvus vector database."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    """Attach a stable correlation ID to every HTTP response."""
    request_id = (
        getattr(request.state, "request_id", None)
        or request.headers.get("X-Request-ID")
        or str(uuid4())
    )
    trace_id = (
        getattr(request.state, "trace_id", None)
        or request.headers.get("X-Trace-ID")
        or str(uuid4())
    )
    request.state.request_id = request_id
    request.state.trace_id = trace_id
    request_id_token = routes.request_id_context.set(request_id)
    trace_id_token = routes.trace_id_context.set(trace_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        return response
    finally:
        routes.request_id_context.reset(request_id_token)
        routes.trace_id_context.reset(trace_id_token)


@app.exception_handler(HTTPException)
async def handle_http_exception(request: Request, exc: HTTPException):
    """Keep legacy ``detail`` payloads and add a top-level request ID."""
    detail = exc.detail
    if isinstance(detail, dict):
        execution = getattr(exc, "execution_context", None)
        if execution is not None:
            detail = dict(detail)
            detail.setdefault("request_id", execution.request_id)
            detail.setdefault("trace_id", execution.trace_id)
            detail.setdefault("timings_ms", dict(execution.timings_ms))
            detail.setdefault(
                "backend_timings_ms", dict(execution.backend_timings_ms)
            )
            detail.setdefault("backend_errors", list(execution.backend_errors))
        content = {
            "detail": detail,
            "request_id": request.state.request_id,
            "trace_id": getattr(request.state, "trace_id", None),
        }
    else:
        content = {
            "detail": {
                "code": "http_error",
                "message": str(detail),
                "retryable": False,
            },
            "request_id": request.state.request_id,
            "trace_id": getattr(request.state, "trace_id", None),
        }
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers=exc.headers,
    )


def _serializable_validation_errors(exc: RequestValidationError) -> list[dict]:
    """Render request validation errors as JSON-safe records.

    Pydantic embeds the raised exception object in ``ctx`` for value
    errors (for example a ``model_validator`` raising ``ValueError``).
    ``JSONResponse`` cannot serialize those, so they are stringified.
    """
    errors = []
    for error in exc.errors():
        item = dict(error)
        context = item.get("ctx")
        if isinstance(context, dict):
            item["ctx"] = {
                key: value
                if value is None or isinstance(value, (str, int, float, bool))
                else str(value)
                for key, value in context.items()
            }
        errors.append(item)
    return errors


@app.exception_handler(RequestValidationError)
async def handle_validation_exception(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": {
                "code": "invalid_argument",
                "message": "Request validation failed",
                "retryable": False,
                "errors": _serializable_validation_errors(exc),
            },
            "request_id": request.state.request_id,
            "trace_id": getattr(request.state, "trace_id", None),
        },
    )


@app.middleware("http")
async def reject_declared_oversized_uploads(request: Request, call_next):
    """Reject obviously oversized multipart uploads before body parsing."""
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    request.state.request_id = request_id
    trace_id = request.headers.get("X-Trace-ID") or str(uuid4())
    request.state.trace_id = trace_id
    request_id_token = routes.request_id_context.set(request_id)
    trace_id_token = routes.trace_id_context.set(trace_id)
    if (
        request.method == "POST"
        and request.url.path == "/api/v1/documents"
    ):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_bytes = int(content_length)
            except ValueError:
                declared_bytes = 0
            if declared_bytes > (
                routes.max_upload_bytes + MULTIPART_OVERHEAD_BYTES
            ):
                try:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "detail": {
                                "code": "resource_exhausted",
                                "message": (
                                    "Upload exceeds "
                                    f"{routes.max_upload_bytes} bytes"
                                ),
                                "retryable": False,
                            },
                            "request_id": request_id,
                        },
                        headers={
                            "X-Request-ID": request_id,
                            "X-Trace-ID": trace_id,
                        },
                    )
                finally:
                    routes.request_id_context.reset(request_id_token)
                    routes.trace_id_context.reset(trace_id_token)
    try:
        response = await call_next(request)
        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-Trace-ID", trace_id)
        return response
    finally:
        routes.request_id_context.reset(request_id_token)
        routes.trace_id_context.reset(trace_id_token)

app.include_router(routes.router, prefix="/api/v1", tags=["retrieval"])
app.include_router(webui.router)


def custom_openapi():
    """Describe shared correlation headers and the API's actual error envelope."""
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    components = schema.setdefault("components", {}).setdefault("schemas", {})
    error_schema = APIErrorResponse.model_json_schema(
        ref_template="#/components/schemas/{model}"
    )
    components.update(error_schema.pop("$defs", {}))
    components["APIErrorResponse"] = error_schema
    error_ref = {"$ref": "#/components/schemas/APIErrorResponse"}
    query_errors = {
        400: "Invalid query or unsupported request.",
        413: "Query exceeds the configured size limit.",
        429: "A request or resource budget was exhausted.",
        502: "A model backend returned an error.",
        503: "A required backend or storage service is unavailable.",
        504: "The request exceeded its deadline.",
    }
    for path, path_item in schema.get("paths", {}).items():
        for method, operation in path_item.items():
            if method not in {
                "get", "post", "put", "patch", "delete", "options", "head"
            }:
                continue
            # Callers may supply these IDs; every HTTP response returns them.
            parameters = operation.setdefault("parameters", [])
            for header, description in (
                (
                    "X-Request-ID",
                    "Caller-supplied request correlation ID; generated when omitted.",
                ),
                (
                    "X-Trace-ID",
                    "Caller-supplied trace correlation ID; generated when omitted.",
                ),
            ):
                if not any(
                    p.get("in") == "header"
                    and p.get("name", "").lower() == header.lower()
                    for p in parameters
                ):
                    parameters.append({
                        "name": header,
                        "in": "header",
                        "required": False,
                        "description": description,
                        "schema": {"type": "string"},
                    })
            responses = operation.setdefault("responses", {})
            if path in {
                "/api/v1/queries",
                "/api/v1/queries/stream",
                "/api/v1/query/text",
                "/api/v1/query/image",
            }:
                error_statuses = query_errors
            elif path == "/api/v1/ingest":
                error_statuses = {
                    400: "Invalid or unsupported path.",
                    403: "Path is outside the configured document root.",
                    404: "Path does not exist.",
                    500: "Document ingestion failed.",
                }
            elif path == "/api/v1/documents" and method == "post":
                error_statuses = {
                    400: "Invalid document request.",
                    409: "A conflicting document job or idempotency key exists.",
                    413: "Upload exceeds the configured size limit.",
                    503: "Metadata or object storage is unavailable.",
                }
            elif path == "/api/v1/documents":
                error_statuses = {503: "Metadata storage is unavailable."}
            elif path.endswith("/reindex"):
                error_statuses = {
                    404: "Document does not exist.",
                    409: "A conflicting document job exists.",
                    503: "Metadata or object storage is unavailable.",
                }
            elif path.startswith("/api/v1/documents/") and method == "get":
                error_statuses = {
                    404: "Document does not exist.",
                    503: "Metadata storage is unavailable.",
                }
            elif path.startswith("/api/v1/documents/"):
                error_statuses = {
                    404: "Document does not exist.",
                    409: "A conflicting document job exists.",
                    503: "Metadata or object storage is unavailable.",
                }
            elif path == "/api/v1/jobs":
                error_statuses = {503: "Metadata storage is unavailable."}
            elif path.startswith("/api/v1/jobs"):
                error_statuses = {
                    404: "Job does not exist.",
                    409: "Job cannot be cancelled or retried in its current state.",
                    503: "Metadata storage is unavailable.",
                }
            elif path == "/api/v1/health/ready":
                error_statuses = {
                    503: "One or more required dependencies are not ready."
                }
            else:
                error_statuses = {}
            for status, description in error_statuses.items():
                responses[str(status)] = {
                    "description": description,
                    "content": {"application/json": {"schema": error_ref}},
                }
            if "422" in responses:
                responses["422"] = {
                    "description": "Request validation failed.",
                    "content": {"application/json": {"schema": error_ref}},
                }
            for response in responses.values():
                response_headers = response.setdefault("headers", {})
                response_headers.setdefault("X-Request-ID", {
                    "description": "Request correlation ID for this response.",
                    "schema": {"type": "string"},
                })
                response_headers.setdefault("X-Trace-ID", {
                    "description": "Trace correlation ID for this response.",
                    "schema": {"type": "string"},
                })
    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi
