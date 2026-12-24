from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ExecutionContext(_message.Message):
    __slots__ = ("request_id", "trace_id", "run_id", "deadline_unix_ms", "pipeline_revision", "model_revision", "project_id", "dataset_id")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_UNIX_MS_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_REVISION_FIELD_NUMBER: _ClassVar[int]
    MODEL_REVISION_FIELD_NUMBER: _ClassVar[int]
    PROJECT_ID_FIELD_NUMBER: _ClassVar[int]
    DATASET_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    trace_id: str
    run_id: str
    deadline_unix_ms: int
    pipeline_revision: str
    model_revision: str
    project_id: str
    dataset_id: str
    def __init__(self, request_id: _Optional[str] = ..., trace_id: _Optional[str] = ..., run_id: _Optional[str] = ..., deadline_unix_ms: _Optional[int] = ..., pipeline_revision: _Optional[str] = ..., model_revision: _Optional[str] = ..., project_id: _Optional[str] = ..., dataset_id: _Optional[str] = ...) -> None: ...

class ErrorDetail(_message.Message):
    __slots__ = ("code", "message", "retryable")
    CODE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    RETRYABLE_FIELD_NUMBER: _ClassVar[int]
    code: str
    message: str
    retryable: bool
    def __init__(self, code: _Optional[str] = ..., message: _Optional[str] = ..., retryable: _Optional[bool] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("status", "service")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    SERVICE_FIELD_NUMBER: _ClassVar[int]
    status: str
    service: str
    def __init__(self, status: _Optional[str] = ..., service: _Optional[str] = ...) -> None: ...

class Vector(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, values: _Optional[_Iterable[float]] = ...) -> None: ...

class EmbedRequest(_message.Message):
    __slots__ = ("context", "inputs", "role", "typed_inputs", "parts", "part_groups")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    INPUTS_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    TYPED_INPUTS_FIELD_NUMBER: _ClassVar[int]
    PARTS_FIELD_NUMBER: _ClassVar[int]
    PART_GROUPS_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    inputs: _containers.RepeatedScalarFieldContainer[str]
    role: str
    typed_inputs: _containers.RepeatedCompositeFieldContainer[EmbedInput]
    parts: _containers.RepeatedCompositeFieldContainer[ContentPart]
    part_groups: _containers.RepeatedCompositeFieldContainer[EmbedPartGroup]
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., inputs: _Optional[_Iterable[str]] = ..., role: _Optional[str] = ..., typed_inputs: _Optional[_Iterable[_Union[EmbedInput, _Mapping]]] = ..., parts: _Optional[_Iterable[_Union[ContentPart, _Mapping]]] = ..., part_groups: _Optional[_Iterable[_Union[EmbedPartGroup, _Mapping]]] = ...) -> None: ...

class MediaReference(_message.Message):
    __slots__ = ("data_url", "object_key", "mime_type", "filename", "start_seconds", "end_seconds", "sha256", "byte_size")
    DATA_URL_FIELD_NUMBER: _ClassVar[int]
    OBJECT_KEY_FIELD_NUMBER: _ClassVar[int]
    MIME_TYPE_FIELD_NUMBER: _ClassVar[int]
    FILENAME_FIELD_NUMBER: _ClassVar[int]
    START_SECONDS_FIELD_NUMBER: _ClassVar[int]
    END_SECONDS_FIELD_NUMBER: _ClassVar[int]
    SHA256_FIELD_NUMBER: _ClassVar[int]
    BYTE_SIZE_FIELD_NUMBER: _ClassVar[int]
    data_url: str
    object_key: str
    mime_type: str
    filename: str
    start_seconds: float
    end_seconds: float
    sha256: str
    byte_size: int
    def __init__(self, data_url: _Optional[str] = ..., object_key: _Optional[str] = ..., mime_type: _Optional[str] = ..., filename: _Optional[str] = ..., start_seconds: _Optional[float] = ..., end_seconds: _Optional[float] = ..., sha256: _Optional[str] = ..., byte_size: _Optional[int] = ...) -> None: ...

class ContentPart(_message.Message):
    __slots__ = ("kind", "text", "media_bytes", "media_ref")
    KIND_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    MEDIA_BYTES_FIELD_NUMBER: _ClassVar[int]
    MEDIA_REF_FIELD_NUMBER: _ClassVar[int]
    kind: str
    text: str
    media_bytes: bytes
    media_ref: MediaReference
    def __init__(self, kind: _Optional[str] = ..., text: _Optional[str] = ..., media_bytes: _Optional[bytes] = ..., media_ref: _Optional[_Union[MediaReference, _Mapping]] = ...) -> None: ...

class EmbedInput(_message.Message):
    __slots__ = ("text", "image_bytes", "audio_bytes", "video_bytes")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    IMAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    AUDIO_BYTES_FIELD_NUMBER: _ClassVar[int]
    VIDEO_BYTES_FIELD_NUMBER: _ClassVar[int]
    text: str
    image_bytes: bytes
    audio_bytes: bytes
    video_bytes: bytes
    def __init__(self, text: _Optional[str] = ..., image_bytes: _Optional[bytes] = ..., audio_bytes: _Optional[bytes] = ..., video_bytes: _Optional[bytes] = ...) -> None: ...

class EmbedPartGroup(_message.Message):
    __slots__ = ("parts",)
    PARTS_FIELD_NUMBER: _ClassVar[int]
    parts: _containers.RepeatedCompositeFieldContainer[ContentPart]
    def __init__(self, parts: _Optional[_Iterable[_Union[ContentPart, _Mapping]]] = ...) -> None: ...

class EmbedResponse(_message.Message):
    __slots__ = ("embeddings", "model", "dimension", "model_revision", "pipeline_revision", "elapsed_ms", "queue_wait_ms")
    EMBEDDINGS_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    DIMENSION_FIELD_NUMBER: _ClassVar[int]
    MODEL_REVISION_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_REVISION_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    QUEUE_WAIT_MS_FIELD_NUMBER: _ClassVar[int]
    embeddings: _containers.RepeatedCompositeFieldContainer[Vector]
    model: str
    dimension: int
    model_revision: str
    pipeline_revision: str
    elapsed_ms: int
    queue_wait_ms: int
    def __init__(self, embeddings: _Optional[_Iterable[_Union[Vector, _Mapping]]] = ..., model: _Optional[str] = ..., dimension: _Optional[int] = ..., model_revision: _Optional[str] = ..., pipeline_revision: _Optional[str] = ..., elapsed_ms: _Optional[int] = ..., queue_wait_ms: _Optional[int] = ...) -> None: ...

class RetrieveRequest(_message.Message):
    __slots__ = ("context", "query_embedding", "top_k", "modality_filter")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    QUERY_EMBEDDING_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    MODALITY_FILTER_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    query_embedding: Vector
    top_k: int
    modality_filter: str
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., query_embedding: _Optional[_Union[Vector, _Mapping]] = ..., top_k: _Optional[int] = ..., modality_filter: _Optional[str] = ...) -> None: ...

class Candidate(_message.Message):
    __slots__ = ("id", "score", "source", "modality", "metadata_json", "retrieval_score")
    ID_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    RETRIEVAL_SCORE_FIELD_NUMBER: _ClassVar[int]
    id: int
    score: float
    source: str
    modality: str
    metadata_json: str
    retrieval_score: float
    def __init__(self, id: _Optional[int] = ..., score: _Optional[float] = ..., source: _Optional[str] = ..., modality: _Optional[str] = ..., metadata_json: _Optional[str] = ..., retrieval_score: _Optional[float] = ...) -> None: ...

class RetrieveResponse(_message.Message):
    __slots__ = ("candidates", "model", "model_revision", "elapsed_ms", "backend_timings_json")
    CANDIDATES_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    MODEL_REVISION_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    BACKEND_TIMINGS_JSON_FIELD_NUMBER: _ClassVar[int]
    candidates: _containers.RepeatedCompositeFieldContainer[Candidate]
    model: str
    model_revision: str
    elapsed_ms: int
    backend_timings_json: str
    def __init__(self, candidates: _Optional[_Iterable[_Union[Candidate, _Mapping]]] = ..., model: _Optional[str] = ..., model_revision: _Optional[str] = ..., elapsed_ms: _Optional[int] = ..., backend_timings_json: _Optional[str] = ...) -> None: ...

class VectorRecord(_message.Message):
    __slots__ = ("vector", "source", "modality", "metadata_json")
    VECTOR_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    vector: Vector
    source: str
    modality: str
    metadata_json: str
    def __init__(self, vector: _Optional[_Union[Vector, _Mapping]] = ..., source: _Optional[str] = ..., modality: _Optional[str] = ..., metadata_json: _Optional[str] = ...) -> None: ...

class UpsertRequest(_message.Message):
    __slots__ = ("context", "records")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    RECORDS_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    records: _containers.RepeatedCompositeFieldContainer[VectorRecord]
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., records: _Optional[_Iterable[_Union[VectorRecord, _Mapping]]] = ...) -> None: ...

class UpsertResponse(_message.Message):
    __slots__ = ("inserted", "elapsed_ms", "backend_timings_json")
    INSERTED_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    BACKEND_TIMINGS_JSON_FIELD_NUMBER: _ClassVar[int]
    inserted: int
    elapsed_ms: int
    backend_timings_json: str
    def __init__(self, inserted: _Optional[int] = ..., elapsed_ms: _Optional[int] = ..., backend_timings_json: _Optional[str] = ...) -> None: ...

class DeleteDocumentRequest(_message.Message):
    __slots__ = ("context", "document_id")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    document_id: str
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., document_id: _Optional[str] = ...) -> None: ...

class DeleteDocumentResponse(_message.Message):
    __slots__ = ("deleted", "elapsed_ms")
    DELETED_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    deleted: int
    elapsed_ms: int
    def __init__(self, deleted: _Optional[int] = ..., elapsed_ms: _Optional[int] = ...) -> None: ...

class CollectionStatsRequest(_message.Message):
    __slots__ = ("context",)
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ...) -> None: ...

class CollectionStatsResponse(_message.Message):
    __slots__ = ("stats_json", "elapsed_ms")
    STATS_JSON_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    stats_json: str
    elapsed_ms: int
    def __init__(self, stats_json: _Optional[str] = ..., elapsed_ms: _Optional[int] = ...) -> None: ...

class RerankQuery(_message.Message):
    __slots__ = ("text", "image_bytes", "audio_bytes", "video_bytes")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    IMAGE_BYTES_FIELD_NUMBER: _ClassVar[int]
    AUDIO_BYTES_FIELD_NUMBER: _ClassVar[int]
    VIDEO_BYTES_FIELD_NUMBER: _ClassVar[int]
    text: str
    image_bytes: bytes
    audio_bytes: bytes
    video_bytes: bytes
    def __init__(self, text: _Optional[str] = ..., image_bytes: _Optional[bytes] = ..., audio_bytes: _Optional[bytes] = ..., video_bytes: _Optional[bytes] = ...) -> None: ...

class RerankCandidate(_message.Message):
    __slots__ = ("id", "source", "modality", "metadata_json", "retrieval_score")
    ID_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    RETRIEVAL_SCORE_FIELD_NUMBER: _ClassVar[int]
    id: int
    source: str
    modality: str
    metadata_json: str
    retrieval_score: float
    def __init__(self, id: _Optional[int] = ..., source: _Optional[str] = ..., modality: _Optional[str] = ..., metadata_json: _Optional[str] = ..., retrieval_score: _Optional[float] = ...) -> None: ...

class RerankRequest(_message.Message):
    __slots__ = ("context", "query", "candidates", "top_k")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    CANDIDATES_FIELD_NUMBER: _ClassVar[int]
    TOP_K_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    query: RerankQuery
    candidates: _containers.RepeatedCompositeFieldContainer[RerankCandidate]
    top_k: int
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., query: _Optional[_Union[RerankQuery, _Mapping]] = ..., candidates: _Optional[_Iterable[_Union[RerankCandidate, _Mapping]]] = ..., top_k: _Optional[int] = ...) -> None: ...

class RerankedCandidate(_message.Message):
    __slots__ = ("id", "source", "modality", "metadata_json", "retrieval_score", "rerank_score", "original_rank")
    ID_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    RETRIEVAL_SCORE_FIELD_NUMBER: _ClassVar[int]
    RERANK_SCORE_FIELD_NUMBER: _ClassVar[int]
    ORIGINAL_RANK_FIELD_NUMBER: _ClassVar[int]
    id: int
    source: str
    modality: str
    metadata_json: str
    retrieval_score: float
    rerank_score: float
    original_rank: int
    def __init__(self, id: _Optional[int] = ..., source: _Optional[str] = ..., modality: _Optional[str] = ..., metadata_json: _Optional[str] = ..., retrieval_score: _Optional[float] = ..., rerank_score: _Optional[float] = ..., original_rank: _Optional[int] = ...) -> None: ...

class RerankResponse(_message.Message):
    __slots__ = ("candidates", "model", "model_revision", "elapsed_ms")
    CANDIDATES_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    MODEL_REVISION_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    candidates: _containers.RepeatedCompositeFieldContainer[RerankedCandidate]
    model: str
    model_revision: str
    elapsed_ms: int
    def __init__(self, candidates: _Optional[_Iterable[_Union[RerankedCandidate, _Mapping]]] = ..., model: _Optional[str] = ..., model_revision: _Optional[str] = ..., elapsed_ms: _Optional[int] = ...) -> None: ...

class GenerateRequest(_message.Message):
    __slots__ = ("context", "query", "assembled_context", "stream", "parts")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    QUERY_FIELD_NUMBER: _ClassVar[int]
    ASSEMBLED_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    STREAM_FIELD_NUMBER: _ClassVar[int]
    PARTS_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    query: str
    assembled_context: str
    stream: bool
    parts: _containers.RepeatedCompositeFieldContainer[ContentPart]
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., query: _Optional[str] = ..., assembled_context: _Optional[str] = ..., stream: _Optional[bool] = ..., parts: _Optional[_Iterable[_Union[ContentPart, _Mapping]]] = ...) -> None: ...

class GenerateResponse(_message.Message):
    __slots__ = ("answer", "model", "usage_json", "elapsed_ms")
    ANSWER_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    USAGE_JSON_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    answer: str
    model: str
    usage_json: str
    elapsed_ms: int
    def __init__(self, answer: _Optional[str] = ..., model: _Optional[str] = ..., usage_json: _Optional[str] = ..., elapsed_ms: _Optional[int] = ...) -> None: ...

class GenerateChunk(_message.Message):
    __slots__ = ("text", "done", "error", "elapsed_ms")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    DONE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    text: str
    done: bool
    error: ErrorDetail
    elapsed_ms: int
    def __init__(self, text: _Optional[str] = ..., done: _Optional[bool] = ..., error: _Optional[_Union[ErrorDetail, _Mapping]] = ..., elapsed_ms: _Optional[int] = ...) -> None: ...

class MediaPreprocessRequest(_message.Message):
    __slots__ = ("context", "object_key", "mime_type", "media_bytes", "document_id", "pipeline_revision")
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    OBJECT_KEY_FIELD_NUMBER: _ClassVar[int]
    MIME_TYPE_FIELD_NUMBER: _ClassVar[int]
    MEDIA_BYTES_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_REVISION_FIELD_NUMBER: _ClassVar[int]
    context: ExecutionContext
    object_key: str
    mime_type: str
    media_bytes: bytes
    document_id: str
    pipeline_revision: str
    def __init__(self, context: _Optional[_Union[ExecutionContext, _Mapping]] = ..., object_key: _Optional[str] = ..., mime_type: _Optional[str] = ..., media_bytes: _Optional[bytes] = ..., document_id: _Optional[str] = ..., pipeline_revision: _Optional[str] = ...) -> None: ...

class PreprocessedChunk(_message.Message):
    __slots__ = ("modality", "content_bytes", "derived_text", "start_seconds", "end_seconds", "segment_id", "representative_frame", "metadata_json", "frames")
    MODALITY_FIELD_NUMBER: _ClassVar[int]
    CONTENT_BYTES_FIELD_NUMBER: _ClassVar[int]
    DERIVED_TEXT_FIELD_NUMBER: _ClassVar[int]
    START_SECONDS_FIELD_NUMBER: _ClassVar[int]
    END_SECONDS_FIELD_NUMBER: _ClassVar[int]
    SEGMENT_ID_FIELD_NUMBER: _ClassVar[int]
    REPRESENTATIVE_FRAME_FIELD_NUMBER: _ClassVar[int]
    METADATA_JSON_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    modality: str
    content_bytes: bytes
    derived_text: str
    start_seconds: float
    end_seconds: float
    segment_id: str
    representative_frame: bytes
    metadata_json: str
    frames: _containers.RepeatedScalarFieldContainer[bytes]
    def __init__(self, modality: _Optional[str] = ..., content_bytes: _Optional[bytes] = ..., derived_text: _Optional[str] = ..., start_seconds: _Optional[float] = ..., end_seconds: _Optional[float] = ..., segment_id: _Optional[str] = ..., representative_frame: _Optional[bytes] = ..., metadata_json: _Optional[str] = ..., frames: _Optional[_Iterable[bytes]] = ...) -> None: ...

class MediaPreprocessResponse(_message.Message):
    __slots__ = ("chunks", "pipeline_revision", "model_revision", "elapsed_ms")
    CHUNKS_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_REVISION_FIELD_NUMBER: _ClassVar[int]
    MODEL_REVISION_FIELD_NUMBER: _ClassVar[int]
    ELAPSED_MS_FIELD_NUMBER: _ClassVar[int]
    chunks: _containers.RepeatedCompositeFieldContainer[PreprocessedChunk]
    pipeline_revision: str
    model_revision: str
    elapsed_ms: int
    def __init__(self, chunks: _Optional[_Iterable[_Union[PreprocessedChunk, _Mapping]]] = ..., pipeline_revision: _Optional[str] = ..., model_revision: _Optional[str] = ..., elapsed_ms: _Optional[int] = ...) -> None: ...
