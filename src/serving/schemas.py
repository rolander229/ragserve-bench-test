"""Pydantic request/response schemas for the API."""

from typing import Literal
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Modality = Literal[
    "pdf_page", "text_chunk", "text", "image",
    "audio_segment", "video_segment", "audio", "video",
]


class MediaReference(BaseModel):
    data_url: str | None = None
    object_key: str | None = None
    mime_type: str | None = None
    filename: str | None = None
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    sha256: str | None = Field(default=None, min_length=64, max_length=64)
    byte_size: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_reference(self):
        if bool(self.data_url) == bool(self.object_key):
            raise ValueError("exactly one of data_url or object_key is required")
        if self.data_url and not self.data_url.startswith("data:"):
            raise ValueError("data_url must use the data: scheme")
        if self.object_key:
            key = PurePosixPath(self.object_key)
            if key.is_absolute() or ".." in key.parts:
                raise ValueError("object_key is invalid")
        if self.mime_type and "/" not in self.mime_type:
            raise ValueError("mime_type must be a valid MIME type")
        if self.end_seconds is not None and self.start_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must exceed start_seconds")
        if self.sha256 is not None:
            try:
                int(self.sha256, 16)
            except ValueError as exc:
                raise ValueError("sha256 must be hexadecimal") from exc
        return self


class ContentPartRequest(BaseModel):
    kind: Literal["text", "image", "audio", "video"] = Field(
        description="Part modality. Text parts require text; other kinds require media.",
    )
    text: str | None = Field(default=None, min_length=1, max_length=32_000)
    media: MediaReference | None = Field(
        default=None,
        description="Nested media reference. Alternatively pass its fields at the top level.",
    )
    data_url: str | None = None
    object_key: str | None = None
    mime_type: str | None = None
    filename: str | None = None
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, ge=0)
    sha256: str | None = Field(default=None, min_length=64, max_length=64)
    byte_size: int | None = Field(default=None, ge=0)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("text part must not be empty")
        return value

    @model_validator(mode="after")
    def validate_value(self):
        top_level_media = any(value is not None for value in (
            self.data_url, self.object_key, self.mime_type, self.filename,
            self.start_seconds, self.end_seconds,
            self.sha256, self.byte_size,
        ))
        if self.media is not None and top_level_media:
            raise ValueError("media cannot be combined with top-level media fields")
        if self.media is None and top_level_media:
            self.media = MediaReference(
                data_url=self.data_url, object_key=self.object_key,
                mime_type=self.mime_type, filename=self.filename,
                start_seconds=self.start_seconds, end_seconds=self.end_seconds,
                sha256=self.sha256, byte_size=self.byte_size,
            )
        if self.kind == "text":
            if not self.text:
                raise ValueError("text part requires text")
            if self.media is not None:
                raise ValueError("text part cannot contain media")
        else:
            if self.text is not None:
                raise ValueError("media part cannot contain text")
            if self.media is None:
                raise ValueError("media part requires media reference")
        if self.media is not None and self.media.mime_type:
            prefix = self.media.mime_type.split("/", 1)[0]
            if prefix != self.kind and not (self.kind == "video" and prefix == "application"):
                raise ValueError("media MIME type does not match part kind")
        return self


class TextQueryRequest(BaseModel):
    """Request body for text-based retrieval."""

    query: str = Field(..., min_length=1, max_length=32_000, description="Text query string")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of final results to return.")
    modality_filter: Modality | None = Field(
        default=None,
        description="Filter by modality type: pdf_page, text_chunk, text, image",
    )
    timeout_ms: int | None = Field(default=None, ge=1, le=120_000, description="End-to-end request deadline in milliseconds.")
    candidate_k: int | None = Field(default=None, ge=1, le=100, description="Candidate pool size before reranking; must be at least top_k.")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be empty")
        return value

    @model_validator(mode="after")
    def validate_candidate_policy(self):
        if self.candidate_k is not None and self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        return self


class SearchResult(BaseModel):
    """A single search result."""

    id: int
    score: float
    source: str
    modality: str
    metadata: dict
    retrieval_score: float | None = None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    """Response for search queries."""

    query: str
    results: list[SearchResult]
    total: int
    request_id: str | None = None
    trace_id: str | None = None
    timings_ms: dict[str, float] | None = None
    backend_timings_ms: dict[str, float] | None = None
    backend_errors: list[dict] | None = None


class APIErrorDetail(BaseModel):
    """Structured error detail, including optional validation and timing data."""

    model_config = ConfigDict(extra="allow")
    code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="Human-readable error description.")
    retryable: bool = Field(description="Whether retrying the operation may help.")
    errors: list[dict] | None = None
    request_id: str | None = None
    trace_id: str | None = None
    timings_ms: dict[str, float] | None = None
    backend_timings_ms: dict[str, float] | None = None
    backend_errors: list[dict] | None = None


class APIErrorResponse(BaseModel):
    """Error envelope returned by the HTTP API."""

    detail: APIErrorDetail = Field(
        description=(
            "Error detail with code, message and retryable; validation errors may "
            "also include an errors list and query failures may include timing fields."
        )
    )
    request_id: str | None = None
    trace_id: str | None = None


class GenerationOptions(BaseModel):
    """Per-request overrides; backend URL and credentials remain server-owned."""

    model_config = {"extra": "forbid", "allow_inf_nan": False}
    model: str | None = Field(default=None, min_length=1, max_length=256, description="Optional per-request model name; backend URL and API key remain server configuration.")
    max_tokens: int | None = Field(default=None, ge=1, le=131072, description="Maximum generated tokens.")
    temperature: float | None = Field(default=None, ge=0, le=2, description="Sampling temperature supported by the configured backend.")
    top_p: float | None = Field(default=None, gt=0, le=1, description="Nucleus sampling probability supported by the configured backend.")
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2, description="Frequency penalty supported by the configured backend.")
    presence_penalty: float | None = Field(default=None, ge=-2, le=2, description="Presence penalty supported by the configured backend.")
    seed: int | None = Field(default=None, description="Optional deterministic sampling seed if supported by the backend.")


class QueryRequest(BaseModel):
    generation: GenerationOptions | None = None
    saturation_threshold: float | None = Field(default=None, allow_inf_nan=False, description="L2/L3 reranker raw-score saturation threshold. Must be calibrated for the configured reranker.")
    drift_threshold: float | None = Field(default=None, allow_inf_nan=False, description="L2/L3 reranker raw-score drift threshold. Must be calibrated for the configured reranker.")
    query: str | None = Field(default=None, min_length=1, max_length=32_000)
    parts: list[ContentPartRequest] | None = Field(default=None, min_length=1, max_length=16)
    top_k: int = Field(default=10, ge=1, le=100, description="Number of final citations/results to return.")
    max_rounds: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Retrieval hops; 1 keeps the single-round pipeline",
    )
    stop_policy: Literal["l1", "l2", "l3", "l1l3"] = Field(
        default="l1",
        description=(
            "Multi-hop stop rules (only used when max_rounds > 1): l1 = "
            "round budget/no-new-evidence; l2 = L1 + calibrated reranker score "
            "thresholds; l3 = L2 + LLM evidence-sufficiency judge; l1l3 = L1 + "
            "LLM judge without score thresholds. L2/L3 require at least one "
            "request or server threshold; thresholds only act when reranker "
            "scores are available. L3/L1L3 require a configured generation "
            "backend. The streaming endpoint rejects max_rounds > 1."
        ),
    )
    modality_filter: Modality | None = Field(default=None, description="Restrict results to one content modality.")
    timeout_ms: int | None = Field(default=None, ge=1, le=120_000, description="End-to-end request deadline in milliseconds; server default applies when omitted.")
    run_id: str | None = Field(default=None, min_length=1, max_length=128)
    pipeline_revision: str | None = Field(
        default=None, min_length=1, max_length=256
    )
    model_revision: str | None = Field(
        default=None, min_length=1, max_length=256
    )
    project_id: str | None = Field(default=None, min_length=1, max_length=128)
    dataset_id: str | None = Field(default=None, min_length=1, max_length=128)
    tenant_id: str | None = Field(default=None, min_length=1, max_length=128)
    candidate_k: int | None = Field(default=None, ge=1, le=100, description="Candidate pool size before reranking; must be at least top_k.")
    context_max_chars: int | None = Field(default=None, ge=0, le=1_000_000, description="Maximum assembled evidence context characters.")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be empty")
        return value

    @model_validator(mode="after")
    def validate_candidate_policy(self):
        if not self.query and not self.parts:
            raise ValueError("query or parts must be provided")
        if self.query and self.parts:
            raise ValueError("query and parts cannot be combined")
        if self.candidate_k is not None and self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        return self


class HopTraceResponse(BaseModel):
    """Per-hop observability record for the multi-hop loop."""

    hop: int
    query: str
    new_unique_ids: int
    stop_reason: str | None = None
    evidence_size: int = 0
    elapsed_ms: float = 0.0
    planner_degraded: bool = False
    top_rerank_score: float | None = None
    retrieved_ids: list[int] = Field(default_factory=list)
    new_ids: list[int] = Field(default_factory=list)


class QueryResponse(BaseModel):
    request_id: str
    trace_id: str
    run_id: str | None = None
    answer: str
    citations: list[SearchResult]
    candidates: list[SearchResult]
    hop_trace: list[HopTraceResponse] = Field(default_factory=list)
    timings_ms: dict[str, float]
    backend_timings_ms: dict[str, float] = Field(default_factory=dict)
    backend_errors: list[dict] = Field(default_factory=list)
    model: str


class IngestRequest(BaseModel):
    """Request body for document ingestion."""

    path: str = Field(
        ...,
        description="File or directory path inside the configured document root. Local/in-process ingestion only.",
    )


class IngestResponse(BaseModel):
    """Response for ingestion requests."""

    status: str
    total_files: int
    total_chunks: int
    skipped: int


class DocumentAcceptedResponse(BaseModel):
    document_id: str
    job_id: str
    status: str


class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    object_key: str
    checksum: str
    status: str
    created_at: str | None = None
    updated_at: str | None = None


class DocumentListResponse(BaseModel):
    """Response for document listings."""

    documents: list[DocumentResponse]
    total: int


class JobResponse(BaseModel):
    job_id: str
    document_id: str
    status: str
    chunks: int | None = None
    error: str | None = None
    stage: str = "preprocess"
    attempt: int = 0
    error_code: str | None = None
    document_filename: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class JobListResponse(BaseModel):
    """Response for job listings."""

    jobs: list[JobResponse]
    total: int


class HealthResponse(BaseModel):
    """Response for health check."""

    status: str
    model_loaded: bool | None = None
    collection_stats: dict | None = None
    mode: str = "local"
    dependencies: dict[str, dict] = Field(default_factory=dict)
