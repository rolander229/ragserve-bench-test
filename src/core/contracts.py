"""Domain contracts shared by local and remote RAG implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
import math
from typing import Any, Generic, Literal, Protocol, TypeVar
from uuid import uuid4
from pathlib import PurePosixPath

from .errors import DeadlineExceeded, InvalidArgument, RequestCancelled


InputKind = Literal["text", "image", "audio", "video"]


@dataclass(frozen=True)
class MediaRef:
    """Authorized reference to media held outside the request body."""

    data_url: str | None = None
    object_key: str | None = None
    mime_type: str | None = None
    filename: str | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    sha256: str | None = None
    byte_size: int | None = None

    def __post_init__(self) -> None:
        if bool(self.data_url) == bool(self.object_key):
            raise InvalidArgument("Exactly one of data_url or object_key is required")
        if self.data_url is not None and not self.data_url.startswith("data:"):
            raise InvalidArgument("data_url must use the data: scheme")
        if self.object_key is not None:
            key = PurePosixPath(self.object_key)
            if key.is_absolute() or ".." in key.parts:
                raise InvalidArgument("object_key is invalid")
        if self.mime_type is not None and (
            not isinstance(self.mime_type, str) or "/" not in self.mime_type
        ):
            raise InvalidArgument("mime_type must be a valid MIME type")
        if self.start_seconds is not None and self.start_seconds < 0:
            raise InvalidArgument("start_seconds must not be negative")
        if self.end_seconds is not None and self.end_seconds < 0:
            raise InvalidArgument("end_seconds must not be negative")
        if (self.start_seconds is not None and self.end_seconds is not None
                and self.end_seconds <= self.start_seconds):
            raise InvalidArgument("end_seconds must exceed start_seconds")
        if self.sha256 is not None:
            if len(self.sha256) != 64 or any(char not in "0123456789abcdefABCDEF" for char in self.sha256):
                raise InvalidArgument("sha256 must be a 64-character hexadecimal digest")
        if self.byte_size is not None and (isinstance(self.byte_size, bool) or self.byte_size < 0):
            raise InvalidArgument("byte_size must not be negative")


@dataclass(frozen=True)
class ContentPart:
    """One ordered multimodal input part."""

    kind: InputKind
    value: Any
    mime_type: str | None = None
    filename: str | None = None
    media_ref: MediaRef | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"text", "image", "audio", "video"}:
            raise InvalidArgument("Unsupported content part kind")
        effective_mime = self.mime_type or (
            self.media_ref.mime_type if self.media_ref is not None else None
        )
        if effective_mime is not None:
            if not isinstance(effective_mime, str) or "/" not in effective_mime:
                raise InvalidArgument("mime_type must be a valid MIME type")
            prefix = effective_mime.split("/", 1)[0].lower()
            if prefix != self.kind:
                raise InvalidArgument("media MIME type does not match part kind")
        if self.kind == "text":
            if not isinstance(self.value, str) or not self.value.strip():
                raise InvalidArgument("Text part must not be empty")
        elif self.media_ref is None and self.value is None:
            raise InvalidArgument("Media part requires a value or reference")
        elif isinstance(self.value, (bytes, bytearray, memoryview)) and not self.value:
            raise InvalidArgument("Media part must not be empty")
T = TypeVar("T")


@dataclass(frozen=True)
class QueryInput:
    """Normalized single-round query input shared by local and remote paths."""

    kind: InputKind
    value: Any
    filename: str | None = None
    mime_type: str | None = None
    parts: tuple[ContentPart, ...] = ()

    def __post_init__(self) -> None:
        if self.parts:
            if self.kind not in {"text", "image", "audio", "video"}:
                raise InvalidArgument("Unsupported QueryInput kind")
            if not all(isinstance(part, ContentPart) for part in self.parts):
                raise InvalidArgument("QueryInput parts must contain ContentPart values")
            return
        if not isinstance(self.kind, str) or self.kind not in {"text", "image", "audio", "video"}:
            raise InvalidArgument("Unsupported QueryInput kind")
        if self.kind == "text":
            if not isinstance(self.value, str) or not self.value.strip():
                raise InvalidArgument("Text query must not be empty")
        elif self.kind == "image":
            # Avoid importing Pillow at module import time for RPC-only users.
            try:
                from PIL import Image

                valid_image = isinstance(self.value, Image.Image)
            except ImportError:  # pragma: no cover - Pillow is a project dep
                valid_image = False
            if not valid_image:
                raise InvalidArgument("Image query must be a decoded image")
        elif self.value is None and self.parts == ():
            raise InvalidArgument(f"{self.kind} query requires a decoded value or media reference")

    @classmethod
    def from_text(
        cls, value: str, *, filename: str | None = None, mime_type: str | None = None
    ) -> "QueryInput":
        if not isinstance(value, str):
            raise InvalidArgument("Text query must be a string")
        return cls("text", value.strip(), filename, mime_type)

    @classmethod
    def from_image(
        cls, value: Any, *, filename: str | None = None, mime_type: str | None = None
    ) -> "QueryInput":
        return cls("image", value, filename, mime_type)

    @classmethod
    def from_media(cls, kind: InputKind, value: Any, *, filename: str | None = None,
                   mime_type: str | None = None) -> "QueryInput":
        if kind not in {"image", "audio", "video"}:
            raise InvalidArgument("from_media kind must be image, audio or video")
        return cls(kind, value, filename, mime_type)

    @classmethod
    def from_parts(cls, parts: list[ContentPart] | tuple[ContentPart, ...]) -> "QueryInput":
        normalized = tuple(parts)
        if not normalized:
            raise InvalidArgument("At least one content part is required")
        first = normalized[0]
        return cls(first.kind, first.value, first.filename, first.mime_type, normalized)

    @classmethod
    def normalize(
        cls,
        value: Any,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> "QueryInput":
        if isinstance(value, str):
            return cls.from_text(
                value, filename=filename, mime_type=mime_type
            )
        if isinstance(value, (bytes, bytearray, memoryview)):
            return cls("audio", bytes(value), filename, mime_type)
        if isinstance(value, (list, tuple)):
            parts = []
            for item in value:
                if isinstance(item, ContentPart):
                    parts.append(item)
                elif isinstance(item, str):
                    parts.append(ContentPart("text", item))
                elif isinstance(item, (bytes, bytearray, memoryview)):
                    parts.append(ContentPart("audio", bytes(item)))
                else:
                    parts.append(ContentPart("image", item))
            return cls.from_parts(parts)
        try:
            from PIL import Image

            if isinstance(value, Image.Image):
                return cls.from_image(
                    value, filename=filename, mime_type=mime_type
                )
        except ImportError:  # pragma: no cover
            pass
        raise InvalidArgument(
            f"Unsupported query input type: {type(value).__name__}"
        )


def weighted_rrf(rankings: dict[str, list[Candidate]], weights: dict[str, float] | None = None,
                k0: int = 60, limit: int | None = None) -> list[Candidate]:
    """Merge ranked candidate lists while retaining per-route provenance."""
    if k0 < 1:
        raise InvalidArgument("RRF k0 must be positive")
    weights = weights or {}
    merged: dict[str, Candidate] = {}
    scores: dict[str, float] = {}
    routes: dict[str, list[str]] = {}
    route_scores: dict[str, dict[str, float]] = {}
    for route, candidates in rankings.items():
        weight = float(weights.get(route, 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise InvalidArgument("RRF weights must be finite and non-negative")
        for rank, candidate in enumerate(candidates, 1):
            key = str(candidate.metadata.get("logical_candidate_id", candidate.id))
            scores[key] = scores.get(key, 0.0) + weight / (k0 + rank)
            routes.setdefault(key, []).append(route)
            route_scores.setdefault(key, {})[route] = float(candidate.score)
            merged.setdefault(key, candidate)
    result = []
    for candidate_id, candidate in merged.items():
        metadata = dict(candidate.metadata)
        metadata["rrf_routes"] = routes[candidate_id]
        metadata["rrf_score"] = scores[candidate_id]
        metadata["rrf_route_scores"] = route_scores[candidate_id]
        result.append(Candidate(candidate.id, scores[candidate_id], candidate.source,
                                candidate.modality, metadata,
                                retrieval_score=candidate.retrieval_score,
                                rerank_score=candidate.rerank_score))
    result.sort(key=lambda item: (-item.score, item.id))
    return result if limit is None else result[:limit]


@dataclass(frozen=True)
class RetrievalPolicy:
    """Bounds and context policy for one retrieval round."""

    top_k: int = 10
    candidate_k: int | None = None
    modality_filter: str | None = None
    context_max_chars: int = 12_000

    def __post_init__(self) -> None:
        candidate_k = self.top_k if self.candidate_k is None else self.candidate_k
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise InvalidArgument("top_k must be an integer")
        if self.top_k < 1 or self.top_k > 100:
            raise InvalidArgument("top_k must be between 1 and 100")
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int):
            raise InvalidArgument("candidate_k must be an integer")
        if candidate_k < self.top_k or candidate_k > 100:
            raise InvalidArgument(
                "candidate_k must be between top_k and 100"
            )
        if self.modality_filter is not None and not isinstance(self.modality_filter, str):
            raise InvalidArgument("modality_filter must be a single modality string")
        if self.modality_filter is not None and self.modality_filter not in {
            "pdf_page",
            "text_chunk",
            "text",
            "image",
            "audio_segment",
            "video_segment",
            "audio",
            "video",
        }:
            raise InvalidArgument("Unsupported modality filter")
        if isinstance(self.context_max_chars, bool) or not isinstance(
            self.context_max_chars, int
        ):
            raise InvalidArgument("context_max_chars must be an integer")
        if self.context_max_chars < 0:
            raise InvalidArgument("context_max_chars must not be negative")
        object.__setattr__(self, "candidate_k", candidate_k)


@dataclass(frozen=True)
class RetrievalPlan:
    """Future-facing retrieval plan container.

    ``max_rounds == 1`` still runs the original single-round pipeline.  The
    multi-hop Step 1 loop (``src/core/multihop.py``) reads ``max_rounds >= 2``
    and reuses this container so no later step has to change the public
    contract.
    """

    policy: RetrievalPolicy = field(default_factory=RetrievalPolicy)
    name: str = "single-round"
    max_rounds: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.policy, RetrievalPolicy):
            raise InvalidArgument("RetrievalPlan policy must be RetrievalPolicy")
        if isinstance(self.max_rounds, bool) or not isinstance(self.max_rounds, int):
            raise InvalidArgument("RetrievalPlan max_rounds must be an integer")
        if self.max_rounds < 1:
            raise InvalidArgument("RetrievalPlan max_rounds must be positive")


@dataclass
class RoundState:
    """State envelope reserved for future multi-round retrieval."""

    round_index: int = 0
    query: QueryInput | None = None
    candidates: list[Any] = field(default_factory=list)
    complete: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.round_index, bool) or not isinstance(self.round_index, int):
            raise InvalidArgument("RoundState round_index must be an integer")
        if self.round_index < 0:
            raise InvalidArgument("RoundState round_index must not be negative")


@dataclass
class StageResult(Generic[T]):
    """Normalized result envelope for a pipeline stage."""

    stage: str
    value: T | None = None
    elapsed_ms: float = 0.0
    error_code: str | None = None
    retryable: bool = False

    @property
    def ok(self) -> bool:
        return self.error_code is None


@dataclass
class ExecutionContext:
    request_id: str = field(default_factory=lambda: str(uuid4()))
    trace_id: str = field(default_factory=lambda: str(uuid4()))
    run_id: str = ""
    pipeline_revision: str = ""
    model_revision: str = ""
    project_id: str = ""
    dataset_id: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)
    stage_results: dict[str, StageResult[Any]] = field(default_factory=dict)
    backend_timings_ms: dict[str, float] = field(default_factory=dict)
    backend_errors: list[dict[str, Any]] = field(default_factory=list)
    deadline_at: float | None = None
    cancelled: bool = False

    @classmethod
    def with_timeout(
        cls, timeout_ms: int | None, **context_fields
    ) -> ExecutionContext:
        deadline = None
        if timeout_ms is not None:
            if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float)):
                raise InvalidArgument("timeout_ms must be numeric")
            if not math.isfinite(float(timeout_ms)) or timeout_ms < 0:
                raise InvalidArgument("timeout_ms must not be negative")
            deadline = monotonic() + timeout_ms / 1000
        return cls(deadline_at=deadline, **context_fields)

    def cancel(self) -> None:
        self.cancelled = True

    def ensure_active(self) -> None:
        if self.cancelled:
            raise RequestCancelled("Query was cancelled")
        if self.deadline_at is not None and monotonic() >= self.deadline_at:
            raise DeadlineExceeded("Query deadline exceeded")

    def remaining_seconds(self) -> float | None:
        if self.cancelled:
            raise RequestCancelled("Query was cancelled")
        if self.deadline_at is None:
            return None
        remaining = self.deadline_at - monotonic()
        if remaining <= 0:
            raise DeadlineExceeded("Query deadline exceeded")
        return remaining

    def remaining_ms(self) -> float | None:
        remaining = self.remaining_seconds()
        return None if remaining is None else remaining * 1000

    def record_stage(
        self,
        stage: str,
        *,
        value: Any = None,
        elapsed_ms: float = 0.0,
        error: Exception | None = None,
    ) -> StageResult[Any]:
        result = StageResult(
            stage=stage,
            value=value,
            elapsed_ms=float(elapsed_ms),
            error_code=(
                getattr(error, "code", "internal_error")
                if error
                else None
            ),
            retryable=bool(getattr(error, "retryable", False)) if error else False,
        )
        self.stage_results[stage] = result
        self.timings_ms[stage] = result.elapsed_ms
        return result

    def record_backend(
        self,
        operation: str,
        *,
        elapsed_ms: float,
        error: Exception | None = None,
    ) -> None:
        self.backend_timings_ms[operation] = float(elapsed_ms)
        if error is not None:
            self.backend_errors.append(
                {
                    "operation": operation,
                    "code": getattr(error, "code", "internal_error"),
                    "retryable": bool(getattr(error, "retryable", False)),
                }
            )



@dataclass
class Candidate:
    id: int
    score: float
    source: str
    modality: str
    metadata: dict[str, Any]
    retrieval_score: float | None = None
    rerank_score: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, dict):
            raise InvalidArgument("Candidate metadata must be an object")
        try:
            self.score = float(self.score)
        except (TypeError, ValueError) as exc:
            raise InvalidArgument("Candidate score must be numeric") from exc
        if not math.isfinite(self.score):
            raise InvalidArgument("Candidate score must be finite")
        if self.retrieval_score is None:
            raw = self.metadata.get("retrieval_score", self.score)
            try:
                self.retrieval_score = float(raw)
            except (TypeError, ValueError) as exc:
                raise InvalidArgument("Candidate retrieval score must be numeric") from exc
        if not math.isfinite(float(self.retrieval_score)):
            raise InvalidArgument("Candidate retrieval score must be finite")
        if self.rerank_score is not None:
            try:
                self.rerank_score = float(self.rerank_score)
            except (TypeError, ValueError) as exc:
                raise InvalidArgument("Candidate rerank score must be numeric") from exc
            if not math.isfinite(self.rerank_score):
                raise InvalidArgument("Candidate rerank score must be finite")


@dataclass
class QueryResult:
    context: ExecutionContext
    answer: str
    model: str
    candidates: list[Candidate]
    usage: dict[str, int]
    citations: list[Candidate] = field(default_factory=list)
    hop_trace: list["HopTrace"] = field(default_factory=list)


STOP_REASONS = (
    "max_rounds",
    "converged",
    "score_saturation",
    "drift_detected",
    "evidence_sufficient",
)


@dataclass(frozen=True)
class HopTrace:
    """Observability record for one round of the multi-hop retrieval loop."""

    hop: int
    query: str
    new_unique_ids: int
    stop_reason: str | None = None
    evidence_size: int = 0
    elapsed_ms: float = 0.0
    planner_degraded: bool = False
    top_rerank_score: float | None = None
    # Candidate ids returned by this hop, in rank order, deduplicated.  Lets a
    # client answer "which hop surfaced this citation" without re-running the
    # loop; ``new_ids`` is the subset that was not already in the evidence pool.
    retrieved_ids: list[int] = field(default_factory=list)
    new_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.hop, bool) or not isinstance(self.hop, int):
            raise InvalidArgument("HopTrace hop must be an integer")
        if self.hop < 1:
            raise InvalidArgument("HopTrace hop must be positive")
        if isinstance(self.new_unique_ids, bool) or not isinstance(
            self.new_unique_ids, int
        ):
            raise InvalidArgument("HopTrace new_unique_ids must be an integer")
        if self.new_unique_ids < 0:
            raise InvalidArgument("HopTrace new_unique_ids must not be negative")
        if self.stop_reason is not None and self.stop_reason not in STOP_REASONS:
            raise InvalidArgument("Unsupported HopTrace stop_reason")
        if not isinstance(self.planner_degraded, bool):
            raise InvalidArgument("HopTrace planner_degraded must be a boolean")
        if self.top_rerank_score is not None:
            try:
                object.__setattr__(self, "top_rerank_score", float(self.top_rerank_score))
            except (TypeError, ValueError) as exc:
                raise InvalidArgument(
                    "HopTrace top_rerank_score must be numeric"
                ) from exc
            if not math.isfinite(self.top_rerank_score):
                raise InvalidArgument("HopTrace top_rerank_score must be finite")
        for name in ("retrieved_ids", "new_ids"):
            raw_ids = getattr(self, name)
            if not isinstance(raw_ids, (list, tuple)):
                raise InvalidArgument(f"HopTrace {name} must be a list")
            normalized: list[int] = []
            for value in raw_ids:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise InvalidArgument(f"HopTrace {name} entries must be integers")
                normalized.append(value)
            object.__setattr__(self, name, normalized)

    def as_dict(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "query": self.query,
            "new_unique_ids": self.new_unique_ids,
            "stop_reason": self.stop_reason,
            "evidence_size": self.evidence_size,
            "elapsed_ms": self.elapsed_ms,
            "planner_degraded": self.planner_degraded,
            "top_rerank_score": self.top_rerank_score,
            "retrieved_ids": list(self.retrieved_ids),
            "new_ids": list(self.new_ids),
        }


@dataclass
class QueryStreamEvent:
    kind: str
    context: ExecutionContext
    candidates: list[Candidate] = field(default_factory=list)
    text: str = ""


@dataclass
class RetrievalResult:
    context: ExecutionContext
    candidates: list[Candidate]
    assembled_context: str
    citations: list[Candidate] = field(default_factory=list)


@dataclass
class GenerationResult:
    answer: str
    model: str
    usage: dict[str, int]


class Embedder(Protocol):
    async def encode_queries(self, inputs: list[Any]) -> Any: ...


class Retriever(Protocol):
    async def search(
        self,
        query_embedding: Any,
        top_k: int = 10,
        filter_expr: str | None = None,
    ) -> list[dict[str, Any]]: ...


class Reranker(Protocol):
    async def rerank(
        self, query: Any, candidates: list[Candidate], top_k: int = 10
    ) -> list[Candidate]: ...


class Generator(Protocol):
    async def generate(self, *, query: str, context: str,
                       image_urls: list[str] | None = None) -> GenerationResult: ...


def candidate_from_hit(hit: dict[str, Any]) -> Candidate:
    if not isinstance(hit, dict):
        raise InvalidArgument("Retrieval hit must be an object")
    raw_metadata = hit.get("metadata")
    if raw_metadata is None:
        metadata: dict[str, Any] = {}
    elif isinstance(raw_metadata, dict):
        metadata = dict(raw_metadata)
    else:
        raise InvalidArgument("Retrieval hit metadata must be an object")
    if "score" not in hit:
        raise InvalidArgument("Retrieval hit is missing score")
    try:
        identifier = int(hit["id"])
        score = float(hit["score"])
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidArgument("Retrieval hit has invalid id or score") from exc
    if not math.isfinite(score):
        raise InvalidArgument("Retrieval hit score must be finite")
    raw_retrieval_score = hit.get(
        "retrieval_score", metadata.get("retrieval_score", score)
    )
    try:
        retrieval_score = float(raw_retrieval_score)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument("Retrieval hit score must be numeric") from exc
    if not math.isfinite(retrieval_score):
        raise InvalidArgument("Retrieval hit score must be finite")
    # Keep the metadata representation JSON-friendly when a backend returns a
    # numpy scalar or another numeric wrapper.
    metadata["retrieval_score"] = retrieval_score
    return Candidate(
        id=identifier,
        score=score,
        source=str(hit.get("source", "")),
        modality=str(hit.get("modality", "unknown")),
        metadata=metadata,
        retrieval_score=retrieval_score,
    )
