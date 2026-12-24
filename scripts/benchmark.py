#!/usr/bin/env python3
"""Run a reproducible single-model RAGBench workload.

The workload is transport-neutral: ``local`` calls the embedding/vector-store
adapters directly, while ``gateway-http`` and ``kubernetes-gateway`` exercise
the HTTP gateway. Every request, including failures, is retained in
``requests.jsonl``.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import io
import itertools
import math
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable

import httpx
import numpy as np
from loguru import logger
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from src.benchmarking import (
    BENCHMARK_MODES,
    LOAD_MODELS,
    build_manifest,
    collect_kubernetes_snapshot,
    default_run_id,
    runtime_usage,
    sha256_file,
    summarize_requests,
    utc_now,
    validate_benchmark_sizes,
    write_json,
    write_jsonl,
)
from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    EmbeddingTimeout,
    GenerationTimeout,
    InvalidArgument,
    RetrievalTimeout,
)
from src.core.contracts import candidate_from_hit
from src.core.orchestrator import assemble_context
from src.embedding.embedding_service import EmbeddingService
from src.serving.generation import DeterministicGenerationAdapter
from src.vectorstore.milvus_store import MilvusVectorStore


@dataclass(frozen=True)
class WorkItem:
    sample_position: int
    row: Any
    modality: str


class GatewayRequestError(RuntimeError):
    """HTTP failure carrying stable gateway error information."""

    def __init__(self, message: str, *, code: str = "internal_error",
                 retryable: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status_code = status_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible single-model RAGBench workload"
    )
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--eval-samples", type=int, default=20)
    parser.add_argument("--requests", dest="request_count", type=int)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--modalities", nargs="+", choices=("text", "image"),
        default=["text", "image"],
    )
    parser.add_argument("--mode", choices=BENCHMARK_MODES, default="local")
    parser.add_argument(
        "--gateway-url", "--base-url", dest="gateway_url",
        default=os.environ.get("RAG_GATEWAY_URL", "http://localhost:8000"),
    )
    parser.add_argument(
        "--endpoint", choices=("retrieval", "rag"), default="retrieval",
        help="retrieval-only or end-to-end generation endpoint",
    )
    parser.add_argument("--include-generation", action="store_true")
    parser.add_argument(
        "--generation-backend", choices=("deterministic", "gateway"),
        default="deterministic",
        help=(
            "generation backend for local RAG runs; deterministic is offline "
            "and reproducible, gateway uses the configured HTTP service"
        ),
    )
    parser.add_argument("--warmup", "--warmup-requests", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--load-model", "--load-mode", choices=LOAD_MODELS,
        default="closed-loop",
    )
    parser.add_argument("--qps", type=float)
    parser.add_argument("--slo-ms", type=float, help="End-to-end latency target including client queue wait")
    parser.add_argument("--duration-seconds", "--duration", type=float)
    parser.add_argument("--timeout-ms", type=int, default=120_000)
    parser.add_argument("--candidate-k", type=int)
    parser.add_argument("--modality-filter")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--pod-selector")
    parser.add_argument("--kubectl", default="kubectl")
    parser.add_argument("--collect-kubernetes", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--collection-name", default="omnibench_baseline")
    return parser.parse_args(argv)


def _row_value(row: Any, key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def _nested_bytes(row: Any, key: str) -> bytes:
    value = _row_value(row, key, {})
    if isinstance(value, dict):
        value = value.get("bytes", b"")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise InvalidArgument(f"Dataset field {key} does not contain bytes")


def make_document(
    row: Any,
    *,
    embedding_model: str | None = None,
    embedding_revision: str | None = None,
    pipeline_revision: str | None = None,
) -> tuple[str, dict[str, Any]]:
    index = int(_row_value(row, "index"))
    text = (
        f"[Image Caption]: {_row_value(row, 'image content')}\n"
        f"[Audio Transcript]: {_row_value(row, 'audio content')}\n"
        f"[Question]: {_row_value(row, 'question')}\n"
        f"[Options]: {_row_value(row, 'options')}\n"
        f"[Answer]: {_row_value(row, 'answer')}"
    )
    metadata = {
        "index": index,
        "task_type": _row_value(row, "task type"),
        "audio_type": _row_value(row, "audio type"),
        "question": _row_value(row, "question"),
        "answer": _row_value(row, "answer"),
        "source": f"omnibench_{index}",
        "type": "text_chunk",
    }
    if embedding_model:
        metadata["embedding_model"] = embedding_model
    if embedding_revision:
        metadata["embedding_revision"] = embedding_revision
    if pipeline_revision:
        metadata["pipeline_revision"] = pipeline_revision
    return text, metadata


def query_input(row: Any, modality: str) -> Any:
    """Decode a query supported by the embedding service."""
    if modality == "text":
        value = str(_row_value(row, "question", "")).strip()
        if not value:
            raise InvalidArgument("Dataset question must not be empty")
        return value
    if modality == "image":
        try:
            image = Image.open(
                io.BytesIO(_nested_bytes(row, "image"))
            ).convert("RGB")
            image.load()
        except InvalidArgument:
            raise
        except Exception as exc:
            raise InvalidArgument("Dataset image is invalid") from exc
        return image
    raise InvalidArgument(
        f"Unsupported modality {modality!r}; benchmark supports text and image"
    )


def load_audio_from_bytes(*args, **kwargs):
    """Retained as a compatibility shim with an explicit unsupported error."""
    raise InvalidArgument(
        "Audio benchmark queries are unsupported; use text or image"
    )


def _error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, httpx.TimeoutException):
        exc = DeadlineExceeded("Gateway request timed out")
    elif isinstance(exc, (httpx.ConnectError, httpx.NetworkError)):
        exc = BackendUnavailable(f"Gateway unavailable: {exc}")
    payload = {
        "code": getattr(exc, "code", "internal_error"),
        "message": str(exc),
        "retryable": bool(getattr(exc, "retryable", False)),
        "type": type(exc).__name__,
    }
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        if isinstance(exc, DeadlineExceeded):
            status_code = 504
        elif isinstance(exc, BackendUnavailable):
            status_code = 503
    if status_code is not None:
        payload["status_code"] = int(status_code)
    return payload


def _base_record(item: WorkItem, request_id: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "trace_id": None,
        "sample_position": item.sample_position,
        "target_index": int(_row_value(item.row, "index")),
        "modality": item.modality,
        "success": False,
        "hit": False,
        "latency_ms": 0.0,
        "timings_ms": {},
        "backend_timings_ms": {},
        "backend_errors": [],
        "retrieved_indices": [],
        "error": None,
        "error_code": None,
        "retryable": False,
        "status_code": None,
    }


def _record_error(record: dict[str, Any], exc: Exception) -> None:
    """Store both the rich error payload and stable top-level fields."""
    payload = _error_payload(exc)
    record["error"] = payload
    record["error_code"] = payload.get("code")
    record["retryable"] = bool(payload.get("retryable", False))
    if payload.get("status_code") is not None:
        record["status_code"] = int(payload["status_code"])


def _indices_from_hits(hits: Iterable[Any]) -> list[int]:
    indices: list[int] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        metadata = hit.get("metadata", {})
        value = metadata.get("index") if isinstance(metadata, dict) else None
        if value is None:
            value = hit.get("index")
        try:
            indices.append(int(value))
        except (TypeError, ValueError):
            continue
    return indices


def _finish_record(record: dict[str, Any], *, started: float,
                   timings_ms: dict[str, float],
                   retrieved_indices: list[int]) -> dict[str, Any]:
    record["timings_ms"] = dict(timings_ms)
    record["retrieved_indices"] = retrieved_indices
    record["hit"] = record["target_index"] in retrieved_indices
    record["latency_ms"] = (time.perf_counter() - started) * 1000
    record["success"] = True
    return record


def run_local_query(*, embedding_service: EmbeddingService,
                    vector_store: MilvusVectorStore, item: WorkItem,
                    request_id: str, top_k: int,
                    timeout_ms: int | None = None,
                    generation_adapter: Any | None = None,
                    context_max_chars: int = 12_000) -> dict[str, Any]:
    record = _base_record(item, request_id)
    started = time.perf_counter()
    deadline = (time.monotonic() + timeout_ms / 1000
                if timeout_ms is not None else None)
    timings: dict[str, float] = {}
    try:
        value = query_input(item.row, item.modality)
        stage_started = time.perf_counter()
        try:
            vectors = embedding_service.encode_queries([value])
        finally:
            # Failed requests remain in requests.jsonl with complete stage
            # timing, so backend failures can be diagnosed from one record.
            timings["embedding"] = (time.perf_counter() - stage_started) * 1000
        if deadline is not None and time.monotonic() >= deadline:
            raise EmbeddingTimeout()
        if vectors is None or len(vectors) == 0:
            raise InvalidArgument("Embedding service returned no vectors")
        stage_started = time.perf_counter()
        try:
            hits = vector_store.search(vectors[0], top_k=top_k)
        finally:
            timings["retrieval"] = (time.perf_counter() - stage_started) * 1000
        if deadline is not None and time.monotonic() >= deadline:
            raise RetrievalTimeout()
        retrieved_indices = _indices_from_hits(hits or [])
        # Preserve retrieval output even when a later generation stage fails.
        record["retrieved_indices"] = retrieved_indices
        if generation_adapter is not None:
            candidates = [candidate_from_hit(hit) for hit in (hits or [])]
            assembled_context = assemble_context(
                candidates, max_chars=context_max_chars
            )
            generation_query = value if isinstance(value, str) else (
                f"[{item.modality} query]"
            )

            async def invoke_generation():
                result = generation_adapter.generate(
                    query=generation_query,
                    context=assembled_context,
                )
                if inspect.isawaitable(result):
                    return await result
                return result

            generation_started = time.perf_counter()
            try:
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise GenerationTimeout()
                generation_result = asyncio.run(
                    invoke_generation()
                    if remaining is None
                    else asyncio.wait_for(invoke_generation(), timeout=remaining)
                )
                timings["generation"] = (
                    time.perf_counter() - generation_started
                ) * 1000
                record["backend_timings_ms"]["generation.local"] = timings[
                    "generation"
                ]
                answer = getattr(generation_result, "answer", None)
                if not isinstance(answer, str):
                    raise InvalidArgument(
                        "Generation backend returned an invalid answer"
                    )
                usage = getattr(generation_result, "usage", {})
                if not isinstance(usage, dict):
                    raise InvalidArgument(
                        "Generation backend returned invalid usage metadata"
                    )
                record["answer"] = answer
                record["model"] = str(
                    getattr(generation_result, "model", "deterministic")
                )
                record["usage"] = usage
            except asyncio.TimeoutError as exc:
                error = GenerationTimeout()
                timings["generation"] = (
                    time.perf_counter() - generation_started
                ) * 1000
                record["backend_timings_ms"]["generation.local"] = timings[
                    "generation"
                ]
                record["backend_errors"].append(
                    {
                        "operation": "generation.local",
                        "code": error.code,
                        "retryable": error.retryable,
                    }
                )
                raise error from exc
            except Exception as exc:
                timings["generation"] = (
                    time.perf_counter() - generation_started
                ) * 1000
                record["backend_timings_ms"]["generation.local"] = timings[
                    "generation"
                ]
                record["backend_errors"].append(
                    {
                        "operation": "generation.local",
                        "code": getattr(exc, "code", "internal_error"),
                        "retryable": bool(getattr(exc, "retryable", False)),
                    }
                )
                raise
        timings["total"] = (time.perf_counter() - started) * 1000
        return _finish_record(
            record, started=started, timings_ms=timings,
            retrieved_indices=retrieved_indices,
        )
    except Exception as exc:
        record["latency_ms"] = (time.perf_counter() - started) * 1000
        timings.setdefault("total", record["latency_ms"])
        record["timings_ms"] = timings
        _record_error(record, exc)
        return record


def run_query(*, embedding_service: EmbeddingService,
              vector_store: MilvusVectorStore, row: Any,
              sample_position: int, modality: str, top_k: int,
              timeout_ms: int | None = None) -> dict[str, Any]:
    """Backward-compatible wrapper for the former serial benchmark helper."""
    item = WorkItem(sample_position, row, modality)
    return run_local_query(
        embedding_service=embedding_service,
        vector_store=vector_store,
        item=item,
        request_id=f"{sample_position}-{int(_row_value(row, 'index'))}-{modality}",
        top_k=top_k,
        timeout_ms=timeout_ms,
    )


def _gateway_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    prefix = base if base.endswith("/api/v1") else f"{base}/api/v1"
    return f"{prefix}/{'queries' if endpoint == 'rag' else 'query'}"


def run_gateway_query(*, base_url: str, endpoint: str, item: WorkItem,
                      request_id: str, top_k: int,
                      timeout_ms: int | None = None,
                      candidate_k: int | None = None,
                      modality_filter: str | None = None) -> dict[str, Any]:
    record = _base_record(item, request_id)
    started = time.perf_counter()
    timings: dict[str, float] = {}
    timeout_seconds = None if timeout_ms is None else timeout_ms / 1000
    url = _gateway_url(base_url, endpoint)
    params: dict[str, Any] = {"top_k": top_k}
    if timeout_ms is not None:
        params["timeout_ms"] = timeout_ms
    if candidate_k is not None:
        params["candidate_k"] = candidate_k
    if modality_filter is not None:
        params["modality_filter"] = modality_filter
    try:
        # trust_env=False bypasses the host's system proxy, which otherwise
        # intercepts the private-network gateway URL and returns 503s.
        with httpx.Client(timeout=timeout_seconds, trust_env=False) as client:
            if item.modality == "image":
                image_bytes = _nested_bytes(item.row, "image")
                if endpoint == "retrieval":
                    response = client.post(
                        f"{url}/image", params=params,
                        headers={"X-Request-ID": request_id},
                        files={"image": ("query.png", image_bytes, "image/png")},
                    )
                else:
                    # The unified JSON endpoint currently accepts text only;
                    # retain an explicit, useful failure in the record.
                    raise InvalidArgument(
                        "The /queries generation endpoint does not accept image input"
                    )
            else:
                payload: dict[str, Any] = {
                    "query": query_input(item.row, "text")
                }
                payload.update(params)
                response = client.post(
                    f"{url}/text" if endpoint == "retrieval" else url,
                    json=payload,
                    headers={"X-Request-ID": request_id},
                )
        timings["gateway_http"] = (time.perf_counter() - started) * 1000
        try:
            body = response.json()
        except ValueError as exc:
            raise GatewayRequestError(
                "Gateway returned a non-JSON response", code="invalid_response",
                status_code=response.status_code,
            ) from exc
        if isinstance(body, dict):
            # Error responses use the same telemetry fields as successful
            # responses.  Parse them before status handling so a failed
            # request still contributes stage timing to the result bundle.
            detail = body.get("detail")
            detail = detail if isinstance(detail, dict) else {}
            response_timings = body.get("timings_ms")
            if not isinstance(response_timings, dict):
                response_timings = detail.get("timings_ms")
            if isinstance(response_timings, dict):
                timings.update({
                    str(name): float(value)
                    for name, value in response_timings.items()
                    if isinstance(value, (int, float))
                })
            backend_timings = body.get("backend_timings_ms")
            if not isinstance(backend_timings, dict):
                backend_timings = detail.get("backend_timings_ms")
            if isinstance(backend_timings, dict):
                record["backend_timings_ms"] = {
                    str(name): float(value)
                    for name, value in backend_timings.items()
                    if isinstance(value, (int, float))
                }
            backend_errors = body.get("backend_errors")
            if not isinstance(backend_errors, list):
                backend_errors = detail.get("backend_errors")
            if isinstance(backend_errors, list):
                record["backend_errors"] = [
                    value for value in backend_errors if isinstance(value, dict)
                ]
            record["request_id"] = str(
                body.get("request_id")
                or response.headers.get("X-Request-ID")
                or request_id
            )
            record["trace_id"] = body.get("trace_id")
        if response.status_code >= 400:
            detail = body.get("detail", {}) if isinstance(body, dict) else {}
            if not isinstance(detail, dict):
                detail = {"message": str(detail)}
            raise GatewayRequestError(
                str(detail.get("message", f"HTTP {response.status_code}")),
                code=str(detail.get("code", "http_error")),
                retryable=bool(detail.get("retryable", False)),
                status_code=response.status_code,
            )
        if not isinstance(body, dict):
            raise GatewayRequestError("Gateway response must be an object",
                                      code="invalid_response")
        candidates = body.get("results")
        if candidates is None:
            # Unified RAG responses expose the broader retrieval pool in
            # ``candidates`` and the final ranked output in ``citations``.
            # Retrieval metrics must follow the public top-k ranking.
            candidates = body.get("citations")
        if candidates is None:
            candidates = body.get("candidates", [])
        if not isinstance(candidates, list):
            raise GatewayRequestError("Gateway response has invalid candidates",
                                      code="invalid_response")
        if "answer" in body:
            record["answer"] = body.get("answer")
        if "model" in body:
            record["model"] = body.get("model")
        return _finish_record(
            record, started=started, timings_ms=timings,
            retrieved_indices=_indices_from_hits(candidates),
        )
    except Exception as exc:
        record["latency_ms"] = (time.perf_counter() - started) * 1000
        timings.setdefault("gateway_http", record["latency_ms"])
        record["timings_ms"] = timings
        _record_error(record, exc)
        return record


def _work_items(selected: Any, eval_samples: int,
                modalities: list[str]) -> list[WorkItem]:
    return [WorkItem(position, selected.iloc[position], modality)
            for position in range(eval_samples) for modality in modalities]


def _invoke(execute: Callable[[WorkItem, str], dict[str, Any]], item: WorkItem,
            sequence: int, run_id: str, scheduled_at: float) -> dict[str, Any]:
    request_id = f"{run_id}-{sequence:08d}-{item.sample_position}-{item.modality}"
    started = time.perf_counter()
    try:
        record = execute(item, request_id)
    except Exception as exc:
        record = _base_record(item, request_id)
        record["latency_ms"] = (time.perf_counter() - started) * 1000
        _record_error(record, exc)
    finished = time.perf_counter()
    record["finished_at"] = finished
    record["request_latency_ms"] = (finished - started) * 1000
    record["end_to_end_latency_ms"] = (finished - scheduled_at) * 1000
    record["sequence"] = sequence
    record["scheduled_at"] = scheduled_at
    record["started_at"] = started
    record["queue_wait_ms"] = max(0.0, (started - scheduled_at) * 1000)
    return record


def run_load(items: list[WorkItem], execute: Callable[[WorkItem, str], dict[str, Any]],
             *, run_id: str, concurrency: int, warmup: int = 0,
             request_count: int | None = None, load_model: str = "closed-loop",
             qps: float | None = None, duration_seconds: float | None = None
             ) -> tuple[list[dict[str, Any]], float, int]:
    """Run finite or duration-bounded closed/open-loop workloads."""
    if load_model not in LOAD_MODELS:
        raise ValueError(f"Unsupported load model: {load_model}")
    if (
        isinstance(concurrency, bool)
        or not isinstance(concurrency, int)
        or concurrency < 1
    ):
        raise ValueError("concurrency must be at least 1")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must not be negative")
    if load_model == "open-loop" and qps is None:
        raise ValueError("qps is required for open-loop workloads")
    if qps is not None and (
        isinstance(qps, bool)
        or not isinstance(qps, (int, float))
        or not math.isfinite(float(qps))
        or qps <= 0
    ):
        raise ValueError("qps must be positive")
    if duration_seconds is not None and (
        isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(float(duration_seconds))
        or duration_seconds <= 0
    ):
        raise ValueError("duration_seconds must be positive")
    if request_count is not None and (
        isinstance(request_count, bool)
        or not isinstance(request_count, int)
        or request_count < 1
    ):
        raise ValueError("request_count must be at least 1")
    if not items:
        return [], 0.0, 0
    cycle = itertools.cycle(items)
    for index in range(warmup):
        try:
            execute(next(cycle), f"{run_id}-warmup-{index:06d}")
        except Exception as exc:
            logger.warning("Warmup request {} failed: {}", index, exc)
    start = time.perf_counter()
    futures: list[Future[dict[str, Any]]] = []
    sequence = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        if duration_seconds is not None and load_model == "closed-loop":
            end = start + duration_seconds
            lock = Lock()

            def worker_loop() -> list[dict[str, Any]]:
                nonlocal sequence
                local: list[dict[str, Any]] = []
                while time.perf_counter() < end:
                    with lock:
                        seq = sequence
                        sequence += 1
                    item = items[seq % len(items)]
                    now = time.perf_counter()
                    local.append(_invoke(execute, item, seq, run_id, now))
                return local

            loops = [pool.submit(worker_loop) for _ in range(concurrency)]
            records = [record for future in as_completed(loops)
                       for record in future.result()]
            return sorted(records, key=lambda value: value["sequence"]), (
                time.perf_counter() - start), warmup
        if duration_seconds is not None:
            end = start + duration_seconds
            interval = 1.0 / qps if qps else 0.0
            next_due = start
            while True:
                now = time.perf_counter()
                if now >= end or next_due >= end:
                    break
                if now < next_due:
                    time.sleep(next_due - now)
                if time.perf_counter() >= end:
                    break
                item = items[sequence % len(items)]
                futures.append(pool.submit(_invoke, execute, item, sequence,
                                            run_id, next_due))
                sequence += 1
                next_due = next_due + interval if interval else time.perf_counter()
        else:
            count = request_count if request_count is not None else len(items)
            if load_model == "closed-loop":
                lock = Lock()

                def finite_worker() -> list[dict[str, Any]]:
                    nonlocal sequence
                    local: list[dict[str, Any]] = []
                    while True:
                        with lock:
                            if sequence >= count:
                                break
                            seq = sequence
                            sequence += 1
                        item = items[seq % len(items)]
                        now = time.perf_counter()
                        local.append(_invoke(execute, item, seq, run_id, now))
                    return local

                loops = [pool.submit(finite_worker) for _ in range(concurrency)]
                records = [record for future in as_completed(loops)
                           for record in future.result()]
                return sorted(records, key=lambda value: value["sequence"]), (
                    time.perf_counter() - start
                ), warmup
            interval = 1.0 / qps if load_model == "open-loop" and qps else 0.0
            next_due = start
            for sequence in range(count):
                if interval:
                    now = time.perf_counter()
                    if now < next_due:
                        time.sleep(next_due - now)
                item = items[sequence % len(items)]
                futures.append(pool.submit(_invoke, execute, item, sequence,
                                            run_id, next_due if interval else time.perf_counter()))
                if interval:
                    next_due += interval
        records = [future.result() for future in as_completed(futures)]
    return sorted(records, key=lambda value: value["sequence"]), (
        time.perf_counter() - start), warmup


def _load_dataset(dataset_path: Path, samples: int, eval_samples: int, seed: int):
    import pandas as pd

    dataset_file = dataset_path / "data" / "train-00000-of-00003.parquet"
    if not dataset_file.is_file():
        raise FileNotFoundError(f"OmniBench parquet file not found: {dataset_file}")
    dataframe = pd.read_parquet(dataset_file)
    if samples > len(dataframe):
        raise ValueError(f"--samples={samples} exceeds dataset size {len(dataframe)}")
    rng = np.random.default_rng(seed)
    selected_positions = rng.choice(len(dataframe), size=samples, replace=False).tolist()
    selected = dataframe.iloc[selected_positions].reset_index(drop=True)
    return dataset_file, selected_positions, selected, min(eval_samples, samples)


def _run_local_setup(settings: Settings, collection_name: str):
    settings.collection_name = collection_name
    started = time.perf_counter()
    embedding_service = EmbeddingService(
        settings.model_path, settings.device,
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
    kwargs = {
        "token": settings.vector_store_token,
        "db_name": settings.vector_store_db_name,
        "secure": settings.vector_store_secure,
        "timeout": settings.vector_store_timeout_seconds,
        "embedding_model": getattr(embedding_service, "model_name", None),
        "embedding_revision": getattr(embedding_service, "revision", "") or settings.model_revision,
        "pipeline_revision": settings.pipeline_revision,
    }
    vector_store = MilvusVectorStore(settings.vector_store_uri,
                                      settings.collection_name,
                                      settings.embedding_dim, **kwargs)
    vector_store.drop_collection()
    vector_store = MilvusVectorStore(settings.vector_store_uri,
                                      settings.collection_name,
                                      settings.embedding_dim, **kwargs)
    return embedding_service, vector_store, started


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.include_generation:
        args.endpoint = "rag"
    validate_benchmark_sizes(
        args.samples, args.eval_samples, args.top_k,
        candidate_k=args.candidate_k,
        concurrency=args.concurrency, warmup=args.warmup,
        request_count=args.request_count, load_model=args.load_model,
        duration_seconds=args.duration_seconds, qps=args.qps,
    )
    if not 1 <= args.timeout_ms <= 120_000:
        raise ValueError("--timeout-ms must be between 1 and 120000")
    if (
        args.mode == "local"
        and args.endpoint == "rag"
        and args.generation_backend != "deterministic"
    ):
        raise ValueError(
            "local RAG benchmarks require the deterministic generation backend"
        )

    if args.slo_ms is not None and (not math.isfinite(args.slo_ms) or args.slo_ms <= 0):
        raise ValueError("--slo-ms must be finite and positive")

    run_id = args.run_id or default_run_id()
    output_dir = args.output or PROJECT_ROOT / "results" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    logger.add(output_dir / "run.log", encoding="utf-8")
    started_at = utc_now()
    dataset_file, selected_positions, selected, eval_limit = _load_dataset(
        args.dataset_path, args.samples, args.eval_samples, args.seed
    )
    items = _work_items(selected, eval_limit, list(args.modalities))
    usage_before = runtime_usage()
    cluster_before = None
    if args.mode == "kubernetes-gateway" or args.collect_kubernetes:
        cluster_before = collect_kubernetes_snapshot(
            namespace=args.namespace, selector=args.pod_selector, kubectl=args.kubectl
        )
    settings = Settings()
    embedding_service = None
    vector_store = None
    generation_adapter = None
    startup_seconds = 0.0
    if args.mode == "local":
        embedding_service, vector_store, startup_started = _run_local_setup(
            settings, args.collection_name
        )
        documents: list[str] = []
        metadata: list[dict[str, Any]] = []
        embedding_model = getattr(embedding_service, "model_name", None)
        embedding_revision = (
            getattr(embedding_service, "revision", "") or settings.model_revision
        )
        for _, row in selected.iterrows():
            document, item_metadata = make_document(
                row,
                embedding_model=embedding_model,
                embedding_revision=embedding_revision,
                pipeline_revision=settings.pipeline_revision,
            )
            documents.append(document)
            metadata.append(item_metadata)
        embeddings = embedding_service.encode_documents(
            documents, batch_size=settings.batch_size
        )
        vector_store.insert(embeddings, metadata)
        if args.endpoint == "rag":
            generation_adapter = DeterministicGenerationAdapter()
        startup_seconds = time.perf_counter() - startup_started

        def execute(item: WorkItem, request_id: str) -> dict[str, Any]:
            return run_local_query(
                embedding_service=embedding_service, vector_store=vector_store,
                item=item, request_id=request_id, top_k=args.top_k,
                timeout_ms=args.timeout_ms,
                generation_adapter=generation_adapter,
                context_max_chars=settings.context_max_chars,
            )
    else:
        def execute(item: WorkItem, request_id: str) -> dict[str, Any]:
            return run_gateway_query(
                base_url=args.gateway_url, endpoint=args.endpoint, item=item,
                request_id=request_id, top_k=args.top_k,
                timeout_ms=args.timeout_ms, candidate_k=args.candidate_k,
                modality_filter=args.modality_filter,
            )
    records, online_seconds, warmup_count = run_load(
        items, execute, run_id=run_id, concurrency=args.concurrency,
        warmup=args.warmup, request_count=args.request_count,
        load_model=args.load_model, qps=args.qps,
        duration_seconds=args.duration_seconds,
    )
    usage_after = runtime_usage()
    cluster_after = None
    if args.mode == "kubernetes-gateway" or args.collect_kubernetes:
        cluster_after = collect_kubernetes_snapshot(
            namespace=args.namespace, selector=args.pod_selector, kubectl=args.kubectl
        )
    revision_file = Path(settings.model_path) / ".ragbench-model-revision"
    revision = settings.model_revision
    if revision_file.is_file():
        marker_lines = revision_file.read_text(encoding="utf-8").splitlines()
        if len(marker_lines) > 1:
            revision = marker_lines[1].strip()
    manifest = build_manifest(
        project_root=PROJECT_ROOT, run_id=run_id, started_at=started_at,
        dataset_path=dataset_file, dataset_checksum=sha256_file(dataset_file),
        selected_positions=selected_positions,
        parameters={
            "mode": args.mode, "endpoint": args.endpoint,
            "samples": args.samples, "eval_samples": args.eval_samples,
            "requests": args.request_count, "warmup": warmup_count,
            "concurrency": args.concurrency, "load_model": args.load_model,
            "qps": args.qps, "duration_seconds": args.duration_seconds,
            "timeout_ms": args.timeout_ms, "top_k": args.top_k,
            "candidate_k": args.candidate_k, "seed": args.seed, "slo_ms": args.slo_ms,
            "modalities": list(args.modalities),
            "generation_backend": (
                "deterministic"
                if args.mode == "local" and args.endpoint == "rag"
                else ("gateway" if args.endpoint == "rag" else None)
            ),
            "collection_name": args.collection_name,
            "gateway_url": args.gateway_url if args.mode != "local" else None,
            "batch_size": settings.batch_size,
        },
        model={
            "path": str(Path(settings.model_path).resolve()),
            "revision": revision or None,
            "device": getattr(embedding_service, "device", settings.device),
            "embedding_dim": getattr(embedding_service, "embedding_dim", settings.embedding_dim),
        },
    )
    manifest["image_digest"] = os.environ.get("RAG_IMAGE_DIGEST")
    manifest["pipeline_revision"] = settings.pipeline_revision
    if cluster_before is not None:
        manifest["kubernetes"] = {"before": cluster_before, "after": cluster_after}
    summary = summarize_requests(
        records, eval_samples=eval_limit, top_k=args.top_k,
        online_seconds=online_seconds, startup_seconds=startup_seconds,
        usage_before=usage_before, usage_after=usage_after,
        load_model=args.load_model, concurrency=args.concurrency,
        qps=args.qps, duration_seconds=args.duration_seconds, slo_ms=args.slo_ms,
    )
    summary.update({
        "run_id": run_id, "started_at": started_at, "finished_at": utc_now(),
        "warmup_requests": warmup_count, "mode": args.mode,
        "endpoint": args.endpoint,
    })
    write_json(output_dir / "manifest.json", manifest)
    write_jsonl(output_dir / "requests.jsonl", records)
    write_json(output_dir / "summary.json", summary)
    logger.info("Benchmark result bundle written to {}", output_dir)


if __name__ == "__main__":
    main()
