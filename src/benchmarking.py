"""Utilities for reproducible benchmark result bundles."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


RESULT_SCHEMA_VERSION = "ragbench-result/v1alpha3"
MANIFEST_SCHEMA_VERSION = "ragbench-manifest/v1alpha2"

BENCHMARK_MODES = ("local", "gateway-http", "kubernetes-gateway")
LOAD_MODELS = ("closed-loop", "open-loop")


def utc_now() -> str:
    """Return the current UTC timestamp in an ISO-8601 representation."""
    return datetime.now(timezone.utc).isoformat()


def default_run_id() -> str:
    """Create a filesystem-safe run identifier."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(project_root: Path) -> str | None:
    """Return the current Git commit, or ``None`` outside a Git checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def dependency_versions(names: Iterable[str]) -> dict[str, str | None]:
    """Collect installed distribution versions without importing packages."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def runtime_usage() -> dict[str, float]:
    """Return process CPU time and peak resident memory."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss_bytes = float(usage.ru_maxrss)
    if sys.platform != "darwin":
        max_rss_bytes *= 1024
    return {
        "process_cpu_seconds": usage.ru_utime + usage.ru_stime,
        "peak_rss_bytes": max_rss_bytes,
    }


def validate_benchmark_sizes(
    samples: int,
    eval_samples: int,
    top_k: int,
    *,
    candidate_k: int | None = None,
    concurrency: int = 1,
    warmup: int = 0,
    request_count: int | None = None,
    load_model: str = "closed-loop",
    duration_seconds: float | None = None,
    qps: float | None = None,
) -> None:
    """Reject invalid benchmark sizes before expensive initialization."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("--samples must be at least 1")
    if (
        isinstance(eval_samples, bool)
        or not isinstance(eval_samples, int)
        or eval_samples < 1
    ):
        raise ValueError("--eval-samples must be at least 1")
    if eval_samples > samples:
        raise ValueError("--eval-samples cannot exceed --samples")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("--top-k must be at least 1")
    if top_k > 100:
        raise ValueError("--top-k must not exceed 100")
    if candidate_k is not None:
        if (
            isinstance(candidate_k, bool)
            or not isinstance(candidate_k, int)
            or candidate_k < 1
        ):
            raise ValueError("--candidate-k must be at least 1")
        if candidate_k < top_k:
            raise ValueError("--candidate-k must be greater than or equal to --top-k")
        if candidate_k > 100:
            raise ValueError("--candidate-k must not exceed 100")
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("--warmup must not be negative")
    if request_count is not None:
        if (
            isinstance(request_count, bool)
            or not isinstance(request_count, int)
            or request_count < 1
        ):
            raise ValueError("--requests must be at least 1")
    if load_model not in LOAD_MODELS:
        raise ValueError(f"unsupported load model: {load_model}")
    if duration_seconds is not None and (
        isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(float(duration_seconds))
        or duration_seconds <= 0
    ):
        raise ValueError("--duration-seconds must be positive")
    if qps is not None and (
        isinstance(qps, bool)
        or not isinstance(qps, (int, float))
        or not math.isfinite(float(qps))
        or qps <= 0
    ):
        raise ValueError("--qps must be positive")
    if load_model == "open-loop" and qps is None:
        raise ValueError("--qps is required for open-loop workloads")


def reciprocal_rank(retrieved_indices: Iterable[Any], target_index: Any) -> float:
    """Return reciprocal rank for one relevant target, or zero when absent."""
    for rank, value in enumerate(retrieved_indices, start=1):
        if str(value) == str(target_index):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_indices: Iterable[Any], target_index: Any) -> float:
    """Compute NDCG@K for the single known relevant target."""
    rank = reciprocal_rank(retrieved_indices, target_index)
    if rank == 0.0:
        return 0.0
    # With one relevant item IDCG is always 1.0.  ``rank`` is 1 / position.
    position = int(round(1.0 / rank))
    return float(1.0 / np.log2(position + 1))


def retrieval_metrics(
    records: Iterable[dict[str, Any]], *, top_k: int
) -> dict[str, float | int]:
    """Calculate Recall, MRR and NDCG from complete request records."""
    materialized = list(records)
    if not materialized:
        return {
            f"recall_at_{top_k}": 0.0,
            f"mrr_at_{top_k}": 0.0,
            f"ndcg_at_{top_k}": 0.0,
            "evaluated": 0,
        }
    hits = []
    reciprocal_ranks = []
    ndcgs = []
    for record in materialized:
        retrieved = list(record.get("retrieved_indices") or [])[:top_k]
        target = record.get("target_index")
        # Older result bundles only carried the boolean ``hit`` field.  Keep
        # those bundles readable while using ranked metrics for new records.
        rank = (
            reciprocal_rank(retrieved, target)
            if target is not None and retrieved
            else (1.0 if record.get("hit") else 0.0)
        )
        hits.append(1.0 if rank else 0.0)
        reciprocal_ranks.append(rank)
        ndcgs.append(
            ndcg_at_k(retrieved, target)
            if target is not None and retrieved
            else (1.0 if record.get("hit") else 0.0)
        )
    return {
        f"recall_at_{top_k}": float(np.mean(hits)),
        f"mrr_at_{top_k}": float(np.mean(reciprocal_ranks)),
        f"ndcg_at_{top_k}": float(np.mean(ndcgs)),
        "evaluated": len(materialized),
    }


def latency_summary(values_ms: list[float]) -> dict[str, float | None]:
    """Summarize latency samples."""
    if not values_ms:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None}
    return {
        "p50_ms": float(np.percentile(values_ms, 50)),
        "p95_ms": float(np.percentile(values_ms, 95)),
        "p99_ms": float(np.percentile(values_ms, 99)),
    }


def performance_summary(
    records: list[dict[str, Any]], *, measurement_seconds: float,
    slo_ms: float | None = None,
) -> dict[str, Any]:
    """Common task metrics; legacy rows without queue timing stay unmeasured."""
    if not math.isfinite(measurement_seconds) or measurement_seconds < 0:
        raise ValueError("measurement_seconds must be finite and non-negative")
    if slo_ms is not None and (not math.isfinite(slo_ms) or slo_ms <= 0):
        raise ValueError("slo_ms must be finite and positive")

    def success(row: dict) -> bool:
        return bool(row["success"]) if "success" in row else not bool(row.get("error"))

    def timed_out(row: dict) -> bool:
        error = row.get("error")
        detail = error if isinstance(error, dict) else {}
        code = str(row.get("error_code") or detail.get("code") or "").lower()
        return bool(row.get("timed_out")) or (
            row.get("status_code") in {408, 504} or detail.get("status_code") in {408, 504}
            or code == "deadline_exceeded" or "timeout" in code
        )

    total = len(records)
    successes = sum(success(row) for row in records)

    def distribution(field: str) -> dict:
        values = [float(row[field]) for row in records if row.get(field) is not None]
        return {"requests": len(values), **latency_summary(values)}

    eligible = [row for row in records if row.get("end_to_end_latency_ms") is not None]
    compliant = sum(success(row) and row["end_to_end_latency_ms"] <= slo_ms
                    for row in eligible) if slo_ms is not None else None
    # Never imply unknown legacy latencies were SLO-compliant.
    complete_slo = slo_ms is not None and len(eligible) == total
    return {
        "performance_schema_version": "ragbench-performance/v1",
        "measurement_seconds": measurement_seconds,
        "successful_tasks": successes,
        "failed_tasks": total - successes,
        "success_rate": successes / total if total else 0.0,
        "error_rate": (total - successes) / total if total else 0.0,
        "timeout_rate": sum(timed_out(row) for row in records) / total if total else 0.0,
        "successful_tasks_per_second": successes / measurement_seconds if measurement_seconds else 0.0,
        "attempted_tasks_per_second": total / measurement_seconds if measurement_seconds else 0.0,
        "request_latency_ms": distribution("request_latency_ms"),
        "client_queue_wait_ms": distribution("queue_wait_ms"),
        "end_to_end_latency_ms": distribution("end_to_end_latency_ms"),
        "slo_ms": slo_ms,
        "slo_evaluated_tasks": len(eligible) if slo_ms is not None else 0,
        "slo_compliant_tasks": compliant if complete_slo else None,
        "slo_compliance_rate": (compliant / total if total else 0.0) if complete_slo else None,
        "slo_goodput_tasks_per_second": (
            compliant / measurement_seconds if measurement_seconds else 0.0
        ) if complete_slo else None,
    }


def summarize_requests(
    records: list[dict[str, Any]],
    *,
    eval_samples: int,
    top_k: int,
    online_seconds: float,
    startup_seconds: float,
    usage_before: dict[str, float],
    usage_after: dict[str, float],
    load_model: str | None = None,
    concurrency: int | None = None,
    qps: float | None = None,
    duration_seconds: float | None = None,
    slo_ms: float | None = None,
) -> dict[str, Any]:
    """Build the stable summary document from raw request records."""
    total = len(records)
    successes = sum(bool(record.get("success")) for record in records)
    modalities = sorted(
        {str(record.get("modality", "unknown")) for record in records}
    )
    per_modality: dict[str, dict[str, Any]] = {}

    for modality in modalities:
        selected = [record for record in records if record.get("modality") == modality]
        modality_successes = sum(bool(record.get("success")) for record in selected)
        latencies = [
            float(record.get("latency_ms", 0.0)) for record in selected
        ]
        per_modality[modality] = {
            "requests": len(selected),
            "successful_requests": modality_successes,
            "success_rate": modality_successes / len(selected) if selected else 0.0,
            **latency_summary(latencies),
            **retrieval_metrics(selected, top_k=top_k),
        }

    latencies = [float(record.get("latency_ms", 0.0)) for record in records]
    def error_code(record: dict[str, Any]) -> str:
        error = record.get("error")
        if isinstance(error, dict):
            return str(error.get("code") or record.get("error_code") or "internal_error")
        return str(record.get("error_code") or "internal_error")

    error_codes = Counter(
        error_code(record) for record in records if not record.get("success")
    )
    timeout_count = sum(
        1
        for record in records
        if (
            (
                error_code(record)
                .lower()
                in {"deadline_exceeded"}
                or error_code(record)
                .lower()
                .endswith("timeout")
            )
            or record.get("status_code") == 504
            or (
                isinstance(record.get("error"), dict)
                and record["error"].get("status_code") == 504
            )
        )
    )
    stage_values: dict[str, list[float]] = {}
    backend_stage_values: dict[str, list[float]] = {}
    for record in records:
        for stage, elapsed in (record.get("timings_ms") or {}).items():
            try:
                stage_values.setdefault(str(stage), []).append(float(elapsed))
            except (TypeError, ValueError):
                continue
        for stage, elapsed in (record.get("backend_timings_ms") or {}).items():
            try:
                backend_stage_values.setdefault(str(stage), []).append(float(elapsed))
            except (TypeError, ValueError):
                continue
    stage_summary = {
        stage: {
            "requests": len(values),
            **latency_summary(values),
            "total_ms": float(sum(values)),
        }
        for stage, values in sorted(stage_values.items())
    }
    backend_stage_summary = {
        stage: {
            "requests": len(values),
            **latency_summary(values),
            "total_ms": float(sum(values)),
        }
        for stage, values in sorted(backend_stage_values.items())
    }
    summary = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "requests": total,
        "successful_requests": successes,
        "failed_requests": total - successes,
        "success_rate": successes / total if total else 0.0,
        "error_rate": (total - successes) / total if total else 0.0,
        "timeout_rate": timeout_count / total if total else 0.0,
        "error_codes": dict(sorted(error_codes.items())),
        "throughput_requests_per_second": (
            total / online_seconds if online_seconds > 0 else 0.0
        ),
        "online_seconds": online_seconds,
        "startup_seconds": startup_seconds,
        **latency_summary(latencies),
        "resource_usage": {
            "process_cpu_seconds": (
                usage_after["process_cpu_seconds"]
                - usage_before["process_cpu_seconds"]
            ),
            "peak_rss_bytes": usage_after["peak_rss_bytes"],
        },
        "modalities": per_modality,
        "retrieval_metrics": retrieval_metrics(records, top_k=top_k),
        "stage_timings_ms": stage_summary,
        "backend_stage_timings_ms": backend_stage_summary,
    }
    if load_model is not None:
        summary["load_model"] = load_model
    if concurrency is not None:
        summary["concurrency"] = concurrency
    if qps is not None:
        summary["qps"] = qps
    if duration_seconds is not None:
        summary["duration_seconds"] = duration_seconds
    summary.update(performance_summary(
        records, measurement_seconds=online_seconds, slo_ms=slo_ms,
    ))
    return summary


def collect_kubernetes_snapshot(
    *,
    namespace: str = "default",
    selector: str | None = None,
    kubectl: str = "kubectl",
) -> dict[str, Any]:
    """Collect best-effort pod/resource/HPA state for a benchmark manifest.

    Cluster access is intentionally optional.  A missing kubeconfig or
    ``kubectl`` binary is represented in the returned object and never turns a
    completed benchmark into a failed run.
    """

    def run_json(args: list[str]) -> tuple[Any | None, str | None]:
        try:
            result = subprocess.run(
                [kubectl, *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, str(exc)
        if result.returncode != 0:
            return None, (result.stderr or result.stdout or "command failed").strip()
        try:
            return json.loads(result.stdout or "{}"), None
        except json.JSONDecodeError as exc:
            return None, f"invalid kubectl JSON: {exc}"

    def run_text(args: list[str]) -> tuple[str | None, str | None]:
        try:
            result = subprocess.run(
                [kubectl, *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, str(exc)
        if result.returncode != 0:
            return None, (result.stderr or result.stdout or "command failed").strip()
        return result.stdout, None

    pod_args = ["get", "pods", "-n", namespace, "-o", "json"]
    if selector:
        pod_args.extend(["-l", selector])
    pods, pod_error = run_json(pod_args)
    hpa, hpa_error = run_json(["get", "hpa", "-n", namespace, "-o", "json"])
    pod_items = (pods or {}).get("items", []) if isinstance(pods, dict) else []
    pod_records = []
    image_digests: set[str] = set()
    for pod in pod_items:
        metadata = pod.get("metadata", {})
        status = pod.get("status", {})
        spec = pod.get("spec", {})
        containers = spec.get("containers", [])
        images = [str(item.get("image", "")) for item in containers]
        for image in images:
            if "@sha256:" in image:
                image_digests.add(image.split("@", 1)[1])
        restarts = sum(
            int(item.get("restartCount", 0) or 0)
            for item in status.get("containerStatuses", [])
        )
        pod_records.append(
            {
                "name": metadata.get("name", ""),
                "phase": status.get("phase", ""),
                "images": images,
                "restart_count": restarts,
                "node": spec.get("nodeName"),
                "resources": {
                    str(container.get("name", "")): container.get("resources", {})
                    for container in containers
                },
                "gpu_requests": sum(
                    int(
                        str(
                            container.get("resources", {})
                            .get("requests", {})
                            .get("nvidia.com/gpu", 0)
                        )
                    )
                    for container in containers
                    if str(
                        container.get("resources", {})
                        .get("requests", {})
                        .get("nvidia.com/gpu", 0)
                    ).isdigit()
                ),
            }
        )
    top_output, top_error = run_text(
        ["top", "pods", "-n", namespace, "--containers", "--no-headers"]
    )
    usage = []
    if top_output:
        for line in top_output.splitlines():
            fields = line.split()
            if len(fields) >= 4:
                usage.append(
                    {
                        "pod": fields[0],
                        "container": fields[1],
                        "cpu": fields[2],
                        "memory": fields[3],
                    }
                )
    return {
        "status": "ready" if pod_error is None and hpa_error is None else "unavailable",
        "namespace": namespace,
        "selector": selector,
        "pods": pod_records,
        "hpa": (hpa or {}).get("items", []) if isinstance(hpa, dict) else [],
        "resource_usage": usage,
        "image_digests": sorted(image_digests),
        "errors": {
            **({"pods": pod_error} if pod_error else {}),
            **({"hpa": hpa_error} if hpa_error else {}),
            **({"top": top_error} if top_error else {}),
        },
    }


def write_json(path: Path, value: Any) -> None:
    """Write indented UTF-8 JSON atomically."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """Write request records as UTF-8 JSON Lines."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            )
    os.replace(temporary_path, path)


def build_manifest(
    *,
    project_root: Path,
    run_id: str,
    started_at: str,
    dataset_path: Path,
    dataset_checksum: str,
    selected_positions: list[int],
    parameters: dict[str, Any],
    model: dict[str, Any],
) -> dict[str, Any]:
    """Build a reproducibility manifest."""
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "started_at": started_at,
        "git_commit": git_commit(project_root),
        "dataset": {
            "path": str(dataset_path.resolve()),
            "sha256": dataset_checksum,
            "selected_positions": selected_positions,
        },
        "model": model,
        "parameters": parameters,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "dependencies": dependency_versions(
            [
                "ragbench",
                "sentence-transformers",
                "transformers",
                "torch",
                "pymilvus",
                "pandas",
                "pyarrow",
            ]
        ),
    }
