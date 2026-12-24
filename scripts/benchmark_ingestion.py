#!/usr/bin/env python3
"""Benchmark asynchronous document ingestion through the gateway.

Status mode measures processing completion (completed job + ready document).
Retrieval mode additionally requires a probe manifest and confirms that a
retrieval result carries the uploaded document_id. No documents are deleted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import mimetypes
import sys
from pathlib import Path
from time import perf_counter

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import (
    default_run_id, git_commit, latency_summary, performance_summary,
    sha256_file, utc_now, write_json, write_jsonl,
)
from src.load_testing import run_async_load, validate_load


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-url", default="http://localhost:8000")
    parser.add_argument("--documents", type=Path, nargs="+", required=True)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Concurrent document lifecycles, including polling")
    parser.add_argument("--poll-interval-seconds", type=float, default=0.5)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--readiness", choices=("status", "retrieval"), default="status")
    parser.add_argument("--probe-manifest", type=Path,
                        help='JSONL rows: {"path": "relative/to/manifest.md", "query": "distinctive text"}')
    parser.add_argument("--probe-top-k", type=int, default=100)
    parser.add_argument("--slo-ms", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        validate_load(concurrency=args.concurrency, slo_ms=args.slo_ms)
        for value in (args.poll_interval_seconds, args.timeout_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("poll interval and timeout must be finite and positive")
        if not 1 <= args.probe_top_k <= 100:
            raise ValueError("probe-top-k must be between 1 and 100")
        if args.readiness == "retrieval" and args.probe_manifest is None:
            raise ValueError("retrieval readiness requires --probe-manifest")
    except ValueError as exc:
        parser.error(str(exc))
    return args


def load_documents(paths, probe_manifest=None, *, require_probes=False):
    probes = {}
    if probe_manifest:
        for line in probe_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            path = (probe_manifest.parent / row["path"]).resolve()
            query = row["query"]
            if not isinstance(query, str) or not query.strip() or len(query) > 32_000:
                raise ValueError(f"invalid probe query for {path}")
            if path in probes:
                raise ValueError(f"duplicate probe for {path}")
            probes[path] = query
    files = []
    for path in paths:
        if not path.exists():
            raise ValueError(f"document path does not exist: {path}")
        files.extend(sorted(path.rglob("*")) if path.is_dir() else [path])
    items = []
    checksums = set()
    for path in files:
        if not path.is_file():
            continue
        path = path.resolve()
        checksum = sha256_file(path)
        if checksum in checksums:
            raise ValueError(f"duplicate document content in workload: {path}")
        checksums.add(checksum)
        if require_probes and path not in probes:
            raise ValueError(f"missing retrieval probe for {path}")
        items.append({"path": path, "checksum": checksum,
                      "byte_size": path.stat().st_size,
                      "query": probes.get(path)})
    if not items:
        raise ValueError("no documents to ingest")
    return items


async def ingest_document(client, item, *, base_url, poll_interval_seconds,
                          timeout_seconds, readiness="status", probe_top_k=100):
    started = perf_counter()
    record = {"path": str(item["path"]), "checksum": item["checksum"],
              "byte_size": item["byte_size"], "file_type": item["path"].suffix.lower(),
              "success": False, "error": None, "readiness_basis": readiness,
              "reused": False, "chunks": None,
              "processing_complete_latency_ms": None,
              "retrieval_ready_latency_ms": None}

    async def lifecycle():
        with item["path"].open("rb") as handle:
            response = await client.post(
                f"{base_url}/api/v1/documents",
                files={"document": (item["path"].name, handle,
                                    mimetypes.guess_type(item["path"].name)[0] or "application/octet-stream")},
            )
        response.raise_for_status()
        accepted = response.json()
        record["upload_latency_ms"] = (perf_counter() - started) * 1000
        record["document_id"] = accepted["document_id"]
        record["job_id"] = accepted["job_id"]
        if accepted.get("status") == "completed":
            record.update(reused=True, error="already completed document reused",
                          error_code="reused_document")
            return
        while True:
            response = await client.get(f"{base_url}/api/v1/jobs/{record['job_id']}")
            response.raise_for_status()
            job = response.json()
            record["stage"] = job.get("stage")
            if job["status"] in {"failed", "cancelled"}:
                record.update(error=job.get("error") or job["status"],
                              error_code=job.get("error_code") or job["status"])
                return
            if job["status"] == "completed":
                record["chunks"] = job.get("chunks")
                if not isinstance(record["chunks"], int) or record["chunks"] <= 0:
                    record.update(error="completed job produced no chunks", error_code="empty_document")
                    return
                response = await client.get(f"{base_url}/api/v1/documents/{record['document_id']}")
                response.raise_for_status()
                if response.json()["status"] == "ready":
                    record["processing_complete_latency_ms"] = (perf_counter() - started) * 1000
                    break
            await asyncio.sleep(poll_interval_seconds)
        if readiness == "retrieval":
            while True:
                response = await client.post(
                    f"{base_url}/api/v1/query/text",
                    json={"query": item["query"], "top_k": probe_top_k},
                )
                response.raise_for_status()
                # A positive document_id match confirms visibility. A miss
                # can also mean insufficient semantic rank; it is not proof
                # that the vector store lost the document.
                if any(str(hit.get("metadata", {}).get("document_id")) == str(record["document_id"])
                       for hit in response.json()["results"]):
                    record["retrieval_ready_latency_ms"] = (perf_counter() - started) * 1000
                    break
                await asyncio.sleep(poll_interval_seconds)
        record["success"] = True

    try:
        await asyncio.wait_for(lifecycle(), timeout=timeout_seconds)
    except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException) as exc:
        record.update(error=f"{type(exc).__name__}: document deadline exceeded",
                      error_code="ingestion_timeout", timed_out=True)
    except httpx.HTTPStatusError as exc:
        record.update(error=str(exc), error_code="http_error",
                      status_code=exc.response.status_code)
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        record.update(error=str(exc), error_code=type(exc).__name__)
    return record


def summarize_ingestion(records, measurement, *, readiness, slo_ms=None):
    seconds = measurement["measurement_seconds"]
    success = [record for record in records if record["success"]]
    verified = [record for record in success if record.get("retrieval_ready_latency_ms") is not None]
    summary = performance_summary(records, measurement_seconds=seconds, slo_ms=slo_ms)
    summary.update(measurement)
    summary.update(
        readiness_basis=readiness, documents=len(records), successful_documents=len(success),
        failed_documents=len(records) - len(success),
        reused_documents=sum(record.get("reused", False) for record in records),
        documents_per_second=len(success) / seconds if seconds else 0.0,
        retrieval_verified_documents=len(verified),
        retrieval_ready_documents_per_second=(len(verified) / seconds if seconds else 0.0)
        if readiness == "retrieval" else None,
        bytes_per_second=sum(record["byte_size"] for record in success) / seconds if seconds else 0.0,
        chunks_per_second=sum(record["chunks"] for record in success) / seconds if seconds else 0.0,
    )
    for field in ("upload_latency_ms", "processing_complete_latency_ms", "retrieval_ready_latency_ms"):
        values = [record[field] for record in records if record.get(field) is not None]
        summary[field] = {"documents": len(values), **latency_summary(values)}
    summary["file_types"] = {}
    for kind in sorted({record["file_type"] for record in records}):
        group = [record for record in records if record["file_type"] == kind]
        summary["file_types"][kind] = {
            "documents": len(group), "successful_documents": sum(record["success"] for record in group),
            "end_to_end_latency_ms": latency_summary([record["end_to_end_latency_ms"] for record in group]),
        }
    return summary


async def run(args):
    items = load_documents(args.documents, args.probe_manifest,
                           require_probes=args.readiness == "retrieval")
    run_id = args.run_id or default_run_id()
    output = args.output or PROJECT_ROOT / "results" / f"ingestion-{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    started_at = utc_now()
    # trust_env=False bypasses the host's system proxy, which otherwise
    # intercepts the private-network gateway URL and returns 503s.
    async with httpx.AsyncClient(
        timeout=args.timeout_seconds, trust_env=False,
        limits=httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency),
    ) as client:
        async def execute(item, sequence):
            return await ingest_document(
                client, item, base_url=args.gateway_url.rstrip("/"),
                poll_interval_seconds=args.poll_interval_seconds,
                timeout_seconds=args.timeout_seconds,
                readiness=args.readiness, probe_top_k=args.probe_top_k,
            )
        records, measurement = await run_async_load(items, execute, concurrency=args.concurrency)
    summary = summarize_ingestion(records, measurement, readiness=args.readiness, slo_ms=args.slo_ms)
    summary.update(run_id=run_id, started_at=started_at, finished_at=utc_now())
    write_json(output / "manifest.json", {
        "schema_version": "ragbench-ingestion/v1", "run_id": run_id,
        "git_commit": git_commit(PROJECT_ROOT), "started_at": started_at,
        "parameters": {key: [str(path) for path in value] if key == "documents"
                       else str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
        "documents": [{key: str(value) if isinstance(value, Path) else value
                       for key, value in item.items()} for item in items],
    })
    write_jsonl(output / "requests.jsonl", records)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results: {output}")
    return 0 if summary["failed_documents"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
