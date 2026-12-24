#!/usr/bin/env python3
"""Run the multi-hop evaluation loop against an HTTP gateway.

Sends every question once per ``--max-rounds`` value to ``POST /api/v1/queries``
and reports, per configuration:

* bridge / answer recall@k over citations (marker based, no chunk ids);
* answer correctness (gold answer substring, when generation is enabled);
* planner degradation rate and stop-reason distribution from ``hop_trace``;
* hop count, P50/P95/P99, successful tasks/s and optional SLO goodput.

Configurations run in separate measurement windows; warmup is excluded.

The ``max_rounds=1`` row doubles as an eval-set sanity check: if it already
reports high ``answer_recall``, the questions do not require a second hop.

Usage:
    python scripts/eval_multihop.py --gateway-url http://localhost:8000
    python scripts/eval_multihop.py --max-rounds 1 2 3 --top-k 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import performance_summary, git_commit, sha256_file
from src.core.errors import InvalidArgument
from src.load_testing import run_async_load, validate_load

from src.multihop_eval import (  # noqa: E402
    DEFAULT_GATE_TOLERANCES,
    SCORER_VERSION,
    evaluate_quality_gate,
    format_gate_report,
    format_table,
    load_cases,
    load_reference_rows,
    score_case,
    single_hop_solvable,
    summarize,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data/eval/multihop_questions.jsonl",
    )
    parser.add_argument(
        "--gateway-url",
        default="http://localhost:8000",
        help="Gateway base URL",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Retrieval hop budgets to compare",
    )
    parser.add_argument(
        "--stop-policies",
        nargs="+",
        choices=("l1", "l2", "l3", "l1l3"),
        default=["l1"],
        help=(
            "Stop rules to compare; l2/l3 need the threshold settings "
            "(RAG_MULTIHOP_SATURATION_THRESHOLD / RAG_MULTIHOP_DRIFT_THRESHOLD)"
        ),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help=(
            "In-flight queries; the runner is network bound, so this mostly "
            "trades gateway load (and inflated latency) for wall-clock time"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only evaluate the first N cases (0 = all); useful for smoke runs",
    )
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--requests", dest="request_count", type=int)
    parser.add_argument("--duration-seconds", type=float)
    parser.add_argument("--load-model", choices=("closed-loop", "open-loop"), default="closed-loop")
    parser.add_argument("--qps", type=float)
    parser.add_argument("--slo-ms", type=float)
    parser.add_argument("--timeout-ms", type=int, default=120_000)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/eval")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help=(
            "Previous *_summary.json or *.jsonl to gate against.  Adds a "
            "relative-reference-accuracy check plus hop / answer-length / "
            "coverage bands, so a throughput win is only accepted next to an "
            "unchanged quality number."
        ),
    )
    parser.add_argument(
        "--gate-tolerance",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help=(
            "Override one gate tolerance, repeatable "
            f"(metrics: {', '.join(sorted(DEFAULT_GATE_TOLERANCES))})"
        ),
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="Report the gate but never fail the run because of it",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help=(
            "Re-score a stored records JSONL instead of calling the gateway.  "
            "Quality, the gate and every summary row are re-derived with the "
            "current scoring rules; throughput/latency are not, because the "
            "original measurement window is gone."
        ),
    )
    args = parser.parse_args(argv)
    try:
        validate_load(concurrency=args.concurrency, warmup=args.warmup,
                      request_count=args.request_count, load_model=args.load_model,
                      qps=args.qps, duration_seconds=args.duration_seconds, slo_ms=args.slo_ms)
        if args.limit < 0 or not 1 <= args.top_k <= 100 or not 1 <= args.timeout_ms <= 120_000:
            raise ValueError("invalid limit, top-k or timeout-ms")
        if any(rounds < 1 or rounds > 10 for rounds in args.max_rounds):
            raise ValueError("max-rounds must be between 1 and 10")
        if len(set(args.max_rounds)) != len(args.max_rounds) or len(set(args.stop_policies)) != len(args.stop_policies):
            raise ValueError("configuration values must not repeat")
        if args.reference is not None and not args.reference.exists():
            raise ValueError(f"--reference {args.reference} does not exist")
        if args.replay is not None and not args.replay.is_file():
            raise ValueError(f"--replay {args.replay} is not a readable records file")
        args.gate_tolerances = _parse_gate_tolerances(args.gate_tolerance)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def _parse_gate_tolerances(entries: list[str]) -> dict[str, float]:
    tolerances: dict[str, float] = {}
    for entry in entries:
        metric, separator, raw = entry.partition("=")
        if not separator or not metric.strip() or not raw.strip():
            raise ValueError(f"--gate-tolerance expects METRIC=VALUE, got {entry!r}")
        if metric not in DEFAULT_GATE_TOLERANCES:
            raise ValueError(
                f"unknown gate metric {metric!r}; "
                f"expected one of {sorted(DEFAULT_GATE_TOLERANCES)}"
            )
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"--gate-tolerance {entry!r} value must be a number") from exc
        if not 0 <= value <= 1:
            raise ValueError(f"--gate-tolerance {entry!r} must be between 0 and 1")
        tolerances[metric] = value
    return tolerances


def load_records(path: Path) -> list[dict]:
    """Read a records JSONL written by a previous run."""
    records: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError as exc:
            raise InvalidArgument(f"{path}:{line_number} is not valid JSON") from exc
        if not isinstance(payload, dict) or "max_rounds" not in payload:
            raise InvalidArgument(f"{path}:{line_number} is not an evaluation record")
        records.append(payload)
    if not records:
        raise InvalidArgument(f"{path} contains no records")
    return records


def emit_gate(gate: dict | None, *, summary_path: Path, no_gate: bool) -> int | None:
    """Print the gate verdict; return 1 when it should fail the run."""
    if gate is None:
        return None
    print()
    print(format_gate_report(gate))
    if gate["passed"] is None:
        print("\nquality gate skipped: no configuration matched the reference run")
        return None
    if not gate["passed"] and not no_gate:
        logger.error("effectiveness gate failed; results kept at {}", summary_path)
        print("\nquality gate FAILED: the quality moved too far from the reference run")
        return 1
    return None


def replay(args: argparse.Namespace) -> int:
    """Rebuild the summary and the gate from stored records, no gateway."""
    records = load_records(args.replay)
    versions = sorted({
        str(record["scorer_version"])
        for record in records
        if record.get("scorer_version")
    })
    if versions != [SCORER_VERSION]:
        label = ", ".join(versions) if versions else "unknown (records predate the field)"
        print(
            f"warning: records were scored with {label} but the current rules are "
            f"{SCORER_VERSION}; the rederived numbers are not the original verdict"
        )
    summaries = summarize(records)
    gate = None
    if args.reference is not None:
        gate = evaluate_quality_gate(
            summaries,
            load_reference_rows(args.reference),
            tolerances=args.gate_tolerances,
        )
    run_id = args.run_id or f"{args.replay.stem}-replay"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / f"multihop_{run_id}_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"run id {run_id!r} already has a summary; choose a new --run-id")
    summary_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "scorer_version": SCORER_VERSION,
                "replayed_from": str(args.replay),
                "source_scorer_versions": versions,
                "quality_only": True,
                "note": (
                    "Replayed from stored records: quality and the gate are "
                    "re-derived with the current rules, throughput and latency "
                    "are not (the original measurement window is not stored)."
                ),
                "single_hop_solvable": single_hop_solvable(records),
                "quality_gate": gate,
                "summaries": summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(format_table(summaries))
    failure = emit_gate(gate, summary_path=summary_path, no_gate=args.no_gate)
    print(f"\nreplayed from: {args.replay}\nsummary: {summary_path}")
    if failure is not None:
        return failure
    return 0


async def _query(
    client: httpx.AsyncClient,
    *,
    url: str,
    question: str,
    max_rounds: int,
    stop_policy: str,
    top_k: int,
    timeout_ms: int,
) -> tuple[dict | None, float, str | None]:
    started = time.perf_counter()
    try:
        response = await client.post(
            url,
            json={
                "query": question,
                "top_k": top_k,
                "max_rounds": max_rounds,
                "stop_policy": stop_policy,
                "timeout_ms": timeout_ms,
            },
        )
    except httpx.HTTPError as exc:
        return None, (time.perf_counter() - started) * 1000, f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000
    if response.status_code != 200:
        return None, latency_ms, f"HTTP {response.status_code}: {response.text[:200]}"
    try:
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
            return None, latency_ms, "invalid response: expected an answer object"
        if not isinstance(payload.get("citations", []), list) or not isinstance(payload.get("hop_trace", []), list):
            return None, latency_ms, "invalid response: citations/hop_trace must be lists"
        if any(not isinstance(item, dict) for item in payload.get("citations", []) + payload.get("hop_trace", [])):
            return None, latency_ms, "invalid response: citation/hop entries must be objects"
        return payload, latency_ms, None
    except ValueError:
        return None, latency_ms, "response is not JSON"


async def run(args: argparse.Namespace) -> int:
    if args.replay is not None:
        return replay(args)
    cases = load_cases(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / f"multihop_{run_id}.jsonl"
    summary_path = args.output_dir / f"multihop_{run_id}_summary.json"
    if records_path.exists() or summary_path.exists():
        raise FileExistsError(f"run id {run_id!r} already has results; choose a new --run-id")
    url = args.gateway_url.rstrip("/") + "/api/v1/queries"
    if not cases:
        raise ValueError("evaluation set is empty")
    records = []
    summaries = []
    limits = httpx.Limits(max_connections=args.concurrency,
                         max_keepalive_connections=args.concurrency)
    # trust_env=False bypasses the host's system proxy, which otherwise
    # intercepts the private-network gateway URL and returns 503s.
    async with httpx.AsyncClient(
        timeout=args.timeout_ms / 1000 + 30, trust_env=False, limits=limits
    ) as client:
        for policy in args.stop_policies:
            for rounds in args.max_rounds:
                logger.info("Measuring policy={} rounds={} independently", policy, rounds)

                async def execute(case, sequence):
                    payload, latency_ms, error = await _query(
                        client, url=url, question=case.question, max_rounds=rounds,
                        stop_policy=policy, top_k=args.top_k, timeout_ms=args.timeout_ms,
                    )
                    return {
                        "_payload": payload, "latency_ms": latency_ms,
                        "success": error is None, "error": error,
                        "timed_out": bool(error and (
                            "timeout" in error.lower() or "deadline_exceeded" in error.lower()
                            or error.startswith(("HTTP 408", "HTTP 504"))
                        )),
                    }

                group, measurement = await run_async_load(
                    cases, execute, concurrency=args.concurrency, warmup=args.warmup,
                    request_count=args.request_count, load_model=args.load_model,
                    qps=args.qps, duration_seconds=args.duration_seconds,
                )
                # Quality scoring and disk IO occur after the measurement window.
                for record in group:
                    case = cases[record["sequence"] % len(cases)]
                    payload = record.pop("_payload", None)
                    record.update(score_case(
                        case, payload, max_rounds=rounds, stop_policy=policy,
                        latency_ms=record["latency_ms"], error=record.get("error"),
                    ))
                    if payload:
                        for field in ("request_id", "trace_id", "timings_ms", "backend_timings_ms", "backend_errors"):
                            record[field] = payload.get(field)
                        # Which answer model produced this record.  The gate
                        # keys on it: a model swap is a configuration change,
                        # not a pipeline regression.
                        model = payload.get("model")
                        record["generation_model"] = (
                            model if isinstance(model, str) and model.strip() else None
                        )
                if not group:
                    raise ValueError("measurement window admitted no tasks; increase duration")
                row = summarize(group)[0]
                row.update(performance_summary(
                    group, measurement_seconds=measurement["measurement_seconds"],
                    slo_ms=args.slo_ms,
                ))
                row.update(measurement)
                row.update(load_model=args.load_model, concurrency=args.concurrency,
                           qps=args.qps, duration_seconds=args.duration_seconds)
                summaries.append(row)
                records.extend(group)
                logger.info("policy={} rounds={}: {:.3f} successful tasks/s, error_rate={:.3f}",
                            policy, rounds, row["successful_tasks_per_second"], row["error_rate"])

    solvable = single_hop_solvable(records)
    gate = None
    if args.reference is not None:
        gate = evaluate_quality_gate(
            summaries,
            load_reference_rows(args.reference),
            tolerances=args.gate_tolerances,
        )
    records_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "scorer_version": SCORER_VERSION,
                "dataset": str(args.dataset),
                "dataset_checksum": sha256_file(args.dataset),
                "gateway_url": args.gateway_url,
                "top_k": args.top_k,
                "performance_schema_version": "ragbench-performance/v1",
                "latency_percentile_method": "numpy-linear",
                "git_commit": git_commit(PROJECT_ROOT),
                "parameters": {key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()},
                "single_hop_solvable": solvable,
                "quality_gate": gate,
                "summaries": summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(format_table(summaries))
    if solvable is not None:
        verdict = "OK" if solvable < 0.5 else "TOO EASY: lower top_k or add distractors"
        print(f"\nsingle_hop_solvable (max_rounds=1 answer_recall): {solvable:.2f}  [{verdict}]")
    failure = emit_gate(gate, summary_path=summary_path, no_gate=args.no_gate)
    print(f"\nrecords: {records_path}\nsummary: {summary_path}")
    return failure if failure is not None else 0


def main() -> int:
    return asyncio.run(run(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
