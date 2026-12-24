#!/usr/bin/env python3
"""Evaluate MMQA questions against the served pipeline with a candidate constraint.

Each question is sent to the online query endpoint, and the returned candidate
pool is filtered client-side to that question's candidate resources before the
top-k evidence is taken. The summary reports constrained, pool and served
retrieval metrics plus official List EM/F1 of the served answers, so evidence
misses and answer errors can be told apart. See src/mmqa_retrieval_eval.py for
what is and is not constrained.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import (
    default_run_id, git_commit, latency_summary, sha256_file, utc_now,
    write_json, write_jsonl,
)
from src.load_testing import run_async_load, validate_load
from src.mmqa_dataset import read_jsonl
from src.mmqa_eval import evaluate
from src.mmqa_ingest import document_ids_for_resources, load_registry
from src.mmqa_retrieval_eval import (
    score_question, summarize, unmapped_candidate_resources,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--registry", type=Path,
                        help="Ingest registry; defaults to <bundle>/registry.json")
    parser.add_argument("--gateway-url", default="http://localhost:8000")
    parser.add_argument("--output", type=Path,
                        help="Results; defaults to results/mmqa-retrieval-<run-id>")
    parser.add_argument("--constraint", choices=("candidates", "none"), default="candidates",
                        help="Filter the candidate pool to each question's candidates")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Evidence passages kept after the constraint")
    parser.add_argument("--candidate-k", type=int, default=50,
                        help="Candidate pool size; the deployment caps it via reranker.maxCandidates")
    parser.add_argument("--max-rounds", type=int,
                        help="Retrieval hops; defaults to the gold hop type per question")
    parser.add_argument(
        "--stop-policy", choices=("l1", "l2", "l3", "l1l3"), default="l1"
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--query-timeout-ms", type=int, default=120_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retries", type=int, default=0,
                        help="Extra attempts after a 5xx/transport failure; transient "
                             "reranker OOM must not be recorded as a wrong answer")
    parser.add_argument("--retry-backoff-seconds", type=float, default=5.0)
    parser.add_argument("--missing-candidates", choices=("error", "skip"), default="error",
                        help="Skip questions whose candidate resources are not ingested yet")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        validate_load(concurrency=args.concurrency)
        if not 1 <= args.top_k <= 100 or not args.top_k <= args.candidate_k <= 100:
            raise ValueError("top-k must be 1..100 and no larger than candidate-k")
        if args.max_rounds is not None and not 1 <= args.max_rounds <= 10:
            raise ValueError("max-rounds must be 1..10")
        if not 1 <= args.query_timeout_ms <= 120_000:
            raise ValueError("query-timeout-ms must be 1..120000")
        if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
            raise ValueError("timeout-seconds must be finite and positive")
        if args.limit is not None and args.limit < 1:
            raise ValueError("limit must be positive")
        if args.retries < 0:
            raise ValueError("retries must be 0 or more")
        if not math.isfinite(args.retry_backoff_seconds) or args.retry_backoff_seconds < 0:
            raise ValueError("retry-backoff-seconds must be finite and non-negative")
        if not args.bundle.is_dir():
            raise ValueError(f"bundle directory does not exist: {args.bundle}")
    except ValueError as exc:
        parser.error(str(exc))
    args.registry = args.registry or args.bundle / "registry.json"
    return args


def load_questions(args, registry):
    questions = list(read_jsonl(args.bundle / "questions.jsonl"))
    gold_rows = list(read_jsonl(args.bundle / "gold.jsonl"))
    gold_by_qid = {row["qid"]: row for row in gold_rows}
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("no questions selected")
    unmapped, skipped = [], []
    items = []
    for question in questions:
        gold = gold_by_qid.get(question["qid"])
        if gold is None:
            raise ValueError(f"{question['qid']}: missing gold record")
        missing = unmapped_candidate_resources(registry, question["candidate_context"])
        if missing:
            if args.missing_candidates == "error":
                unmapped.append(f"{question['qid']} ({len(missing)} resources)")
                continue
            skipped.append({"qid": question["qid"], "missing_resources": missing})
            continue
        allowed = document_ids_for_resources(
            registry, [value for values in question["candidate_context"].values()
                       for value in values])
        items.append({"question": question, "gold": gold, "allowed": allowed})
    if unmapped:
        raise ValueError("candidates are not ingested for: " + ", ".join(unmapped[:5])
                         + "; re-run scripts/ingest_mmqa.py or pass --missing-candidates skip")
    if not items:
        raise ValueError("no question has every candidate resource ingested yet")
    return items, gold_rows, skipped


async def query(client, item, args, base_url, registry):
    started = perf_counter()
    record = {"qid": item["question"]["qid"], "question": item["question"]["question"],
              "modality_group": item["gold"]["modality_group"],
              "hop_type": item["gold"]["hop_type"],
              "success": False, "error": None, "error_code": None, "http_status": None,
              "answer": None, "retrieval": None, "model": None, "timings_ms": None}
    max_rounds = args.max_rounds or (2 if item["gold"]["hop_type"] == "Multi-hop" else 1)
    payload = {"query": item["question"]["question"], "top_k": args.top_k,
               "candidate_k": args.candidate_k, "max_rounds": max_rounds,
               "stop_policy": args.stop_policy, "timeout_ms": args.query_timeout_ms}
    record["max_rounds"] = max_rounds
    attempt = 0
    while True:
        attempt += 1
        try:
            response = await client.post(f"{base_url}/api/v1/queries", json=payload)
            record["http_status"] = response.status_code
            response.raise_for_status()
            body = response.json()
            record.update(answer=body.get("answer"), model=body.get("model"),
                          timings_ms=body.get("timings_ms"), success=True,
                          error=None, error_code=None)
            record["retrieval"] = score_question(
                registry=registry, gold=item["gold"],
                candidate_context=item["question"]["candidate_context"],
                candidates=body.get("candidates") or [], citations=body.get("citations") or [],
                top_k=args.top_k, constraint=args.constraint)
            record["hop_trace"] = body.get("hop_trace")
            break
        except httpx.HTTPStatusError as exc:
            record.update(error=str(exc), error_code="http_error")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            record.update(error=str(exc), error_code=type(exc).__name__)
        # A 4xx is our own bad request; only 5xx/transport failures are worth
        # another attempt (the reranker OOMs and times out under load).
        status = record.get("http_status")
        if attempt > args.retries or (status is not None and status < 500):
            break
        await asyncio.sleep(args.retry_backoff_seconds)
    record["attempts"] = attempt
    record["end_to_end_latency_ms"] = (perf_counter() - started) * 1000
    return record


async def run(args) -> int:
    registry_path = args.registry if args.registry.is_absolute() else PROJECT_ROOT / args.registry
    registry = load_registry(registry_path)
    if registry is None:
        raise ValueError(f"registry not found: {registry_path}; run scripts/ingest_mmqa.py first")
    if registry.get("bundle", {}).get("path") != str(args.bundle.resolve()):
        raise ValueError(f"{registry_path} belongs to {registry['bundle'].get('path')}")
    items, gold_rows, skipped = load_questions(args, registry)
    run_id = args.run_id or default_run_id()
    output = args.output or PROJECT_ROOT / "results" / f"mmqa-retrieval-{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    started_at = utc_now()
    base_url = args.gateway_url.rstrip("/")
    # trust_env=False bypasses the host's system proxy, which otherwise
    # intercepts the private-network gateway URL and returns 503s.
    async with httpx.AsyncClient(timeout=args.timeout_seconds, trust_env=False, limits=httpx.Limits(
            max_connections=args.concurrency, max_keepalive_connections=args.concurrency)) as client:
        async def execute(item, sequence):
            return await query(client, item, args, base_url, registry)

        records, measurement = await run_async_load(items, execute, concurrency=args.concurrency)
    predictions = {record["qid"]: {"answer": record["answer"]}
                   for record in records if record["success"]}
    scores, score_records = evaluate(predictions, gold_rows)
    scores_by_qid = {row["qid"]: row for row in score_records}
    for record in records:
        scored = scores_by_qid.get(record["qid"], {})
        record["score"] = {"list_em": scored.get("list_em"), "list_f1": scored.get("list_f1"),
                           "prediction_error": scored.get("prediction_error")}
    summary = summarize(records)
    summary.update(
        run_id=run_id, started_at=started_at, finished_at=utc_now(),
        skipped_questions=len(skipped), skipped=skipped,
        measurement_seconds=measurement["measurement_seconds"],
        questions_per_second=len(records) / measurement["measurement_seconds"]
        if measurement["measurement_seconds"] else 0.0,
        answer_scores=scores,
        end_to_end_latency_ms=latency_summary(
            [record["end_to_end_latency_ms"] for record in records]),
        registry=str(registry_path), bundle=str(args.bundle.resolve()),
        constraint_mode=args.constraint, top_k=args.top_k, candidate_k=args.candidate_k,
        stop_policy=args.stop_policy,
        max_rounds_override=args.max_rounds,
        retries=args.retries,
        retried_questions=sum(1 for record in records if record["attempts"] > 1),
        generation_evidence="served_selection (constraint applied to retrieval metrics only)",
    )
    write_jsonl(output / "predictions.jsonl", [{"qid": record["qid"], "answers": [record["answer"]]}
                                               for record in records if record["success"]])
    write_jsonl(output / "requests.jsonl", records)
    write_jsonl(output / "scores.jsonl", score_records)
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", {
        "schema_version": "ragbench-mmqa-retrieval/v1", "run_id": run_id,
        "git_commit": git_commit(PROJECT_ROOT), "started_at": started_at,
        "registry": str(registry_path),
        "registry_sha256": sha256_file(registry_path),
        "bundle_questions_sha256": sha256_file(args.bundle / "questions.jsonl"),
        "parameters": {key: str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
        "skipped_questions": skipped,
        "questions": [{"qid": item["question"]["qid"], "modality_group": item["gold"]["modality_group"],
                       "hop_type": item["gold"]["hop_type"], "allowed_documents": len(item["allowed"])}
                      for item in items],
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results: {output}")
    return 0 if summary["failed_questions"] == 0 else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(run(args))
    except ValueError as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
