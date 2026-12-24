#!/usr/bin/env python3
"""Closed-book baseline: ask the answer model with no retrieval at all.

This is the arm every retrieval result has to beat.  Without it "retrieval is
useful" is an assumption, not a measurement: a model that already knows the
answer from pretraining scores well with an empty context.

Two question formats share one harness so the numbers stay comparable with the
retrieved runs:

* ``hotpot`` — the same JSONL as ``scripts/eval_multihop.py``, scored through
  ``src/multihop_eval.score_case`` (answer EM by substring, bridge/answer
  recall are structurally 0 because no citation is ever returned).
* ``mmqa`` — an MMQA bundle, scored through ``src.mmqa_eval.evaluate`` (official
  List EM/F1 plus the extracted-answer view used by the retrieval runs).

The prompt is the question alone — no ``Context:`` header, no evidence, no
retrieval call.  The exact template is recorded in the manifest because a
different prompt is a different experiment.

    RAG_GENERATION_API_KEY=... scripts/eval_closed_book.py \
        --format hotpot --dataset data/hotpot/questions.jsonl \
        --output-dir results/eval --run-id closedbook-hotpot500
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
from pathlib import Path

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
from src.multihop_eval import load_cases, score_case, summarize

INSTRUCTION = "Answer the question directly and concisely. Give the answer only."


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("hotpot", "mmqa"), required=True)
    parser.add_argument("--dataset", type=Path,
                        help="hotpot: questions.jsonl from scripts/make_hotpot_eval.py")
    parser.add_argument("--bundle", type=Path, help="mmqa: prepared bundle directory")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/eval")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--base-url", default=os.environ.get("RAG_GENERATION_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("RAG_GENERATION_MODEL"))
    parser.add_argument("--api-key", default=os.environ.get("RAG_GENERATION_API_KEY"))
    parser.add_argument("--timeout-seconds", type=float,
                        default=float(os.environ.get("RAG_GENERATION_TIMEOUT_SECONDS", 60.0)))
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-backoff-seconds", type=float, default=3.0)
    parser.add_argument("--slo-ms", type=float, default=60_000.0)
    args = parser.parse_args(argv)
    try:
        validate_load(concurrency=args.concurrency)
        if args.format == "hotpot" and args.dataset is None:
            raise ValueError("--dataset is required for --format hotpot")
        if args.format == "mmqa" and args.bundle is None:
            raise ValueError("--bundle is required for --format mmqa")
        if not args.base_url or not args.model:
            raise ValueError(
                "generation endpoint unknown: pass --base-url/--model or set "
                "RAG_GENERATION_BASE_URL / RAG_GENERATION_MODEL"
            )
        if not args.api_key:
            raise ValueError("no API key: pass --api-key or set RAG_GENERATION_API_KEY")
        if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
            raise ValueError("--timeout-seconds must be finite and positive")
        if args.limit < 0:
            raise ValueError("--limit must be 0 (all) or positive")
        if args.retries < 0:
            raise ValueError("--retries must be 0 or more")
    except ValueError as exc:
        parser.error(str(exc))
    return args


def chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"


def build_payload(model: str, question: str, max_tokens: int | None) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{INSTRUCTION}\n\nQuestion: {question}"}],
        "stream": False,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    return payload


async def ask(client, args, url, question):
    """One closed-book request with retries; returns (answer, error, http_status).

    A dropped request here is not a wrong answer — it is a missing data point,
    and it silently lowers the baseline the retrieval arm is compared against.
    Transport failures and 5xx get another attempt; 4xx do not.
    """
    last_error = None
    for attempt in range(args.retries + 1):
        status = None
        try:
            response = await client.post(
                url,
                json=build_payload(args.model, question, args.max_tokens),
                headers={"Authorization": f"Bearer {args.api_key}"},
            )
            status = response.status_code
            if status == 200:
                body = response.json()
                answer = body["choices"][0]["message"]["content"]
                if isinstance(answer, str):
                    return answer, None, status
                last_error = "invalid response: answer is not a string"
            else:
                last_error = f"HTTP {status}: {response.text[:200]}"
                if status < 500:
                    return None, last_error, status
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            last_error = f"invalid response: {exc}"
        if attempt < args.retries:
            await asyncio.sleep(args.retry_backoff_seconds * (attempt + 1))
    return None, last_error, status


def hotpot_items(args):
    cases = load_cases(args.dataset)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError("evaluation set is empty")
    return cases


def mmqa_items(args):
    questions = list(read_jsonl(args.bundle / "questions.jsonl"))
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("bundle has no questions")
    return questions


async def run(args) -> int:
    run_id = args.run_id or default_run_id()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / f"closedbook_{run_id}.jsonl"
    summary_path = args.output_dir / f"closedbook_{run_id}_summary.json"
    if records_path.exists() or summary_path.exists():
        raise FileExistsError(f"run id {run_id!r} already has results; choose a new --run-id")
    url = chat_url(args.base_url)
    items = hotpot_items(args) if args.format == "hotpot" else mmqa_items(args)
    started_at = utc_now()
    limits = httpx.Limits(max_connections=args.concurrency,
                          max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=args.timeout_seconds + 30, trust_env=False,
                                 limits=limits) as client:
        async def execute(item, sequence):
            question = item.question if args.format == "hotpot" else item["question"]
            answer, error, status = await ask(client, args, url, question)
            return {"answer": answer, "error": error, "http_status": status,
                    "success": error is None, "timed_out": bool(
                        error and ("Timeout" in error or error.startswith("HTTP 408")))}

        group, measurement = await run_async_load(items, execute, concurrency=args.concurrency)

    if args.format == "hotpot":
        records = []
        for record in group:
            case = items[record["sequence"] % len(items)]
            payload = {"answer": record.pop("answer", None), "citations": [], "hop_trace": []}
            scored = score_case(case, payload if record.get("success") else None,
                                max_rounds=1, stop_policy="closed_book",
                                latency_ms=record["latency_ms"], error=record.get("error"))
            record.update(scored)
            record["generation_model"] = args.model
            records.append(record)
        summary_rows = summarize(records)
        summary = {
            "schema_version": "ragbench-closedbook/v1",
            "run_id": run_id, "format": args.format, "started_at": started_at,
            "finished_at": utc_now(), "generation_model": args.model,
            "cases": len(records),
            "errors": sum(1 for record in records if record.get("error")),
            "answer_accuracy": summary_rows[0]["answer_accuracy"],
            "answer_accuracy_ci95": summary_rows[0]["answer_accuracy_ci95"],
            "answers": summary_rows,
            "measurement_seconds": measurement["measurement_seconds"],
            "tasks_per_second": len(records) / measurement["measurement_seconds"]
            if measurement["measurement_seconds"] else 0.0,
            "latency_ms": latency_summary([float(record["latency_ms"]) for record in records]),
            "slo_ms": args.slo_ms,
            "slo_met_rate": (
                sum(1 for record in records if record["latency_ms"] <= args.slo_ms) / len(records)
                if records else 0.0
            ),
        }
        write_jsonl(records_path, records)
    else:
        gold = list(read_jsonl(args.bundle / "gold.jsonl"))
        gold_by_qid = {row["qid"]: row for row in gold}
        for item in items:
            if item["qid"] not in gold_by_qid:
                raise ValueError(f"{item['qid']}: missing gold record")
        records = [{"qid": item["qid"], "question": item["question"],
                    "modality_group": gold_by_qid[item["qid"]]["modality_group"],
                    "hop_type": gold_by_qid[item["qid"]]["hop_type"],
                    "answer": record.pop("answer", None), "model": args.model,
                    "success": record.get("success"), "error": record.get("error"),
                    "http_status": record.get("http_status"),
                    "latency_ms": record["latency_ms"]}
                   for item, record in zip(
                       [items[r["sequence"] % len(items)] for r in group], group)]
        predictions = {record["qid"]: {"answers": [record["answer"]]}
                       for record in records if record.get("success")}
        official, score_records = evaluate(predictions, gold)
        scores_by_qid = {row["qid"]: row for row in score_records}
        for record in records:
            scored = scores_by_qid.get(record["qid"], {})
            record["score"] = {"list_em": scored.get("list_em"),
                               "list_f1": scored.get("list_f1"),
                               "extracted_list_em": scored.get("extracted_list_em"),
                               "gold_contained": scored.get("gold_contained")}
        write_jsonl(records_path, records)
        write_jsonl(args.output_dir / f"closedbook_{run_id}_scores.jsonl", score_records)
        write_json(args.output_dir / f"closedbook_{run_id}_predictions.json", predictions)
        summary = {
            "schema_version": "ragbench-closedbook/v1",
            "run_id": run_id, "format": args.format, "started_at": started_at,
            "finished_at": utc_now(), "generation_model": args.model,
            "cases": len(records),
            "errors": sum(1 for record in records if record.get("error")),
            "answer_scores": official,
            "retrieval": None,
            "measurement_seconds": measurement["measurement_seconds"],
            "tasks_per_second": len(records) / measurement["measurement_seconds"]
            if measurement["measurement_seconds"] else 0.0,
            "latency_ms": latency_summary([float(record["latency_ms"]) for record in records]),
            "slo_ms": args.slo_ms,
            "slo_met_rate": (
                sum(1 for record in records if record["latency_ms"] <= args.slo_ms) / len(records)
                if records else 0.0
            ),
        }
    write_json(summary_path, summary)
    write_json(args.output_dir / f"closedbook_{run_id}_manifest.json", {
        "schema_version": "ragbench-closedbook/v1", "run_id": run_id,
        "git_commit": git_commit(PROJECT_ROOT), "started_at": started_at,
        "parameters": {key: str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
        "prompt_template": f"{INSTRUCTION}\\n\\nQuestion: <question>",
        "dataset": str(args.dataset) if args.format == "hotpot" else str(args.bundle),
        "dataset_sha256": sha256_file(
            args.dataset if args.format == "hotpot" else args.bundle / "questions.jsonl"),
        "output": str(records_path),
    })
    print(f"closed-book {args.format}: {len(records)} cases, "
          f"errors={summary['errors']}, {summary['tasks_per_second']:.2f} tasks/s")
    print(f"Results: {summary_path}")
    return 0 if summary["errors"] == 0 else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(run(args))
    except (ValueError, FileExistsError) as exc:
        print(f"error: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
