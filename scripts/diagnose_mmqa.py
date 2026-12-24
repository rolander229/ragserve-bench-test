#!/usr/bin/env python3
"""Run a small MMQA oracle-evidence diagnosis against a vision generation backend."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import sha256_file, write_json, write_jsonl
from src.mmqa_dataset import read_jsonl
from src.mmqa_diagnosis import assemble_evidence, run_diagnosis, select_questions
from src.serving.generation import OpenAICompatibleAdapter


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="Save actual payloads; make no HTTP requests")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--env-file", type=Path, help="Explicitly load backend configuration, e.g. .env")
    parser.add_argument("--api-key-env", default="RAG_GENERATION_API_KEY")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    if args.timeout <= 0 or args.max_tokens < 1:
        parser.error("timeout and max-tokens must be positive")
    config = dict(os.environ)
    if args.env_file:
        from dotenv import dotenv_values
        config = {**dotenv_values(args.env_file), **config}
    base_url = args.base_url or config.get("RAG_GENERATION_BASE_URL")
    model = args.model or config.get("RAG_GENERATION_MODEL")
    if not args.dry_run and (not base_url or not model):
        parser.error("live diagnosis requires --base-url/--model or explicit backend configuration")
    adapter = OpenAICompatibleAdapter(base_url or "http://unconfigured.invalid", model or "unconfigured",
                                      api_key=config.get(args.api_key_env), timeout=args.timeout)
    selected = select_questions(args.bundle, args.per_group)
    resources = {(r["modality"], r["id"]): r for r in read_jsonl(args.bundle / "resources.jsonl")}
    requests = [assemble_evidence(args.bundle, q, g["supporting_context"], resources) for q, g in selected]
    payloads = [{"qid": r["qid"], "evidence": r["evidence"],
                 "payload": adapter.build_payload(query=r["query"], context=r["context"],
                                                   image_urls=r["image_urls"], max_tokens=args.max_tokens)}
                for r in requests]
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / "requests.jsonl", payloads)
    gold = [g for _, g in selected]
    write_jsonl(args.output / "selected_gold.jsonl", gold)
    manifest = {"schema_version": "ragbench-mmqa-diagnosis/v1", "mode": "oracle_supporting_context",
                "dry_run": args.dry_run, "retrieval_evaluated": False, "model": adapter.model,
                "qids": [r["qid"] for r in requests], "per_group": args.per_group,
                "bundle": str(args.bundle.resolve()), "max_tokens": args.max_tokens,
                "timeout_seconds": args.timeout,
                "bundle_files": {f: sha256_file(args.bundle / f) for f in
                                 ("questions.jsonl", "gold.jsonl", "resources.jsonl", "manifest.json")},
                "requests_sha256": sha256_file(args.output / "requests.jsonl")}
    write_json(args.output / "manifest.json", manifest)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "questions": len(requests),
                          "images": sum(len(r["image_urls"]) for r in requests),
                          "output": str(args.output.resolve())}, ensure_ascii=False, indent=2))
        return 0
    started = perf_counter()
    def save_progress(records):
        write_jsonl(args.output / "predictions.jsonl", records)
        last = records[-1]
        print(f"[{len(records)}/{len(requests)}] {last['qid']} "
              f"{'ok' if last['success'] else last['error']} "
              f"{last['latency_ms']:.0f} ms", flush=True)
    summary, predictions, scores = asyncio.run(run_diagnosis(
        requests, gold, adapter, max_tokens=args.max_tokens, on_prediction=save_progress))
    summary["total_measurement_seconds"] = perf_counter() - started
    write_jsonl(args.output / "predictions.jsonl", predictions)
    write_jsonl(args.output / "scores.jsonl", scores)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["successful_requests"] == len(requests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
