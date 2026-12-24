#!/usr/bin/env python3
"""Ingest a prepared MMQA bundle and record resource-to-document mappings.

The registry written by this script is the bridge between MMQA-native resource
IDs and serving document IDs: every table row group stays attached to its
original table, and images keep the source path they were loaded from. Re-runs
resume from an existing registry, verifying that recorded documents are still
ready before skipping them.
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
    default_run_id, git_commit, utc_now, write_json, write_jsonl,
)
from src.load_testing import run_async_load, validate_load
from src.mmqa_ingest import (
    RESOURCE_MODALITIES, build_artifacts, build_registry, document_ready,
    load_registry, merge_registries, plan_summary, registry_records,
    summarize_ingest, upload_artifact, write_registry,
)


async def resume_ready(client, base_url, document_id, *, attempts=3):
    """Verify a recorded document, tolerating transient gateway errors.

    A failed check only costs a re-upload, which the server deduplicates by
    checksum, so an unreachable verification endpoint must not abort the run.
    """
    for attempt in range(attempts):
        try:
            return await document_ready(client, base_url, document_id)
        except httpx.HTTPError as exc:
            if attempt + 1 == attempts:
                print(f"warning: could not verify {document_id} ({exc}); re-uploading",
                      flush=True)
                return False
            await asyncio.sleep(2 * (attempt + 1))
    return False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="Prepared MMQA bundle containing resources.jsonl")
    parser.add_argument("--gateway-url", default="http://localhost:8000")
    parser.add_argument("--registry", type=Path,
                        help="Mapping output; defaults to <bundle>/registry.json")
    parser.add_argument("--output", type=Path,
                        help="Run records; defaults to results/mmqa-ingest-<run-id>")
    parser.add_argument("--modalities", choices=RESOURCE_MODALITIES, nargs="+",
                        default=list(RESOURCE_MODALITIES))
    parser.add_argument("--limit", type=int,
                        help="Ingest only the first N artifacts of the plan")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--poll-interval-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--checkpoint-interval-seconds", type=float, default=30.0,
                        help="Rewrite the registry at most this often while uploading; "
                             "0 rewrites after every artifact, negative disables")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore an existing registry and upload every artifact again")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write the plan and exit without contacting the gateway")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        validate_load(concurrency=args.concurrency)
        for name in ("poll_interval_seconds", "timeout_seconds"):
            value = getattr(args, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name.replace('_', '-')} must be finite and positive")
        if not math.isfinite(args.checkpoint_interval_seconds):
            raise ValueError("checkpoint-interval-seconds must be finite")
        if args.limit is not None and args.limit < 1:
            raise ValueError("limit must be positive")
        if not args.bundle.is_dir():
            raise ValueError(f"bundle directory does not exist: {args.bundle}")
    except ValueError as exc:
        parser.error(str(exc))
    args.registry = args.registry or args.bundle / "registry.json"
    return args


async def run(args) -> int:
    artifacts = build_artifacts(args.bundle, modalities=tuple(args.modalities))
    if args.limit is not None:
        artifacts = artifacts[: args.limit]
    if not artifacts:
        raise ValueError("no artifacts matched the selected modalities")
    run_id = args.run_id or default_run_id()
    output = args.output or PROJECT_ROOT / "results" / f"mmqa-ingest-{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    registry_path = args.registry if args.registry.is_absolute() else PROJECT_ROOT / args.registry
    started_at = utc_now()
    base_url = args.gateway_url.rstrip("/")

    if args.dry_run:
        write_json(output / "plan.json", {
            "bundle": str(args.bundle.resolve()), "modalities": list(args.modalities),
            "limit": args.limit, "summary": plan_summary(artifacts),
            "artifacts": [{"resource_id": artifact.resource_id, "modality": artifact.modality,
                           "path": artifact.source, "filename": artifact.filename,
                           "sha256": artifact.sha256, "byte_size": artifact.byte_size}
                          for artifact in artifacts],
        })
        print(json.dumps(plan_summary(artifacts), ensure_ascii=False, indent=2))
        print(f"Plan: {output / 'plan.json'}")
        return 0

    previous = None if args.fresh else load_registry(registry_path)
    if previous and previous.get("bundle", {}).get("path") != str(args.bundle.resolve()):
        raise ValueError(f"{registry_path} belongs to {previous['bundle'].get('path')}; "
                         "use --fresh to replace it")
    stored_records = registry_records(previous) if previous else {}
    records: dict[str, dict] = {}
    measurement = {"measurement_seconds": 0.0}
    # trust_env=False bypasses the host's system proxy, which otherwise
    # intercepts the private-network gateway URL and returns 503s.
    async with httpx.AsyncClient(timeout=args.timeout_seconds, trust_env=False, limits=httpx.Limits(
            max_connections=args.concurrency, max_keepalive_connections=args.concurrency)) as client:
        # Images dominate a full run and can take hours; rewrite the registry
        # periodically so an interrupted run resumes instead of re-uploading.
        checkpoint_at = perf_counter()

        def write_checkpoint() -> None:
            partial = build_registry(bundle=args.bundle, gateway_url=args.gateway_url,
                                     artifacts=artifacts, records=records,
                                     require_complete=False)
            if previous:
                partial = merge_registries(previous, partial)
            write_registry(registry_path, partial)

        pending = []
        for artifact in artifacts:
            stored = stored_records.get(artifact.key)
            if stored and stored.get("success") and stored.get("document_id"):
                if await resume_ready(client, base_url, stored["document_id"]):
                    records[artifact.key] = {**stored, "resumed": True}
                    print(f"resumed {artifact.filename}", flush=True)
                    continue
            pending.append(artifact)
        if pending:
            async def execute(artifact, sequence):
                nonlocal checkpoint_at
                record = await upload_artifact(
                    client, artifact, base_url=base_url,
                    poll_interval_seconds=args.poll_interval_seconds,
                    timeout_seconds=args.timeout_seconds)
                print(f"{'ok' if record['success'] else 'failed'} {artifact.filename} "
                      f"{record.get('document_id')} {record['elapsed_ms']:.0f}ms", flush=True)
                records[record["key"]] = record
                if (args.checkpoint_interval_seconds >= 0
                        and perf_counter() - checkpoint_at >= args.checkpoint_interval_seconds):
                    checkpoint_at = perf_counter()
                    try:
                        write_checkpoint()
                    except (OSError, ValueError) as exc:
                        # A failed checkpoint must not turn a good upload into a
                        # recorded failure; the final write still runs.
                        print(f"warning: checkpoint failed ({exc})", flush=True)
                return record

            uploaded, measurement = await run_async_load(pending, execute,
                                                         concurrency=args.concurrency)
            records.update({record["key"]: record for record in uploaded})

    registry = build_registry(bundle=args.bundle, gateway_url=args.gateway_url,
                              artifacts=artifacts, records=records)
    if previous:
        registry = merge_registries(previous, registry)
    write_registry(registry_path, registry)
    ordered = [records[artifact.key] for artifact in artifacts]
    summary = summarize_ingest(ordered)
    summary.update(
        run_id=run_id, started_at=started_at, finished_at=utc_now(),
        measurement_seconds=measurement["measurement_seconds"],
        artifacts_per_second=(summary["successful_artifacts"] / measurement["measurement_seconds"]
                              if measurement["measurement_seconds"] else 0.0),
        registry=str(registry_path), registry_counts=registry["counts"],
        entries_this_run=len(artifacts),
    )
    write_jsonl(output / "requests.jsonl", ordered)
    write_json(output / "summary.json", summary)
    write_json(output / "manifest.json", {
        "schema_version": "ragbench-mmqa-ingest/v1", "run_id": run_id,
        "git_commit": git_commit(PROJECT_ROOT), "started_at": started_at,
        "registry": str(registry_path),
        "parameters": {key: [str(value) for value in item] if isinstance(item, list)
                       else str(item) if isinstance(item, Path) else item
                       for key, item in vars(args).items()},
        "artifacts": [{"resource_id": artifact.resource_id, "modality": artifact.modality,
                       "path": artifact.source, "filename": artifact.filename,
                       "sha256": artifact.sha256, "byte_size": artifact.byte_size}
                      for artifact in artifacts],
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Registry: {registry_path}")
    print(f"Results: {output}")
    return 0 if summary["failed_artifacts"] == 0 else 1


def main(argv=None) -> int:
    return asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
