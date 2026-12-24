"""Shared asynchronous load scheduling with client-side monotonic timing."""

from __future__ import annotations

import asyncio
import math
from time import perf_counter
from typing import Any, Awaitable, Callable, Sequence


def validate_load(*, concurrency: int, warmup: int = 0,
                  request_count: int | None = None, load_model: str = "closed-loop",
                  qps: float | None = None, duration_seconds: float | None = None,
                  slo_ms: float | None = None) -> None:
    if concurrency < 1 or warmup < 0:
        raise ValueError("concurrency must be positive and warmup non-negative")
    if request_count is not None and request_count < 1:
        raise ValueError("requests must be positive")
    if load_model not in {"closed-loop", "open-loop"}:
        raise ValueError("unsupported load model")
    for name, value in (("qps", qps), ("duration_seconds", duration_seconds),
                        ("slo_ms", slo_ms)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if load_model == "open-loop" and qps is None:
        raise ValueError("qps is required for open-loop workloads")
    if load_model == "closed-loop" and qps is not None:
        raise ValueError("qps only applies to open-loop workloads")
    if request_count is not None and duration_seconds is not None:
        raise ValueError("choose either requests or duration_seconds")


async def run_async_load(
    items: Sequence[Any], execute: Callable[[Any, int], Awaitable[dict]], *,
    concurrency: int, warmup: int = 0, request_count: int | None = None,
    load_model: str = "closed-loop", qps: float | None = None,
    duration_seconds: float | None = None,
) -> tuple[list[dict], dict[str, float | int]]:
    """Drain every admitted task; measurement includes the drain, not warmup.

    Closed-loop tasks arrive only when a worker is available. Open-loop tasks
    arrive at their planned time, regardless of worker availability. The latter
    includes scheduler lag and semaphore wait in end-to-end latency.
    """
    validate_load(concurrency=concurrency, warmup=warmup,
                  request_count=request_count, load_model=load_model,
                  qps=qps, duration_seconds=duration_seconds)
    if not items:
        raise ValueError("at least one work item is required")
    for index in range(warmup):
        await execute(items[index % len(items)], -index - 1)

    records: list[dict] = []
    start = perf_counter()
    count = request_count if request_count is not None else len(items)
    end = start + duration_seconds if duration_seconds is not None else None
    sequence = 0
    last_arrival = start

    async def invoke(index: int, arrival: float) -> None:
        started = perf_counter()
        try:
            record = await execute(items[index % len(items)], index)
        except Exception as exc:
            record = {"success": False, "error": str(exc) or type(exc).__name__,
                      "error_code": type(exc).__name__,
                      "timed_out": isinstance(exc, (TimeoutError, asyncio.TimeoutError))}
        finished = perf_counter()
        record.update(sequence=index, scheduled_at=arrival, started_at=started,
                      finished_at=finished,
                      queue_wait_ms=max(0.0, (started - arrival) * 1000),
                      request_latency_ms=(finished - started) * 1000,
                      end_to_end_latency_ms=(finished - arrival) * 1000)
        record.setdefault("latency_ms", record["request_latency_ms"])
        records.append(record)

    if load_model == "closed-loop":
        async def worker() -> None:
            nonlocal sequence, last_arrival
            while True:
                now = perf_counter()
                if (end is not None and now >= end) or (end is None and sequence >= count):
                    return
                index = sequence
                sequence += 1
                last_arrival = now
                await invoke(index, now)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    else:
        semaphore = asyncio.Semaphore(concurrency)

        async def queued(index: int, arrival: float) -> None:
            async with semaphore:
                await invoke(index, arrival)

        tasks: list[asyncio.Task] = []
        try:
            while True:
                due = start + sequence / qps
                if (end is not None and due >= end) or (end is None and sequence >= count):
                    break
                await asyncio.sleep(max(0.0, due - perf_counter()))
                if end is not None and perf_counter() >= end:
                    break
                last_arrival = due
                tasks.append(asyncio.create_task(queued(sequence, due)))
                sequence += 1
            if end is not None:
                await asyncio.sleep(max(0.0, end - perf_counter()))
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    finish = perf_counter()
    admission_end = end if end is not None else last_arrival
    return sorted(records, key=lambda row: row["sequence"]), {
        "measurement_seconds": finish - start,
        "arrival_span_seconds": max(0.0, admission_end - start),
        "drain_seconds": max(0.0, finish - admission_end),
        "warmup_requests": warmup,
    }
