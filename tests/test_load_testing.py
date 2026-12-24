"""Check throughput denominators, client backlog and SLO accounting."""

import asyncio

import pytest

from src.benchmarking import performance_summary
from src.load_testing import run_async_load, validate_load


def test_goodput_excludes_failures_and_client_backlog():
    records = [
        {"success": True, "request_latency_ms": 10, "queue_wait_ms": 0, "end_to_end_latency_ms": 10},
        {"success": True, "request_latency_ms": 10, "queue_wait_ms": 100, "end_to_end_latency_ms": 110},
        {"success": False, "request_latency_ms": 1, "queue_wait_ms": 0, "end_to_end_latency_ms": 1,
         "error": {"code": "retrieval_timeout"}},
    ]
    summary = performance_summary(records, measurement_seconds=2, slo_ms=50)
    assert summary["successful_tasks_per_second"] == 1
    assert summary["attempted_tasks_per_second"] == 1.5
    assert summary["slo_goodput_tasks_per_second"] == 0.5
    assert summary["slo_compliance_rate"] == pytest.approx(1 / 3)
    assert summary["timeout_rate"] == pytest.approx(1 / 3)
    assert summary["client_queue_wait_ms"]["p99_ms"] > 90


def test_legacy_latency_cannot_be_used_to_invent_goodput():
    summary = performance_summary([{"success": True, "latency_ms": 10}],
                                  measurement_seconds=1, slo_ms=50)
    assert summary["slo_goodput_tasks_per_second"] is None
    assert summary["end_to_end_latency_ms"]["requests"] == 0


@pytest.mark.asyncio
async def test_open_loop_records_wait_and_drains_all_tasks():
    active = 0
    maximum = 0

    async def execute(item, sequence):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.02)
        active -= 1
        return {"success": sequence != 2, "error": "failed" if sequence == 2 else None}

    rows, timing = await run_async_load(["q"], execute, concurrency=1,
                                      request_count=3, load_model="open-loop", qps=1000)
    assert maximum == 1
    assert len(rows) == 3
    assert rows[-1]["queue_wait_ms"] > 10
    assert rows[-1]["end_to_end_latency_ms"] > rows[-1]["request_latency_ms"]
    assert timing["measurement_seconds"] >= 0.06
    assert timing["drain_seconds"] > 0.04


@pytest.mark.asyncio
async def test_closed_loop_warmup_and_request_repetition():
    calls = []

    async def execute(item, sequence):
        calls.append((item, sequence))
        await asyncio.sleep(0)
        return {"success": True}

    rows, timing = await run_async_load(["a", "b"], execute, concurrency=2,
                                      warmup=2, request_count=3)
    assert calls[:2] == [("a", -1), ("b", -2)]
    assert len(rows) == 3
    assert timing["warmup_requests"] == 2
    assert all(row["queue_wait_ms"] < 1 for row in rows)


@pytest.mark.asyncio
async def test_duration_open_loop_measurement_includes_arrival_window():
    async def execute(item, sequence):
        return {"success": True}

    rows, timing = await run_async_load([1], execute, concurrency=1,
                                      load_model="open-loop", qps=10, duration_seconds=0.025)
    assert len(rows) == 1
    assert timing["measurement_seconds"] >= 0.025
    assert timing["arrival_span_seconds"] == pytest.approx(0.025)


@pytest.mark.parametrize("kwargs", [
    {"concurrency": 0}, {"concurrency": 1, "slo_ms": float("nan")},
    {"concurrency": 1, "load_model": "open-loop"},
    {"concurrency": 1, "request_count": 2, "duration_seconds": 1},
    {"concurrency": 1, "qps": 3},
])
def test_invalid_load_is_rejected(kwargs):
    with pytest.raises(ValueError):
        validate_load(**kwargs)
