"""Tests for reproducible benchmark result bundles."""

import json
from unittest.mock import patch

import httpx
import pytest

from src.benchmarking import (
    latency_summary,
    sha256_file,
    summarize_requests,
    validate_benchmark_sizes,
    write_json,
    write_jsonl,
)


def test_gateway_failure_preserves_server_timing():
    from scripts.benchmark import WorkItem, run_gateway_query

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            return httpx.Response(
                504,
                json={
                    "detail": {
                        "code": "retrieval_timeout",
                        "message": "retrieval stage timed out",
                        "retryable": True,
                        "timings_ms": {"embedding": 3.0, "retrieval": 8.0},
                        "backend_timings_ms": {"retrieval.rpc": 7.0},
                        "backend_errors": [
                            {"operation": "retrieval.rpc", "code": "retrieval_timeout"}
                        ],
                    },
                    "request_id": "server-request",
                    "trace_id": "server-trace",
                },
                request=httpx.Request("POST", "http://gateway/api/v1/query/text"),
            )

    item = WorkItem(0, {"index": 3, "question": "question"}, "text")
    with patch("scripts.benchmark.httpx.Client", return_value=FakeClient()):
        record = run_gateway_query(
            base_url="http://gateway",
            endpoint="retrieval",
            item=item,
            request_id="client-request",
            top_k=5,
        )

    assert record["success"] is False
    assert record["request_id"] == "server-request"
    assert record["trace_id"] == "server-trace"
    assert record["timings_ms"]["retrieval"] == 8.0
    assert record["backend_timings_ms"]["retrieval.rpc"] == 7.0
    assert record["error_code"] == "retrieval_timeout"


def test_gateway_rag_metrics_use_final_citations():
    from scripts.benchmark import WorkItem, run_gateway_query

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            return httpx.Response(
                200,
                json={
                    "request_id": "server-request",
                    "trace_id": "server-trace",
                    "answer": "answer",
                    "citations": [
                        {"metadata": {"index": 3}},
                    ],
                    "candidates": [
                        {"metadata": {"index": 99}},
                    ],
                },
                request=httpx.Request("POST", "http://gateway/api/v1/queries"),
            )

    item = WorkItem(0, {"index": 3, "question": "question"}, "text")
    with patch("scripts.benchmark.httpx.Client", return_value=FakeClient()):
        record = run_gateway_query(
            base_url="http://gateway",
            endpoint="rag",
            item=item,
            request_id="client-request",
            top_k=1,
        )

    assert record["success"] is True
    assert record["retrieved_indices"] == [3]
    assert record["hit"] is True


def test_query_input_wraps_invalid_image_as_domain_error():
    from scripts.benchmark import query_input
    from src.core.errors import InvalidArgument

    with pytest.raises(InvalidArgument, match="image is invalid"):
        query_input({"image": {"bytes": b"not-an-image"}}, "image")


def test_latency_summary_empty():
    assert latency_summary([]) == {
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
    }


def test_summary_includes_recall_latency_and_resources():
    records = [
        {
            "modality": "text",
            "success": True,
            "hit": True,
            "latency_ms": 10.0,
        },
        {
            "modality": "text",
            "success": False,
            "hit": False,
            "latency_ms": 20.0,
        },
    ]

    summary = summarize_requests(
        records,
        eval_samples=2,
        top_k=5,
        online_seconds=2.0,
        startup_seconds=3.0,
        usage_before={"process_cpu_seconds": 1.0, "peak_rss_bytes": 100.0},
        usage_after={"process_cpu_seconds": 2.5, "peak_rss_bytes": 200.0},
    )

    assert summary["requests"] == 2
    assert summary["success_rate"] == 0.5
    assert summary["throughput_requests_per_second"] == 1.0
    assert summary["p50_ms"] == 15.0
    assert summary["modalities"]["text"]["recall_at_5"] == 0.5
    assert summary["resource_usage"]["process_cpu_seconds"] == 1.5
    assert summary["resource_usage"]["peak_rss_bytes"] == 200.0


def test_writers_and_checksum_are_deterministic(tmp_path):
    json_path = tmp_path / "summary.json"
    jsonl_path = tmp_path / "requests.jsonl"
    value = {"hello": "世界", "count": 2}
    records = [{"id": 1}, {"id": 2}]

    write_json(json_path, value)
    write_jsonl(jsonl_path, records)

    assert json.loads(json_path.read_text(encoding="utf-8")) == value
    assert [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ] == records
    assert sha256_file(json_path) == sha256_file(json_path)


def test_validate_args_rejects_eval_larger_than_samples():
    with pytest.raises(ValueError, match="cannot exceed"):
        validate_benchmark_sizes(samples=1, eval_samples=2, top_k=5)


def test_sync_benchmark_records_client_queue_and_shared_slo_summary():
    from scripts.benchmark import WorkItem, _invoke

    item = WorkItem(0, {"index": 3, "question": "q"}, "text")
    with patch("scripts.benchmark.time.perf_counter", side_effect=[2.0, 2.01]):
        row = _invoke(lambda *_: {"success": True, "latency_ms": 10},
                      item, 0, "run", scheduled_at=1.0)
    assert row["queue_wait_ms"] == 1000
    assert row["end_to_end_latency_ms"] == pytest.approx(1010)
    assert row["request_latency_ms"] == pytest.approx(10)
    summary = summarize_requests(
        [row], eval_samples=1, top_k=5, online_seconds=2, startup_seconds=0,
        usage_before={"process_cpu_seconds": 0, "peak_rss_bytes": 0},
        usage_after={"process_cpu_seconds": 0, "peak_rss_bytes": 0}, slo_ms=100,
    )
    assert summary["successful_tasks_per_second"] == 0.5
    assert summary["slo_goodput_tasks_per_second"] == 0
