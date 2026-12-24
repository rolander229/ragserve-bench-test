import asyncio
import json

import httpx
import pytest

from scripts import eval_multihop
from src.core.errors import InvalidArgument


@pytest.mark.asyncio
async def test_configurations_run_independently_and_warmup_is_excluded(tmp_path, monkeypatch):
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(json.dumps({"id": "q", "question": "q", "gold_answer": "a",
                                   "bridge_marker": "b", "answer_marker": "a"}) + "\n")
    active = set()
    calls = []

    async def query(client, **kwargs):
        config = (kwargs["stop_policy"], kwargs["max_rounds"])
        assert not active or active == {config}
        active.add(config)
        calls.append(config)
        await asyncio.sleep(0.001)
        active.discard(config)
        return {"answer": "a", "citations": [], "hop_trace": []}, 1.0, None

    monkeypatch.setattr(eval_multihop, "_query", query)
    args = eval_multihop.parse_args([
        "--dataset", str(dataset), "--output-dir", str(tmp_path), "--run-id", "test",
        "--max-rounds", "1", "2", "--stop-policies", "l1", "l2",
        "--warmup", "1", "--requests", "2", "--concurrency", "1", "--slo-ms", "1000",
    ])
    assert await eval_multihop.run(args) == 0
    assert calls == [(policy, rounds) for policy in ("l1", "l2") for rounds in (1, 2) for _ in range(3)]
    summary = json.loads((tmp_path / "multihop_test_summary.json").read_text())
    assert len(summary["summaries"]) == 4
    for row in summary["summaries"]:
        assert row["cases"] == row["successful_tasks"] == 2
        assert row["error_rate"] == 0
        assert row["warmup_requests"] == 1
        assert row["successful_tasks_per_second"] == pytest.approx(2 / row["measurement_seconds"])
        assert row["latency_p99_ms"] == 1
    assert len((tmp_path / "multihop_test.jsonl").read_text().splitlines()) == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [[], {"answer": 1}, {"answer": "a", "citations": [None]}])
async def test_malformed_gateway_response_is_a_failed_task(body):
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=body)
    )) as client:
        payload, latency, error = await eval_multihop._query(
            client, url="http://gateway/api/v1/queries", question="q",
            max_rounds=1, stop_policy="l1", top_k=5, timeout_ms=1000,
        )
    assert payload is None and error is not None


@pytest.mark.asyncio
async def test_http_failure_is_counted_without_affecting_successful_quality_denominator(tmp_path, monkeypatch):
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(json.dumps({"id": "q", "question": "q", "gold_answer": "a",
                                   "bridge_marker": "b", "answer_marker": "a"}) + "\n")
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 2:
            return httpx.Response(504, json={"detail": {"code": "deadline_exceeded"}})
        return httpx.Response(200, json={"answer": "a", "citations": [], "hop_trace": []})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(eval_multihop.httpx, "AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    args = eval_multihop.parse_args([
        "--dataset", str(dataset), "--output-dir", str(tmp_path), "--run-id", "failure",
        "--max-rounds", "1", "--requests", "2", "--concurrency", "1", "--slo-ms", "1000",
    ])
    await eval_multihop.run(args)
    row = json.loads((tmp_path / "multihop_failure_summary.json").read_text())["summaries"][0]
    assert row["successful_tasks"] == row["failed_tasks"] == 1
    assert row["error_rate"] == row["timeout_rate"] == 0.5
    assert row["answer_accuracy"] == 1
    assert row["slo_compliant_tasks"] == 1
    assert row["slo_compliance_rate"] == 0.5
    assert row["successful_tasks_per_second"] == pytest.approx(1 / row["measurement_seconds"])


def _gate_dataset(tmp_path):
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(json.dumps(
        {"id": "q", "question": "q", "gold_answer": "a", "bridge_marker": "b",
         "answer_marker": "a"}
    ) + "\n")
    return dataset


@pytest.mark.asyncio
async def test_reference_gate_accepts_a_repeat_run_and_fails_a_quality_drop(tmp_path, monkeypatch):
    dataset = _gate_dataset(tmp_path)
    answer = {"text": "a"}

    async def query(client, **kwargs):
        return {"answer": answer["text"], "citations": [], "hop_trace": []}, 1.0, None

    monkeypatch.setattr(eval_multihop, "_query", query)

    def args(run_id, *extra):
        return eval_multihop.parse_args([
            "--dataset", str(dataset), "--output-dir", str(tmp_path), "--run-id", run_id,
            "--max-rounds", "1", "--requests", "1", "--concurrency", "1",
            "--slo-ms", "1000", *extra,
        ])

    assert await eval_multihop.run(args("base")) == 0
    reference = str(tmp_path / "multihop_base_summary.json")

    # Same quality: the gate passes and the verdict is recorded in the summary.
    assert await eval_multihop.run(args("repeat", "--reference", reference)) == 0
    gate = json.loads((tmp_path / "multihop_repeat_summary.json").read_text())["quality_gate"]
    assert gate["passed"] is True
    assert gate["configurations"][0]["relative_reference_accuracy"]["ratio"] == 1.0

    # Accuracy collapses: the run keeps its files but fails the gate.
    answer["text"] = "wrong"
    assert await eval_multihop.run(args("dropped", "--reference", reference)) == 1
    dropped = json.loads((tmp_path / "multihop_dropped_summary.json").read_text())
    assert dropped["quality_gate"]["passed"] is False
    assert dropped["summaries"][0]["answer_accuracy"] == 0.0

    # --no-gate keeps the same result on disk but never fails the job.
    assert await eval_multihop.run(
        args("warned", "--reference", reference, "--no-gate")
    ) == 0

    # A reference row for a different configuration is reported, never failed.
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"summaries": [
        {"stop_policy": "l3", "max_rounds": 3, "answer_accuracy": 0.9}
    ]}))
    assert await eval_multihop.run(args("unmatched", "--reference", str(other))) == 0
    unmatched = json.loads((tmp_path / "multihop_unmatched_summary.json").read_text())
    assert unmatched["quality_gate"]["passed"] is None


@pytest.mark.asyncio
async def test_gate_accepts_a_reference_rebuilt_from_a_records_file(tmp_path, monkeypatch):
    dataset = _gate_dataset(tmp_path)

    async def query(client, **kwargs):
        return {"answer": "a", "citations": [], "hop_trace": []}, 1.0, None

    monkeypatch.setattr(eval_multihop, "_query", query)
    base = eval_multihop.parse_args([
        "--dataset", str(dataset), "--output-dir", str(tmp_path), "--run-id", "records",
        "--max-rounds", "1", "--requests", "1", "--concurrency", "1",
    ])
    assert await eval_multihop.run(base) == 0

    args = eval_multihop.parse_args([
        "--dataset", str(dataset), "--output-dir", str(tmp_path), "--run-id", "from-records",
        "--max-rounds", "1", "--requests", "1", "--concurrency", "1",
        "--reference", str(tmp_path / "multihop_records.jsonl"),
    ])
    assert await eval_multihop.run(args) == 0
    gate = json.loads((tmp_path / "multihop_from-records_summary.json").read_text())["quality_gate"]
    assert gate["passed"] is True


def test_gate_arguments_are_validated_before_any_request():
    with pytest.raises(SystemExit):
        eval_multihop.parse_args(["--gate-tolerance", "bogus=0.1"])
    with pytest.raises(SystemExit):
        eval_multihop.parse_args(["--gate-tolerance", "answer_accuracy=not-a-number"])
    with pytest.raises(SystemExit):
        eval_multihop.parse_args(["--gate-tolerance", "answer_accuracy=2"])
    with pytest.raises(SystemExit):
        eval_multihop.parse_args(["--reference", "/nonexistent/reference.json"])


@pytest.mark.asyncio
async def test_replay_rebuilds_the_summary_without_touching_the_gateway(tmp_path, monkeypatch):
    dataset = _gate_dataset(tmp_path)

    async def query(client, **kwargs):
        return {"answer": "a", "citations": [], "hop_trace": []}, 1.0, None

    monkeypatch.setattr(eval_multihop, "_query", query)
    live = eval_multihop.parse_args([
        "--dataset", str(dataset), "--output-dir", str(tmp_path), "--run-id", "live",
        "--max-rounds", "1", "--requests", "1", "--concurrency", "1",
    ])
    assert await eval_multihop.run(live) == 0

    def explode(*args, **kwargs):
        raise AssertionError("replay must not touch the gateway")

    monkeypatch.setattr(eval_multihop, "_query", explode)
    monkeypatch.setattr(eval_multihop.httpx, "AsyncClient", explode)

    args = eval_multihop.parse_args([
        "--replay", str(tmp_path / "multihop_live.jsonl"),
        "--reference", str(tmp_path / "multihop_live_summary.json"),
        "--output-dir", str(tmp_path), "--run-id", "replayed",
    ])
    assert await eval_multihop.run(args) == 0

    summary = json.loads((tmp_path / "multihop_replayed_summary.json").read_text())
    assert summary["quality_only"] is True
    assert summary["replayed_from"].endswith("multihop_live.jsonl")
    assert summary["source_scorer_versions"] == [eval_multihop.SCORER_VERSION]
    assert summary["quality_gate"]["passed"] is True
    assert summary["summaries"][0]["answer_accuracy"] == 1.0
    # A replay never re-emits the raw records it read.
    assert not (tmp_path / "multihop_replayed.jsonl").exists()

    # The gate still fails a replay whose quality is off the reference.
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({"summaries": [
        {"stop_policy": "l1", "max_rounds": 1, "answer_accuracy": 1.0,
         "mean_answer_chars": 100.0}
    ]}))
    failing = eval_multihop.parse_args([
        "--replay", str(tmp_path / "multihop_live.jsonl"),
        "--reference", str(strict),
        "--output-dir", str(tmp_path), "--run-id", "replayed-strict",
    ])
    assert await eval_multihop.run(failing) == 1
    assert json.loads(
        (tmp_path / "multihop_replayed-strict_summary.json").read_text()
    )["quality_gate"]["passed"] is False


def test_replay_rejects_a_file_that_is_not_a_records_jsonl(tmp_path):
    junk = tmp_path / "junk.jsonl"
    junk.write_text('{"note": "not a record"}\n')
    args = eval_multihop.parse_args(["--replay", str(junk), "--output-dir", str(tmp_path)])
    with pytest.raises(InvalidArgument):
        asyncio.run(eval_multihop.run(args))

    with pytest.raises(SystemExit):
        eval_multihop.parse_args(["--replay", str(tmp_path / "does-not-exist.jsonl")])
