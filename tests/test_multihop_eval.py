"""Tests for the multi-hop evaluation loop (metrics and eval-set design)."""

import json
import itertools
from pathlib import Path

import pytest

from src.core.errors import InvalidArgument
from src.multihop_eval import (
    DEFAULT_GATE_TOLERANCES,
    SCORER_VERSION,
    EvalCase,
    evaluate_quality_gate,
    format_gate_report,
    format_table,
    load_cases,
    load_reference_rows,
    mcnemar_exact,
    normalize,
    score_case,
    single_hop_solvable,
    summarize,
    wilson_interval,
)

EVAL_DIR = Path(__file__).resolve().parent.parent / "data/eval"
QUESTIONS = EVAL_DIR / "multihop_questions.jsonl"


def _raw_records() -> list[dict]:
    return [
        json.loads(line)
        for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_load_cases_reads_generated_eval_set():
    cases = load_cases(QUESTIONS)
    assert len(cases) == 12
    assert all(case.question for case in cases)
    assert all(case.bridge_marker and case.answer_marker for case in cases)


def test_eval_cases_reject_empty_markers():
    with pytest.raises(InvalidArgument):
        EvalCase(
            id="x", question="q", gold_answer="", bridge_marker="", answer_marker="m"
        )


def test_corpus_markers_match_their_documents():
    """The generated corpus must literally support the question markers."""
    for record in _raw_records():
        bridge = normalize(
            (EVAL_DIR / "corpus" / record["bridge_document"]).read_text(encoding="utf-8")
        )
        answer = normalize(
            (EVAL_DIR / "corpus" / record["answer_document"]).read_text(encoding="utf-8")
        )
        decoy = normalize(
            (EVAL_DIR / "corpus" / record["decoy_document"]).read_text(encoding="utf-8")
        )

        assert normalize(record["bridge_marker"]) in bridge
        assert normalize(record["answer_marker"]) in answer
        # The decoy binds the same code to a different role: it must not leak
        # the acceptance answer, otherwise the wrong role could resolve it.
        assert normalize(record["answer_marker"]) not in decoy


def test_answer_document_never_mentions_the_project_code():
    """The core two-hop property: hop 1 cannot reach the answer by code alone."""
    for record in _raw_records():
        code = record["question"].split(" ", 1)[0]
        answer = normalize(
            (EVAL_DIR / "corpus" / record["answer_document"]).read_text(encoding="utf-8")
        )
        assert normalize(code) not in answer


def _payload(*texts: str, answer: str = "") -> dict:
    return {
        "answer": answer,
        "citations": [
            {"id": index, "metadata": {"content": text}, "source": f"s{index}"}
            for index, text in enumerate(texts, 1)
        ],
        "hop_trace": [],
    }


def test_score_case_detects_markers_and_answer():
    case = EvalCase(
        id="c1",
        question="q",
        gold_answer="8241",
        bridge_marker=normalize("代号 ZEPHYR-9042 的验收负责人是 林默涵"),
        answer_marker=normalize("林默涵 的内线分机是 8241"),
    )
    payload = _payload(
        "无关内容",
        "代号 ZEPHYR-9042 的验收负责人是 林默涵。",
        "林默涵 的内线分机是 8241。",
        answer="内线分机是 8241。",
    )

    record = score_case(case, payload, max_rounds=2, latency_ms=12.5)

    assert record["bridge_hit"] is True
    assert record["answer_hit"] is True
    assert record["answer_correct"] is True
    assert record["citation_count"] == 3


def test_answer_correct_ignores_markdown_emphasis():
    """A model that bolds the entity answered: presentation is not scored."""
    case = EvalCase(
        id="c1",
        question="q",
        gold_answer=normalize("Chief of Protocol"),
        bridge_marker="b",
        answer_marker="a",
    )
    payload = _payload(
        "无关内容",
        answer="She served as **Chief of Protocol** of the United States.",
    )

    record = score_case(case, payload, max_rounds=1, latency_ms=1.0)

    assert record["answer_correct"] is True


def test_markdown_stripping_never_touches_the_citation_side():
    """Recall stays byte-faithful: a marker carrying ``*`` still needs it."""
    case = EvalCase(
        id="c1",
        question="q",
        gold_answer="",
        bridge_marker=normalize("b**ridge"),
        answer_marker="ignored",
    )
    payload = _payload("b**ridge")

    record = score_case(case, payload, max_rounds=1, latency_ms=1.0)

    assert record["bridge_hit"] is True


def test_score_case_records_raw_artifacts_for_offline_replay():
    """The scorer must be replayable without re-running the gateway."""
    case = EvalCase(
        id="c1",
        question="q",
        gold_answer=normalize("8241"),
        bridge_marker="b",
        answer_marker="a",
    )
    payload = _payload("命中内容", "桥接句", answer="内线分机是 8241。")

    record = score_case(case, payload, max_rounds=1, latency_ms=2.0)

    assert record["scorer_version"] == SCORER_VERSION
    assert record["answer"] == "内线分机是 8241。"
    assert record["citation_texts"] == ["命中内容", "桥接句"]


def test_score_case_keeps_per_hop_calibration_fields():
    case = EvalCase(
        id="c1", question="q", gold_answer="", bridge_marker="b", answer_marker="a"
    )
    payload = _payload("内容")
    payload["hop_trace"] = [
        {"hop": 1, "query": "第一跳查询", "top_rerank_score": 0.31},
        {"hop": 2, "query": "第二跳查询", "top_rerank_score": 0.42},
    ]

    record = score_case(case, payload, max_rounds=2, latency_ms=5.0)

    # L2 thresholds are calibrated from these, so they must survive into the
    # JSONL even though no summary metric consumes them.
    assert record["top_rerank_scores"] == [0.31, 0.42]
    assert record["hop_queries"] == ["第一跳查询", "第二跳查询"]


def test_score_case_reports_misses_and_errors():
    case = EvalCase(
        id="c1", question="q", gold_answer="", bridge_marker="b", answer_marker="a"
    )

    record = score_case(case, None, max_rounds=1, latency_ms=3.0, error="HTTP 503")

    assert record["bridge_hit"] is False
    assert record["answer_hit"] is False
    assert record["answer_correct"] is None
    assert record["error"] == "HTTP 503"


_ids = itertools.count(1)


def _record(max_rounds, *, bridge=True, answer=True, correct=True, **extra) -> dict:
    base = {
        "id": extra.pop("id", f"case-{next(_ids)}"),
        "max_rounds": max_rounds,
        "latency_ms": 10.0,
        "error": None,
        "hops": max_rounds,
        "stop_reasons": ["converged"],
        "planner_degraded": False,
        "bridge_hit": bridge,
        "answer_hit": answer,
        "answer_correct": correct,
    }
    base.update(extra)
    return base


def test_summarize_groups_by_max_rounds():
    records = [
        _record(1, answer=False, correct=False, latency_ms=10.0),
        _record(1, answer=False, correct=False, latency_ms=20.0),
        _record(2, answer=True, correct=True, latency_ms=30.0),
    ]

    summaries = summarize(records)

    assert [row["max_rounds"] for row in summaries] == [1, 2]
    assert summaries[0]["answer_recall"] == 0.0
    assert summaries[1]["answer_recall"] == 1.0
    assert summaries[1]["stop_reasons"] == {"converged": 1}


def test_single_hop_solvable_flags_easy_sets():
    easy = [_record(1, answer=index < 9) for index in range(10)]
    assert single_hop_solvable(easy) == 0.9
    assert single_hop_solvable([]) is None
    assert single_hop_solvable([_record(2)]) is None


def test_answer_accuracy_ignores_cases_without_a_gold_answer():
    records = [
        _record(1, correct=True),
        _record(1, correct=None),
    ]
    assert summarize(records)[0]["answer_accuracy"] == 1.0


def test_format_table_prints_one_row_per_configuration():
    table = format_table(summarize([_record(1), _record(2)]))
    assert "rounds" in table.splitlines()[0]
    assert " err " in table.splitlines()[0]
    assert len(table.splitlines()) == 4


# --- effectiveness gate ---------------------------------------------------


def _gate_row(policy: str = "l2", rounds: int = 2, **overrides) -> dict:
    row = {
        "stop_policy": policy,
        "max_rounds": rounds,
        "cases": 200,
        "errors": 0,
        "scored_cases": 200,
        "answer_coverage": 1.0,
        "error_rate": 0.0,
        "answered_cases": 200,
        "mean_answer_chars": 307.6,
        "bridge_recall": 0.805,
        "answer_recall": 0.795,
        "answer_accuracy": 0.865,
        "avg_hops": 2.0,
    }
    row.update(overrides)
    return row


def _check(config: dict, name: str) -> dict:
    return next(check for check in config["checks"] if check["name"] == name)


def test_gate_passes_when_quality_is_unchanged():
    gate = evaluate_quality_gate([_gate_row()], [_gate_row()])

    assert gate["passed"] is True
    assert gate["configurations"][0]["relative_reference_accuracy"]["ratio"] == 1.0
    assert all(check["status"] == "pass" for check in gate["configurations"][0]["checks"])


def test_gate_absorbs_noise_inside_the_tolerance():
    # 0.85 / 0.865 = 0.9826, just above the 0.98 relative floor.
    gate = evaluate_quality_gate([_gate_row(answer_accuracy=0.85)], [_gate_row()])

    assert gate["passed"] is True
    assert _check(gate["configurations"][0], "answer_accuracy")["status"] == "pass"


def test_gate_fails_when_accuracy_drops_below_the_relative_floor():
    gate = evaluate_quality_gate([_gate_row(answer_accuracy=0.80)], [_gate_row()])

    assert gate["passed"] is False
    relative = gate["configurations"][0]["relative_reference_accuracy"]
    assert relative["ratio"] == pytest.approx(0.9249, abs=1e-3)
    assert relative["passed"] is False


def test_gate_fails_when_fewer_hops_are_used():
    """Buying throughput by skipping a hop must not pass silently."""
    gate = evaluate_quality_gate([_gate_row(avg_hops=1.0)], [_gate_row()])

    assert gate["passed"] is False
    assert _check(gate["configurations"][0], "avg_hops")["status"] == "fail"


def test_gate_fails_when_answers_are_truncated():
    gate = evaluate_quality_gate([_gate_row(mean_answer_chars=20.0)], [_gate_row()])

    assert gate["passed"] is False
    assert _check(gate["configurations"][0], "mean_answer_chars")["status"] == "fail"


def test_gate_warns_on_a_longer_answer_but_still_passes():
    gate = evaluate_quality_gate([_gate_row(mean_answer_chars=900.0)], [_gate_row()])

    assert gate["passed"] is True
    assert _check(gate["configurations"][0], "mean_answer_chars")["status"] == "warn"


def test_gate_fails_when_hard_cases_disappear_from_the_scored_set():
    gate = evaluate_quality_gate(
        [_gate_row(answer_coverage=0.70, error_rate=0.20)], [_gate_row()]
    )

    assert gate["passed"] is False
    assert _check(gate["configurations"][0], "answer_coverage")["status"] == "fail"
    assert _check(gate["configurations"][0], "error_rate")["status"] == "fail"


def test_gate_skips_metrics_the_reference_never_recorded():
    stale = _gate_row()
    for key in ("mean_answer_chars", "answer_coverage", "error_rate"):
        stale.pop(key)

    gate = evaluate_quality_gate([_gate_row()], [stale])

    assert gate["passed"] is True
    assert _check(gate["configurations"][0], "mean_answer_chars")["status"] == "skipped"


def test_gate_tolerance_override_relaxes_the_floor():
    dropped = [_gate_row(answer_accuracy=0.80)]
    assert evaluate_quality_gate(dropped, [_gate_row()])["passed"] is False

    gate = evaluate_quality_gate(
        dropped, [_gate_row()], tolerances={"answer_accuracy": 0.10}
    )

    assert gate["passed"] is True
    assert gate["tolerances"]["answer_accuracy"] == 0.10


def test_gate_rejects_unknown_tolerance_keys():
    with pytest.raises(InvalidArgument):
        evaluate_quality_gate([_gate_row()], [_gate_row()], tolerances={"nope": 0.1})


def test_gate_reports_configurations_without_a_reference_row():
    gate = evaluate_quality_gate([_gate_row(rounds=3)], [_gate_row(rounds=2)])

    assert gate["configurations"] == []
    assert gate["passed"] is None
    assert gate["unmatched"] == [
        {
            "stop_policy": "l2",
            "max_rounds": 3,
            "generation_model": None,
            "reference_configurations": ["l2/2r [model unrecorded]"],
        }
    ]
    assert "no reference row" in format_gate_report(gate)
    assert "effectiveness gate: SKIPPED" in format_gate_report(gate)


def test_gate_treats_another_generation_model_as_a_different_configuration():
    """A model swap must not read as a retrieval/pipeline regression."""
    gate = evaluate_quality_gate(
        [_gate_row(generation_model="qwen3.7-flash", answer_accuracy=0.805)],
        [_gate_row(generation_model="deepseek-chat")],
    )

    assert gate["configurations"] == []
    assert gate["passed"] is None
    assert gate["unmatched"][0]["generation_model"] == "qwen3.7-flash"
    report = format_gate_report(gate)
    assert "l2/2r [qwen3.7-flash]" in report
    assert "reference has: l2/2r [deepseek-chat]" in report


def test_gate_compares_runs_on_the_same_generation_model():
    gate = evaluate_quality_gate(
        [_gate_row(generation_model="deepseek-chat")],
        [_gate_row(generation_model="deepseek-chat")],
    )

    assert gate["passed"] is True
    assert gate["configurations"][0]["generation_model"] == "deepseek-chat"


def test_load_reference_rows_accepts_a_summary_document(tmp_path):
    path = tmp_path / "ref.json"
    path.write_text(json.dumps({"summaries": [_gate_row()]}), encoding="utf-8")
    assert load_reference_rows(path)[0]["answer_accuracy"] == 0.865


def test_load_reference_rows_rescoring_a_records_file(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(
        json.dumps({"id": "c1", "max_rounds": 2, "stop_policy": "l2", "answer": "abcdef",
                    "answer_correct": True, "answer_hit": True, "bridge_hit": True,
                    "error": None, "hops": 2, "stop_reasons": [], "planner_degraded": False,
                    "latency_ms": 5.0}) + "\n",
        encoding="utf-8",
    )
    row = load_reference_rows(path)[0]
    assert row["answer_accuracy"] == 1.0
    assert row["mean_answer_chars"] == 6.0


def test_load_reference_rows_rejects_a_file_without_usable_rows(tmp_path):
    path = tmp_path / "ref.json"
    path.write_text(json.dumps({"summaries": [{"note": "nothing here"}]}), encoding="utf-8")
    with pytest.raises(InvalidArgument):
        load_reference_rows(path)


def test_format_gate_report_shows_the_relative_accuracy_headline():
    report = format_gate_report(evaluate_quality_gate([_gate_row()], [_gate_row()]))
    assert "effectiveness gate: PASS" in report
    assert "relative accuracy" in report


def test_gate_tolerances_cover_every_metric():
    assert set(DEFAULT_GATE_TOLERANCES) == {
        "answer_accuracy", "answer_recall", "bridge_recall", "avg_hops",
        "mean_answer_chars", "error_rate", "answer_coverage",
    }


def test_summarize_reports_answer_length_and_coverage():
    records = [
        _record(1, correct=True),
        _record(1, correct=None),
        _record(1, error="HTTP 503", correct=None),
    ]
    records[0]["answer"] = "abcdefg"
    records[1]["answer"] = "abc"

    row = summarize(records)[0]

    assert row["cases"] == 3
    assert row["scored_cases"] == 1
    assert row["answer_coverage"] == round(1 / 3, 4)
    assert row["error_rate"] == round(1 / 3, 4)
    assert row["answered_cases"] == 2
    assert row["mean_answer_chars"] == 5.0
    assert row["median_answer_chars"] == 5.0


def test_summarize_reports_no_answer_length_when_none_were_recorded():
    """v1 records have no ``answer`` field; that is not 'every answer was empty'."""
    records = [_record(1, correct=True), _record(1, correct=False)]

    row = summarize(records)[0]

    assert row["answered_cases"] == 0
    assert row["mean_answer_chars"] is None
    assert row["median_answer_chars"] is None


def test_summarize_carries_the_generation_model():
    records = [_record(1, correct=True), _record(1, correct=False)]

    assert summarize(records)[0]["generation_model"] is None

    records[0]["generation_model"] = "deepseek-chat"
    records[1]["generation_model"] = "deepseek-chat"
    assert summarize(records)[0]["generation_model"] == "deepseek-chat"

    # A group that mixed models cannot be compared with any single reference.
    records[1]["generation_model"] = "qwen3.7-flash"
    assert summarize(records)[0]["generation_model"] == "deepseek-chat+qwen3.7-flash"


def test_gate_skips_answer_length_when_this_run_recorded_none():
    fresh = _gate_row(mean_answer_chars=None)

    gate = evaluate_quality_gate([fresh], [_gate_row()])

    assert gate["passed"] is True
    skipped = _check(gate["configurations"][0], "mean_answer_chars")
    assert skipped["status"] == "skipped"
    assert skipped["detail"] == "not recorded in this run"


def test_wilson_interval_is_symmetric_and_bounded():
    low, high = wilson_interval(85, 100)
    assert 0.76 < low < 0.78
    assert 0.90 < high < 0.91
    assert wilson_interval(0, 0) == [0.0, 0.0]
    # Degenerate ends stay inside [0, 1] instead of overshooting.
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0


def test_wilson_interval_is_wider_on_small_samples():
    assert (wilson_interval(51, 60)[1] - wilson_interval(51, 60)[0]) > (
        wilson_interval(425, 500)[1] - wilson_interval(425, 500)[0]
    )


def test_summarize_attaches_confidence_intervals():
    row = summarize([_record(1, correct=True), _record(1, correct=False)])[0]
    low, high = row["answer_accuracy_ci95"]
    assert row["answer_accuracy"] == 0.5
    assert low < 0.5 < high
    assert low >= 0.0 and high <= 1.0


def test_mcnemar_ignores_cases_both_agree_on():
    baseline = {"a": True, "b": False, "c": True, "d": False}
    candidate = {"a": True, "b": False, "c": False, "d": True}
    report = mcnemar_exact(baseline, candidate)
    assert report["cases"] == 4
    assert report["both_correct"] == 1
    assert report["discordant"] == 2
    assert report["p_value"] == 1.0
    assert report["significant_95"] is False


def test_mcnemar_flags_a_one_sided_win():
    baseline = {f"q{i}": False for i in range(10)}
    candidate = {f"q{i}": True for i in range(10)}
    report = mcnemar_exact(baseline, candidate)
    assert report["only_candidate_correct"] == 10
    assert report["p_value"] < 0.05
    assert report["significant_95"] is True
    assert report["candidate_advantage"] == 1.0


def test_mcnemar_requires_a_shared_case():
    with pytest.raises(InvalidArgument):
        mcnemar_exact({"a": True}, {"b": True})
