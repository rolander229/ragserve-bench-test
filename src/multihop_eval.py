"""Pure scoring helpers for the multi-hop evaluation loop.

Kept transport-free so the metric logic can be unit-tested without a gateway,
an embedding model, or a vector store.  ``scripts/eval_multihop.py`` owns the
HTTP side and imports everything here.

``SCORER_VERSION`` is part of every record: results produced by different
scoring rules must never be compared without noticing the difference.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

from .benchmarking import latency_summary
from .core.errors import InvalidArgument


# Bumping this means the numbers move.  Version 2 strips Markdown from the
# *generated answer* before matching: a model that replies ``**Chief of
# Protocol**`` answered correctly, and presentation must not be scored.
SCORER_VERSION = "2"

# Inline Markdown a generator may wrap an entity in.  Only the prediction side
# is cleaned: gold answers and corpus text never carry these markers, and
# stripping the citation side would silently widen the retrieval metrics.
_MARKDOWN_MARKERS = re.compile(r"[*_`>#]")


def normalize(text: Any) -> str:
    """Case- and whitespace-insensitive form used for marker matching."""
    return "".join(str(text or "").lower().split())


def strip_markdown(text: Any) -> str:
    """Drop inline formatting markers so presentation is never scored."""
    return _MARKDOWN_MARKERS.sub("", str(text or ""))


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    gold_answer: str
    bridge_marker: str
    answer_marker: str

    def __post_init__(self) -> None:
        for name in ("id", "question", "bridge_marker", "answer_marker"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise InvalidArgument(f"EvalCase {name} must be a non-empty string")


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load and validate a JSONL question set."""
    cases: list[EvalCase] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError as exc:
            raise InvalidArgument(f"{path}:{line_number} is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise InvalidArgument(f"{path}:{line_number} must be a JSON object")
        try:
            cases.append(
                EvalCase(
                    id=str(payload["id"]),
                    question=str(payload["question"]),
                    gold_answer=normalize(payload.get("gold_answer", "")),
                    bridge_marker=normalize(payload["bridge_marker"]),
                    answer_marker=normalize(payload["answer_marker"]),
                )
            )
        except KeyError as exc:
            raise InvalidArgument(f"{path}:{line_number} is missing {exc}") from exc
    if not cases:
        raise InvalidArgument(f"{path} contains no evaluation cases")
    return cases


def citation_text(citation: dict[str, Any]) -> str:
    """Best-effort original text for one citation from the gateway payload."""
    metadata = citation.get("metadata")
    if isinstance(metadata, dict):
        for key in ("content", "derived_text", "transcript", "asr", "caption", "ocr"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return str(citation.get("source") or "")


def score_case(
    case: EvalCase,
    payload: dict[str, Any] | None,
    *,
    max_rounds: int,
    latency_ms: float,
    stop_policy: str = "l1",
    error: str | None = None,
) -> dict[str, Any]:
    """Turn one gateway response into one comparable record."""
    payload = payload or {}
    citations = payload.get("citations") or []
    hop_trace = payload.get("hop_trace") or []
    citation_texts = [citation_text(item) for item in citations]
    texts = [normalize(text) for text in citation_texts]
    raw_answer = payload.get("answer")
    record: dict[str, Any] = {
        "id": case.id,
        "scorer_version": SCORER_VERSION,
        "question": case.question,
        "max_rounds": max_rounds,
        "stop_policy": stop_policy,
        "latency_ms": float(latency_ms),
        "error": error,
        "hops": len(hop_trace),
        "stop_reasons": [
            entry.get("stop_reason") for entry in hop_trace if entry.get("stop_reason")
        ],
        "planner_degraded": any(
            bool(entry.get("planner_degraded")) for entry in hop_trace
        ),
        "citation_count": len(citations),
        # Raw artifacts, kept so a scoring change can be replayed offline
        # instead of forcing another live run against the gateway.
        "answer": raw_answer if isinstance(raw_answer, str) else None,
        "citation_texts": citation_texts,
        "bridge_hit": any(case.bridge_marker in text for text in texts),
        "answer_hit": any(case.answer_marker in text for text in texts),
        # Per-hop detail.  ``top_rerank_scores`` is the calibration input for
        # the L2 thresholds (see docs/IMPLEMENTED_ARCHITECTURE.md §6.1);
        # ``hop_queries`` is what the planner actually rewrote each hop into.
        "top_rerank_scores": [
            entry.get("top_rerank_score") for entry in hop_trace
        ],
        "hop_queries": [entry.get("query") for entry in hop_trace],
    }
    if case.gold_answer:
        record["answer_correct"] = case.gold_answer in normalize(
            strip_markdown(raw_answer)
        )
    else:
        record["answer_correct"] = None
    return record


def _rate(records: Iterable[dict[str, Any]], key: str) -> float:
    values = [bool(record.get(key)) for record in records]
    return round(sum(values) / len(values), 4) if values else 0.0


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
    """Wilson score interval for a binomial proportion (95% at z=1.96).

    Preferred over the normal approximation on the sample sizes here: 500
    HotpotQA questions put the accuracy near 0.85 (fine either way), but MMQA
    dev60 has 60 cases and per-group splits fall to ~10, where the normal
    interval leaves [0, 1] and would overstate precision.
    """
    if total <= 0:
        return [0.0, 0.0]
    if successes < 0 or successes > total:
        raise InvalidArgument("successes must be within [0, total]")
    phat = successes / total
    denominator = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denominator
    margin = (
        z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    ) / denominator
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def _rate_ci(records: Sequence[dict[str, Any]], key: str) -> tuple[float, list[float]]:
    """Rate plus its 95% Wilson interval over the records that carry the key."""
    values = [bool(record.get(key)) for record in records]
    if not values:
        return 0.0, [0.0, 0.0]
    return round(sum(values) / len(values), 4), wilson_interval(sum(values), len(values))


def mcnemar_exact(
    baseline: Mapping[str, bool], candidate: Mapping[str, bool]
) -> dict[str, Any]:
    """Paired comparison of two configurations over the same cases.

    Absolute accuracy deltas between two runs are dominated by which questions
    happened to be sampled; the paired test throws that away and only looks at
    the cases where the two configurations disagree.  Exact two-sided binomial
    p-value on the discordant pairs (no chi-square approximation: the counts
    here are small).
    """
    shared = sorted(set(baseline) & set(candidate))
    if not shared:
        raise InvalidArgument("paired comparison needs at least one shared case")
    both = sum(1 for key in shared if baseline[key] and candidate[key])
    only_baseline = sum(1 for key in shared if baseline[key] and not candidate[key])
    only_candidate = sum(1 for key in shared if candidate[key] and not baseline[key])
    neither = len(shared) - both - only_baseline - only_candidate
    discordant = only_baseline + only_candidate
    if discordant == 0:
        p_value = 1.0
    else:
        smaller = min(only_baseline, only_candidate)
        tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2 ** discordant)
        p_value = min(1.0, 2 * tail)
    return {
        "cases": len(shared),
        "baseline_correct": both + only_baseline,
        "candidate_correct": both + only_candidate,
        "both_correct": both,
        "only_baseline_correct": only_baseline,
        "only_candidate_correct": only_candidate,
        "neither_correct": neither,
        "discordant": discordant,
        "p_value": round(p_value, 6),
        "significant_95": p_value < 0.05,
        # Whether the candidate is ahead on the discordant pairs.
        "candidate_advantage": (
            (only_candidate - only_baseline) / discordant if discordant else 0.0
        ),
    }


def summarize(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate records into one row per (``stop_policy``, ``max_rounds``)."""
    groups = sorted(
        {
            (str(record.get("stop_policy", "l1")), int(record["max_rounds"]))
            for record in records
        }
    )
    summaries: list[dict[str, Any]] = []
    for policy, rounds in groups:
        group = [
            record
            for record in records
            if str(record.get("stop_policy", "l1")) == policy
            and int(record["max_rounds"]) == rounds
        ]
        successful = [record for record in group if not record.get("error")]
        scored = [
            record for record in successful if record.get("answer_correct") is not None
        ]
        answers = [
            record["answer"]
            for record in successful
            if isinstance(record.get("answer"), str)
        ]
        answer_chars = sorted(len(answer) for answer in answers)
        stop_reasons: dict[str, int] = {}
        for record in successful:
            for reason in record.get("stop_reasons", []):
                stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
        latencies = [float(record["latency_ms"]) for record in group]
        latency = latency_summary(latencies)
        # The answer model is part of the measured system, not a detail: a
        # cheaper model moves every quality metric while retrieval stays
        # untouched.  Carry it so the gate can tell the two apart.
        models = sorted(
            {
                str(record["generation_model"])
                for record in group
                if isinstance(record.get("generation_model"), str)
                and str(record["generation_model"]).strip()
            }
        )
        summaries.append(
            {
                "stop_policy": policy,
                "max_rounds": rounds,
                # ``None`` when the run predates the field; ``a+b`` when a group
                # mixed models, which is itself a configuration error.
                "generation_model": (
                    models[0] if len(models) == 1 else ("+".join(models) or None)
                ),
                "cases": len(group),
                "errors": len(group) - len(successful),
                # Gate inputs: a run must not be able to buy throughput by
                # answering fewer cases, or by emitting shorter answers.
                "scored_cases": len(scored),
                "answer_coverage": round(len(scored) / len(group), 4) if group else 0.0,
                "error_rate": round((len(group) - len(successful)) / len(group), 4) if group else 0.0,
                "answered_cases": len(answers),
                # ``None`` (not 0) when the run recorded no answer text at all:
                # old records predate the field, and a missing field must not
                # read as "every answer was empty".
                "mean_answer_chars": round(mean(answer_chars), 1) if answer_chars else None,
                "median_answer_chars": float(median(answer_chars)) if answer_chars else None,
                "bridge_recall": _rate(successful, "bridge_hit"),
                "answer_recall": _rate(successful, "answer_hit"),
                "answer_accuracy": _rate(scored, "answer_correct"),
                "planner_degraded_rate": _rate(successful, "planner_degraded"),
                "avg_hops": round(
                    mean([record["hops"] for record in successful]), 2
                ) if successful else 0.0,
                "stop_reasons": stop_reasons,
                # 95% Wilson intervals: with 500 HotpotQA cases the half-width
                # is ~3pt, with MMQA dev60 (60 cases) it is ~12pt.  Reporting
                # the point estimate alone would invite reading noise as a
                # difference between configurations.
                "bridge_recall_ci95": _rate_ci(successful, "bridge_hit")[1],
                "answer_recall_ci95": _rate_ci(successful, "answer_hit")[1],
                "answer_accuracy_ci95": _rate_ci(scored, "answer_correct")[1],
                "latency_p50_ms": round(latency["p50_ms"], 1),
                "latency_p95_ms": round(latency["p95_ms"], 1),
                "latency_p99_ms": round(latency["p99_ms"], 1),
            }
        )
    return summaries


# ---------------------------------------------------------------------------
# Effectiveness gate
# ---------------------------------------------------------------------------
#
# A throughput number only means something next to an unchanged quality
# number.  These checks are the guard rail: the MLPerf-style *relative
# reference accuracy* plus the bands that make the cheap shortcuts -- drop a
# hop, answer fewer cases, emit a shorter answer -- impossible to hide behind
# a faster P50.

# Allowed slack per metric, relative to the reference run.  ``answer_accuracy``
# is the headline check; the rest exist to explain *why* it moved, and to catch
# a run that keeps accuracy while quietly cutting the work (fewer hops, shorter
# answers, fewer scored cases).
DEFAULT_GATE_TOLERANCES: dict[str, float] = {
    "answer_accuracy": 0.02,
    "answer_recall": 0.03,
    "bridge_recall": 0.03,
    "avg_hops": 0.10,
    # Looser than the rest on purpose: answer length drifts with any prompt or
    # model change, so this only has to catch a *truncated* answer (a stub is
    # always far shorter), not normal wording changes.
    "mean_answer_chars": 0.15,
    "error_rate": 0.02,
    "answer_coverage": 0.02,
}

# Metric -> (direction, comparator) where direction is the meaning of a drop:
#   "lower_is_worse"  failing below reference * (1 - tolerance)
#   "band"            failing below, warning above; a rise is a different
#                     system, not necessarily a better one
#   "higher_is_worse" failing above reference + tolerance
_GATE_METRICS: tuple[tuple[str, str], ...] = (
    ("answer_accuracy", "lower_is_worse"),
    ("answer_recall", "lower_is_worse"),
    ("bridge_recall", "lower_is_worse"),
    ("avg_hops", "band"),
    ("mean_answer_chars", "band"),
    ("error_rate", "higher_is_worse"),
    ("answer_coverage", "lower_is_worse"),
)


def _gate_key(row: dict[str, Any]) -> tuple[str, int, str | None]:
    """Identity of a configuration whose quality numbers are comparable.

    ``stop_policy``/``max_rounds`` alone are not enough.  Swapping the answer
    model changes ``answer_accuracy`` and ``mean_answer_chars`` while the
    retrieval pipeline is untouched, so a key without the model turns a
    deliberate model change into a phantom regression.  A reference row that
    never recorded a model keys as ``None`` and therefore only matches runs
    that also left it unrecorded.
    """
    model = row.get("generation_model")
    return (
        str(row.get("stop_policy", "l1")),
        int(row["max_rounds"]),
        str(model) if isinstance(model, str) and model.strip() else None,
    )


def _gate_config_label(row: dict[str, Any], key: tuple[str, int, str | None]) -> str:
    model = key[2] or "model unrecorded"
    return f"{key[0]}/{key[1]}r [{model}]"


def _gate_check(
    name: str, measured: float, reference: float, tolerance: float, direction: str
) -> dict[str, Any]:
    if direction == "higher_is_worse":
        ceiling = reference + tolerance
        status = "pass" if measured <= ceiling else "fail"
        detail = f"ceiling {ceiling:.4f}"
    else:
        floor = reference * (1 - tolerance)
        status = "pass" if measured >= floor else "fail"
        detail = f"floor {floor:.4f}"
        if direction == "band":
            ceiling = reference * (1 + tolerance)
            detail = f"floor {floor:.4f}"
            if measured > ceiling:
                status = "warn"
                detail = f"floor {floor:.4f}, ceiling {ceiling:.4f}"
    return {
        "name": name,
        "measured": round(float(measured), 4),
        "reference": round(float(reference), 4),
        "tolerance": tolerance,
        "status": status,
        "detail": detail,
    }


def evaluate_quality_gate(
    summaries: Sequence[dict[str, Any]],
    reference: Sequence[dict[str, Any]],
    *,
    tolerances: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compare fresh summary rows against a reference run.

    Returns a JSON-serializable verdict.  ``passed`` is true only when no
    configuration produced a ``fail`` check; ``warn`` never blocks, it exists
    so a reviewer sees *why* a comparable number moved.
    """
    resolved = dict(DEFAULT_GATE_TOLERANCES)
    for key, value in (tolerances or {}).items():
        if key not in DEFAULT_GATE_TOLERANCES:
            raise InvalidArgument(
                f"unknown gate tolerance {key!r}; "
                f"expected one of {sorted(DEFAULT_GATE_TOLERANCES)}"
            )
        resolved[key] = float(value)
    reference_by_key = {_gate_key(row): row for row in reference}
    configurations: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for row in summaries:
        key = _gate_key(row)
        baseline = reference_by_key.get(key)
        if baseline is None:
            unmatched.append(
                {
                    "stop_policy": key[0],
                    "max_rounds": key[1],
                    "generation_model": key[2],
                    # Same policy/rounds but another model is the common case,
                    # and the fix is not obvious from the row alone.
                    "reference_configurations": [
                        _gate_config_label(None, other) for other in reference_by_key
                    ],
                }
            )
            continue
        checks: list[dict[str, Any]] = []
        relative_accuracy: dict[str, Any] | None = None
        for name, direction in _GATE_METRICS:
            measured = row.get(name)
            expected = baseline.get(name)
            if measured is None or expected is None:
                side = "this run" if measured is None else "the reference run"
                checks.append(
                    {
                        "name": name,
                        "status": "skipped",
                        "detail": f"not recorded in {side}",
                    }
                )
                continue
            tolerance = resolved[name]
            check = _gate_check(name, float(measured), float(expected), tolerance, direction)
            checks.append(check)
            if name == "answer_accuracy" and float(expected) > 0:
                ratio = float(measured) / float(expected)
                relative_accuracy = {
                    "measured": round(float(measured), 4),
                    "reference": round(float(expected), 4),
                    "ratio": round(ratio, 4),
                    "floor": round(1 - tolerance, 4),
                    "passed": check["status"] != "fail",
                }
        configurations.append(
            {
                "stop_policy": key[0],
                "max_rounds": key[1],
                "generation_model": key[2],
                "relative_reference_accuracy": relative_accuracy,
                "passed": all(check["status"] != "fail" for check in checks),
                "checks": checks,
            }
        )
    return {
        "schema": "ragbench-quality-gate/v1",
        "passed": all(config["passed"] for config in configurations) if configurations else None,
        "tolerances": resolved,
        "configurations": configurations,
        "unmatched": unmatched,
    }


def load_reference_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read reference rows from a summary JSON or a records JSONL.

    A records JSONL is re-scored with the current rules, so the reference can
    be rebuilt offline from a previous live run instead of hand-copied.
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        payload: Any = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("summaries"), list):
        rows = list(payload["summaries"])
    elif isinstance(payload, list):
        rows = list(payload)
    else:
        records = [payload] if isinstance(payload, dict) else [
            json.loads(line) for line in text.splitlines() if line.strip()
        ]
        try:
            rows = summarize(records)
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidArgument(f"{path} is not a summary or records file") from exc
    usable = [
        row
        for row in rows
        if isinstance(row, dict)
        and "max_rounds" in row
        and row.get("answer_accuracy") is not None
    ]
    if not usable:
        raise InvalidArgument(f"{path} has no usable reference rows (need max_rounds/answer_accuracy)")
    return usable


def format_gate_report(gate: dict[str, Any]) -> str:
    """Human-readable one-line-per-check rendering of ``evaluate_quality_gate``."""
    if gate.get("passed") is None:
        verdict = "SKIPPED (no matching reference configuration)"
    else:
        verdict = "PASS" if gate["passed"] else "FAIL"
    lines = [f"effectiveness gate: {verdict}"]
    for config in gate.get("configurations", []):
        relative = config.get("relative_reference_accuracy")
        headline = ""
        if relative:
            headline = (
                f"  relative accuracy {relative['ratio']:.3f} "
                f"({relative['reference']:.3f} -> {relative['measured']:.3f}, "
                f"floor {relative['floor']:.3f})"
            )
        state = "PASS" if config["passed"] else "FAIL"
        lines.append(
            f"  {_gate_config_label(None, (config['stop_policy'], config['max_rounds'], config.get('generation_model')))}"
            f"  {state}{headline}"
        )
        for check in config["checks"]:
            if check["status"] == "skipped":
                lines.append(f"    {check['name']:<18} skipped ({check['detail']})")
                continue
            lines.append(
                f"    {check['name']:<18} {check['reference']:g} -> "
                f"{check['measured']:g}  tol {check['tolerance']:g}  "
                f"[{check['status']}]"
            )
    for row in gate.get("unmatched", []):
        known = ", ".join(row.get("reference_configurations") or []) or "none"
        lines.append(
            f"  {_gate_config_label(None, (row['stop_policy'], row['max_rounds'], row.get('generation_model')))}"
            f"  no reference row; not gated (reference has: {known})"
        )
    return "\n".join(lines)


def single_hop_solvable(records: Sequence[dict[str, Any]]) -> float | None:
    """Fraction of cases already answerable with one round.

    This is the diagnostic for eval-set difficulty: a high value means the
    questions do not actually require a second hop.
    """
    seen: set[str] = set()
    group = []
    for record in records:
        if int(record["max_rounds"]) != 1 or record.get("error"):
            continue
        # With one round the stop policy cannot matter, so count each case once
        # even when the runner swept several policies.
        if record["id"] in seen:
            continue
        seen.add(record["id"])
        group.append(record)
    if not group:
        return None
    return _rate(group, "answer_hit")


def format_table(summaries: Sequence[dict[str, Any]]) -> str:
    header = (
        "policy  rounds  cases  err  bridge  answer  correct  degraded  hops   p50ms   p95ms   p99ms  tasks/s  goodput  seconds"
    )
    lines = [header, "-" * len(header)]
    def measured(row, key):
        value = row.get(key)
        return f"{value:>7.3f}" if value is not None else f"{'--':>7}"

    for row in summaries:
        lines.append(
            f"{row['stop_policy']:>6}  {row['max_rounds']:>6}  {row['cases']:>5}  "
            f"{row['errors']:>3}  "
            f"{row['bridge_recall']:>6.2f}  {row['answer_recall']:>6.2f}  "
            f"{row['answer_accuracy']:>7.2f}  {row['planner_degraded_rate']:>8.2f}  "
            f"{row['avg_hops']:>4.2f}  {row['latency_p50_ms']:>7.1f}  "
            f"{row['latency_p95_ms']:>7.1f}  "
            f"{measured(row, 'latency_p99_ms')}  "
            f"{measured(row, 'successful_tasks_per_second')}  "
            f"{measured(row, 'slo_goodput_tasks_per_second')}  "
            f"{measured(row, 'measurement_seconds')}"
        )
    return "\n".join(lines)
