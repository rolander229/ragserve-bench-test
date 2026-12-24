"""Measure candidate-constrained retrieval for a served MMQA bundle.

The served API selects evidence before the client can see it, so this module
applies the per-question candidate constraint to the returned candidate pool:
candidates are mapped back to original MMQA resources through the ingest
registry, filtered to the question's candidate resources, and ranked by score.
Both the constrained selection and the pool it came from are reported, which
separates "retrieval never surfaced the evidence" from "the constraint or the
ranking dropped it" and from "generation answered wrongly".

Constraining generation itself is out of scope here: the served pipeline
assembles context internally, so answer scores are attributed to the served
selection and are recorded next to, not instead of, the retrieval metrics.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Iterable, Sequence

from src.mmqa_ingest import document_ids_for_resources, resources_for_documents


def candidate_document_ids(registry: dict, candidate_context: dict) -> set[str]:
    """Map a question's candidate resource IDs to serving document IDs."""
    resources = [str(value) for values in candidate_context.values() for value in values]
    return set(document_ids_for_resources(registry, resources))


def unmapped_candidate_resources(registry: dict, candidate_context: dict) -> list[str]:
    """List candidate resources the registry cannot turn into serving documents."""
    missing = []
    for values in candidate_context.values():
        for identifier in values:
            if not document_ids_for_resources(registry, [str(identifier)]):
                missing.append(str(identifier))
    return sorted(set(missing))


def gold_support_resources(gold: dict) -> list[str]:
    return sorted({str(item["doc_id"]) for item in gold["supporting_context"]})


def parse_candidates(payload: Iterable[dict]) -> list[dict]:
    """Normalize served candidates, ranked by score, keeping unusable ones out."""
    parsed = []
    for item in payload:
        metadata = item.get("metadata") or {}
        document_id = metadata.get("document_id")
        if document_id is None:
            continue
        parsed.append({"document_id": str(document_id), "modality": item.get("modality"),
                       "score": float(item.get("score") or 0.0), "chunk_id": item.get("id")})
    parsed.sort(key=lambda candidate: (-candidate["score"], candidate["document_id"]))
    return parsed


def select_evidence(candidates: Sequence[dict], allowed: set[str] | None,
                    top_k: int) -> list[dict]:
    """Keep the highest-ranked candidates inside the constraint."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    kept = [candidate for candidate in candidates
            if allowed is None or candidate["document_id"] in allowed]
    return kept[:top_k]


def evidence_metrics(registry: dict, selected: Sequence[dict], gold_resources: Sequence[str]) -> dict:
    """Report supporting-resource recall and full-evidence coverage of a selection."""
    expected = sorted(set(gold_resources))
    hit, first_rank = [], None
    for rank, candidate in enumerate(selected, 1):
        resources = resources_for_documents(registry, [candidate["document_id"]])
        overlap = set(resources) & set(expected)
        if overlap and first_rank is None:
            first_rank = rank
        hit.extend(sorted(overlap))
    hit = sorted(set(hit))
    missing = sorted(set(expected) - set(hit))
    return {
        "selected_passages": len(selected),
        "selected_resources": resources_for_documents(
            registry, [candidate["document_id"] for candidate in selected]),
        "hit_resources": hit, "missing_resources": missing,
        "supporting_recall": len(hit) / len(expected) if expected else 1.0,
        "full_coverage": not missing and bool(expected),
        "first_hit_rank": first_rank,
    }


def score_question(*, registry: dict, gold: dict, candidate_context: dict,
                   candidates: Sequence[dict], citations: Sequence[dict],
                   top_k: int, constraint: str) -> dict:
    """Build every retrieval-side number for one question."""
    gold_resources = gold_support_resources(gold)
    if constraint not in {"candidates", "none"}:
        raise ValueError("constraint must be 'candidates' or 'none'")
    allowed = (candidate_document_ids(registry, candidate_context)
               if constraint == "candidates" else None)
    pool = parse_candidates(candidates)
    selected = select_evidence(pool, allowed, top_k)
    served = parse_candidates(citations)[:top_k]
    metrics = evidence_metrics(registry, selected, gold_resources)
    served_metrics = evidence_metrics(registry, served, gold_resources)
    return {
        "constraint": constraint,
        "candidate_document_ids": len(allowed) if allowed is not None else None,
        "pool_candidates": len(pool),
        "pool_evidence": evidence_metrics(registry, pool, gold_resources),
        "constrained_evidence": metrics,
        "served_evidence": served_metrics,
        "answer_evidence_matches_served": (
            [candidate["document_id"] for candidate in selected] ==
            [candidate["document_id"] for candidate in served]),
        "generation_evidence": "served_selection",
    }


def _average(records: Sequence[dict], path: Sequence[str]) -> float | None:
    values = []
    for record in records:
        value = record
        for key in path:
            value = (value or {}).get(key) if isinstance(value, dict) else None
        if isinstance(value, bool):
            values.append(1.0 if value else 0.0)
        elif isinstance(value, (int, float)):
            values.append(float(value))
    return mean(values) if values else None


def summarize(records: Sequence[dict], *, groups: Sequence[str] = ("modality_group", "hop_type")) -> dict:
    """Aggregate constrained, pool and served retrieval metrics per group."""
    successful = [record for record in records if record.get("retrieval")]
    summary = {
        "questions": len(records), "scored_questions": len(successful),
        "failed_questions": len(records) - len(successful),
        "constraint": successful[0]["retrieval"]["constraint"] if successful else None,
        "overall": _group_summary(successful),
    }
    for group in groups:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for record in successful:
            buckets[str(record.get(group))].append(record)
        summary[group] = {name: _group_summary(bucket)
                          for name, bucket in sorted(buckets.items())}
    return summary


def _group_summary(records: Sequence[dict]) -> dict:
    return {
        "questions": len(records),
        "constrained_supporting_recall": _average(
            records, ("retrieval", "constrained_evidence", "supporting_recall")),
        "constrained_full_coverage_rate": _average(
            records, ("retrieval", "constrained_evidence", "full_coverage")),
        "pool_supporting_recall": _average(
            records, ("retrieval", "pool_evidence", "supporting_recall")),
        "pool_full_coverage_rate": _average(
            records, ("retrieval", "pool_evidence", "full_coverage")),
        "served_supporting_recall": _average(
            records, ("retrieval", "served_evidence", "supporting_recall")),
        "served_full_coverage_rate": _average(
            records, ("retrieval", "served_evidence", "full_coverage")),
        "mean_first_hit_rank": _average(
            records, ("retrieval", "constrained_evidence", "first_hit_rank")),
        "list_em": _average(records, ("score", "list_em")),
        "list_f1": _average(records, ("score", "list_f1")),
        "mean_end_to_end_latency_ms": _average(records, ("end_to_end_latency_ms",)),
    }
