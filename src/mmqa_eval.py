"""Offline MMQA answer evaluation; failures stay in the quality denominator."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.mmqa_dataset import SINGLE_HOP_TYPES, read_jsonl
from src.mmqa_answer_extract import EXTRACTOR_VERSION, extract_answers
from src.mmqa_scoring import (
    SCORER_VERSION,
    UPSTREAM_SHA256,
    list_em,
    list_f1,
    normalize_answer,
)


def _contains_all_answers(text: str, gold_answers: list[str]) -> bool:
    """Is every gold answer string present in this text, token-normalized?"""
    normalized = normalize_answer(text)
    return all(normalize_answer(answer) in normalized for answer in gold_answers)


def load_predictions(path: Path) -> dict[str, Any]:
    if path.suffix in {".jsonl", ".gz"}:
        result = {}
        for record in read_jsonl(path):
            qid = record["qid"]
            if not isinstance(qid, str) or not qid.strip():
                raise ValueError("prediction qid must be a nonempty string")
            if qid in result:
                raise ValueError(f"duplicate prediction qid: {qid}")
            result[qid] = record
        return result
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("predictions JSON must map qid to answer/list/response object")
    return result


def prediction_answers(value: Any) -> tuple[list[str] | None, str | None]:
    """Never split natural-language answers on commas or guess missing items."""
    if isinstance(value, dict):
        if value.get("success") is False or value.get("error"):
            return None, "request_failed"
        if "answers" in value:
            value = value["answers"]
            if not isinstance(value, list):
                return None, "invalid_answer_list"
        elif "answer" in value:
            value = value["answer"]
        else:
            return None, "missing_answer_field"
    if isinstance(value, str):
        # Official predictions may be a scalar string representing one answer.
        return ([value], None) if value.strip() else (None, "empty_answer")
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return None, "invalid_answer_list"
    if not value or any(not item.strip() for item in value):
        return None, "empty_answer"
    return value, None


def evaluate(predictions: dict[str, Any], gold_records: list[dict]) -> tuple[dict, list[dict]]:
    if not gold_records:
        raise ValueError("gold dataset is empty")
    records = []
    seen = set()
    for gold in gold_records:
        qid = gold["qid"]
        if qid in seen:
            raise ValueError(f"duplicate gold qid: {qid}")
        seen.add(qid)
        answers = [str(item["answer"]) for item in gold["answers"]]
        if not answers or any(not answer.strip() for answer in answers):
            raise ValueError(f"{qid}: nonempty gold answers required")
        metadata = gold.get("metadata", {})
        question_type = gold.get("question_type", metadata.get("type"))
        if not question_type:
            raise ValueError(f"{qid}: question type required (test split is unlabeled)")
        modalities = sorted({item["doc_part"] for item in gold["supporting_context"]})
        group = "+".join(modalities)
        answer_modalities = "+".join(sorted({item["modality"] for item in gold["answers"]}))
        if qid in predictions:
            predicted, error = prediction_answers(predictions[qid])
        else:
            predicted, error = None, "missing_prediction"
        # The served pipeline answers in prose; the official scorer wants a
        # short answer list.  Score both, so the raw number stays visible and
        # the extracted one shows what the same answers score once reduced.
        extracted = extract_answers(predicted) if error is None else None
        records.append({
            "qid": qid, "predicted_answers": predicted, "gold_answers": answers,
            "prediction_error": error,
            "list_em": float(list_em(predicted, answers)) if error is None else 0.0,
            "list_f1": float(list_f1(predicted, answers)) if error is None else 0.0,
            "extracted_answers": extracted,
            "extracted_list_em": float(list_em(extracted, answers)) if extracted else 0.0,
            "extracted_list_f1": float(list_f1(extracted, answers)) if extracted else 0.0,
            # Format-independent upper bound: the answer is *somewhere* in the
            # text, whatever shape the model wrapped it in.
            "gold_contained": error is None
            and _contains_all_answers(" ".join(predicted or []), answers),
            "question_type": question_type, "modality_group": group,
            "answer_modality": answer_modalities,
            "hop_type": "Single-hop" if question_type in SINGLE_HOP_TYPES else "Multi-hop",
        })

    def aggregate(rows):
        return {
            "questions": len(rows),
            "valid_predictions": sum(row["prediction_error"] is None for row in rows),
            "list_em": sum(row["list_em"] for row in rows) / len(rows) * 100,
            "list_f1": sum(row["list_f1"] for row in rows) / len(rows) * 100,
            "extracted_list_em": sum(row["extracted_list_em"] for row in rows) / len(rows) * 100,
            "extracted_list_f1": sum(row["extracted_list_f1"] for row in rows) / len(rows) * 100,
            "gold_contained_rate": sum(row["gold_contained"] for row in rows) / len(rows) * 100,
        }

    summary = {
        "schema_version": "ragbench-mmqa-eval/v1", "scorer_version": SCORER_VERSION,
        "answer_extractor_version": EXTRACTOR_VERSION,
        "upstream_scorer_sha256": UPSTREAM_SHA256,
        "score_scale": "summary: 0-100; per-question: 0-1",
        "list_em_source": "raw (official): the model's own answer text; "
                          "extracted_*: same answers reduced to short form; "
                          "gold_contained_rate: gold string present anywhere in the text",
        **aggregate(records),
        "missing_predictions": sum(row["prediction_error"] == "missing_prediction" for row in records),
        "failed_or_invalid_predictions": sum(row["prediction_error"] not in {None, "missing_prediction"} for row in records),
        "ignored_prediction_qids": sorted(set(predictions) - seen),
    }
    for field in ("modality_group", "answer_modality", "question_type", "hop_type"):
        groups = defaultdict(list)
        for row in records:
            groups[row[field]].append(row)
        summary[f"by_{field}"] = {key: aggregate(rows) for key, rows in sorted(groups.items())}
    return summary, records
