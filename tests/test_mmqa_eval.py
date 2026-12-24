import json

import pytest

from scripts.eval_mmqa import main
from src.mmqa_eval import evaluate, load_predictions, prediction_answers
from src.mmqa_scoring import list_em, list_f1


def gold(qid="q", answers=("Alpha", "Beta")):
    return {"qid": qid, "answers": [{"answer": answer, "modality": "text"} for answer in answers],
            "supporting_context": [{"doc_id": "t", "doc_part": "text"}], "question_type": "TextQ"}


def test_list_scoring_requires_complete_answers_and_ignores_order():
    assert list_em(["Beta", "Alpha"], ["Alpha", "Beta"]) == 1
    assert list_em(["Alpha"], ["Alpha", "Beta"]) == 0
    assert list_f1(["Alpha"], ["Alpha", "Beta"]) == 0.5
    assert list_f1(["Alpha", "Beta", "Extra"], ["Alpha", "Beta"]) == 0.67


def test_official_normalization_numeric_gate_and_rounding():
    assert list_em("The Horse!", "horse") == 1
    assert list_em("one", "1") == 1
    assert list_em("2010.0", "2010") == 1
    assert list_f1("population 2011", "population 2010") == 0
    assert list_f1("blue", "blue sky") == 0.67
    assert list_em("ice-cream", "ice cream") == 1


def test_comma_is_not_an_answer_separator():
    assert prediction_answers("Washington, D.C.") == (["Washington, D.C."], None)
    assert prediction_answers({"answers": ["Washington, D.C."]}) == (["Washington, D.C."], None)
    assert prediction_answers({"answers": "Alpha, Beta"})[0] is None


def test_failures_missing_and_invalid_predictions_stay_in_denominator():
    predictions = {
        "ok": {"answers": ["Beta", "Alpha"]},
        "failed": {"answers": ["Alpha", "Beta"], "success": False},
        "invalid": {"answers": [1]}, "extra": "unused",
    }
    summary, records = evaluate(predictions, [gold(qid) for qid in ("ok", "failed", "invalid", "missing")])
    assert summary["list_em"] == summary["list_f1"] == 25
    assert summary["valid_predictions"] == 1
    assert summary["missing_predictions"] == 1
    assert summary["failed_or_invalid_predictions"] == 2
    assert summary["ignored_prediction_qids"] == ["extra"]
    assert summary["by_modality_group"]["text"]["questions"] == 4
    assert [row["list_em"] for row in records] == [1, 0, 0, 0]


def test_prose_answers_are_also_scored_after_extraction():
    """Raw prose scores 0; the reduced answer is what the content deserves."""
    predictions = {
        "q": {"answers": ["The man in the grey suit is Vijay. **Answer:** tie (or necktie)"]},
    }
    summary, records = evaluate(predictions, [gold(qid="q", answers=("tie",))])

    assert summary["list_em"] == 0.0
    assert summary["extracted_list_em"] == 100.0
    assert summary["extracted_list_f1"] == 100.0
    assert summary["gold_contained_rate"] == 100.0
    assert records[0]["extracted_answers"] == ["tie"]
    assert summary["answer_extractor_version"].startswith("mmqa-answer-extract/")


def test_gold_contained_is_false_when_the_answer_is_absent():
    predictions = {"q": {"answers": ["I cannot tell from the provided context."]}}

    summary, records = evaluate(predictions, [gold(qid="q", answers=("Miedź Legnica",))])

    assert records[0]["gold_contained"] is False
    assert summary["gold_contained_rate"] == 0.0


def test_extraction_does_not_rescue_failed_requests():
    predictions = {"q": {"answers": ["**tie**"], "success": False}}

    summary, records = evaluate(predictions, [gold(qid="q", answers=("tie",))])

    assert records[0]["extracted_answers"] is None
    assert summary["extracted_list_em"] == 0.0
    assert summary["gold_contained_rate"] == 0.0


def test_jsonl_duplicate_predictions_rejected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"qid":"q","answers":["a"]}\n' * 2)
    with pytest.raises(ValueError, match="duplicate prediction"):
        load_predictions(path)


def test_evaluation_cli_accepts_original_gold_format_and_writes_scores(tmp_path):
    prediction = tmp_path / "predictions.json"
    prediction.write_text(json.dumps({"q": ["Beta", "Alpha"]}))
    source = gold()
    source["metadata"] = {"type": source.pop("question_type")}
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(json.dumps(source) + "\n")
    output = tmp_path / "scores"
    assert main(["--predictions", str(prediction), "--gold", str(gold_path), "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["list_em"] == summary["list_f1"] == 100
    assert summary["input_files"]["gold"]["sha256"]
    assert (output / "scores.jsonl").exists()
