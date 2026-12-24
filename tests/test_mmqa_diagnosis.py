import base64
import hashlib
import json

import httpx
import pytest
from PIL import Image

from src.benchmarking import write_jsonl
from src.mmqa_diagnosis import assemble_evidence, parse_answer_list, run_diagnosis, select_questions
from src.serving.generation import OpenAICompatibleAdapter


@pytest.fixture
def bundle(tmp_path):
    text = tmp_path / "text.md"
    text.write_text("Alice joined in 2001.")
    table = tmp_path / "table.json"
    table.write_text(json.dumps({"table": {"header": ["name", "year"],
                                           "rows": [["Alice", "2001"], ["Bob", "2002"]]}}))
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8), "red").save(image)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    resources = {
        ("text", "t"): {"title": "Text", "artifacts": [{"path": "text.md", "sha256": digest(text)}]},
        ("table", "b"): {"title": "Table", "structured_path": "table.json"},
        ("image", "i"): {"title": "Image", "path": str(image), "sha256": digest(image), "format": "PNG"},
    }
    question = {"qid": "q", "question": "Who?", "candidate_context": {"text": ["t"], "table": ["b"], "image": ["i"]}}
    gold = {"qid": "q", "answers": [{"answer": "Alice", "modality": "text"}],
            "question_type": "TextQ", "modality_group": "image+table+text",
            "supporting_context": [{"doc_id": rid, "doc_part": mod} for mod, rid in resources]}
    return tmp_path, resources, question, gold


def test_evidence_includes_full_table_and_actual_image_without_labels(bundle):
    path, resources, question, gold = bundle
    gold["answers"] = [{"answer": "SECRET_GOLD", "table_indices": [999]}]
    request = assemble_evidence(path, question, gold["supporting_context"], resources)
    assert "Bob" in request["context"] and "2002" in request["context"]
    assert "SECRET_GOLD" not in json.dumps(request) and "table_indices" not in request["context"]
    assert base64.b64decode(request["image_urls"][0].split(",")[1]) == (path / "image.png").read_bytes()
    assert len(request["evidence"]) == 3


def test_evidence_limits_and_checksum_fail_instead_of_dropping(bundle):
    path, resources, question, gold = bundle
    for kwargs in ({"max_context_chars": 10}, {"max_image_bytes": 1}):
        with pytest.raises(ValueError, match="limit"):
            assemble_evidence(path, question, gold["supporting_context"], resources, **kwargs)
    resources[("image", "i")]["sha256"] = "bad"
    with pytest.raises(ValueError, match="checksum"):
        assemble_evidence(path, question, gold["supporting_context"], resources)


@pytest.mark.parametrize("raw", ['{"answers":"a,b"}', '{"answers":[]}', '{"answers":[1]}', 'Answer: Alice'])
def test_parser_rejects_unstructured_or_empty_answers(raw):
    with pytest.raises(ValueError):
        parse_answer_list(raw)


def test_parser_preserves_commas_and_accepts_json_fence():
    assert parse_answer_list('```json\n{"answers":["Washington, D.C."]}\n```') == ["Washington, D.C."]


@pytest.mark.asyncio
async def test_mocked_http_diagnosis_and_official_scoring(bundle):
    path, resources, question, gold = bundle
    request = assemble_evidence(path, question, gold["supporting_context"], resources)
    captured = []
    def handler(req):
        captured.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"answers":["Alice"]}'}}]})
    adapter = OpenAICompatibleAdapter("http://test", "mock", transport=httpx.MockTransport(handler))
    summary, predictions, scores = await run_diagnosis([request], [gold], adapter)
    assert summary["list_em"] == 100 and summary["list_f1"] == 100
    content = captured[0]["messages"][0]["content"]
    assert content[1]["image_url"]["url"] == request["image_urls"][0]
    assert predictions[0]["success"] is True and scores[0]["list_em"] == 1


@pytest.mark.asyncio
async def test_failed_request_remains_in_quality_denominator(bundle):
    path, resources, question, gold = bundle
    request = assemble_evidence(path, question, gold["supporting_context"], resources)
    adapter = OpenAICompatibleAdapter("http://test", "mock", transport=httpx.MockTransport(lambda r: httpx.Response(400)))
    summary, predictions, _ = await run_diagnosis([request], [gold], adapter)
    assert summary["questions"] == 1 and summary["list_em"] == 0
    assert summary["failed_or_invalid_predictions"] == 1
    assert predictions[0]["error"] == "ModelError"
    assert predictions[0]["backend_http_status"] == 400
    assert summary["generation_responses"] == 0


@pytest.mark.asyncio
async def test_progress_saves_invalid_model_response(bundle):
    path, resources, question, gold = bundle
    request = assemble_evidence(path, question, gold["supporting_context"], resources)
    adapter = OpenAICompatibleAdapter("http://test", "mock", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "Alice"}}]})))
    checkpoints = []
    summary, _, _ = await run_diagnosis([request], [gold], adapter, on_prediction=checkpoints.append)
    assert checkpoints[0][0]["raw_answer"] == "Alice"
    assert checkpoints[0][0]["failure_stage"] == "answer_parsing"
    assert summary["generation_responses"] == 1 and summary["list_em"] == 0


def test_selection_is_stable_and_refuses_insufficient_group(bundle):
    path, _, q, g = bundle
    q2, g2 = {**q, "qid": "a"}, {**g, "qid": "a"}
    write_jsonl(path / "questions.jsonl", [q, q2])
    write_jsonl(path / "gold.jsonl", [g, g2])
    assert select_questions(path, 1)[0][0]["qid"] == "a"
    with pytest.raises(ValueError, match="fewer"):
        select_questions(path, 3)
