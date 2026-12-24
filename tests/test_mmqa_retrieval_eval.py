import json

import httpx
import pytest

from scripts.eval_mmqa_retrieval import parse_args, run
from src.benchmarking import write_jsonl
from src.mmqa_ingest import build_artifacts, build_registry
from src.mmqa_retrieval_eval import (
    candidate_document_ids, evidence_metrics, gold_support_resources, parse_candidates,
    score_question, select_evidence, summarize,
)
from tests.test_mmqa_ingest import make_bundle, records_for


def registry_for(tmp_path):
    artifacts = build_artifacts(make_bundle(tmp_path))
    records = records_for(artifacts)
    return build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                          artifacts=artifacts, records=records), records


def candidate(document_id, score, modality="image", chunk_id=1):
    return {"id": chunk_id, "score": score, "modality": modality,
            "metadata": {"document_id": document_id}}


def test_candidates_map_through_the_registry_both_ways(tmp_path):
    registry, records = registry_for(tmp_path)
    text_document = records["text/txt000/corpus/text/txt000.md"]["document_id"]
    assert candidate_document_ids(registry, {"text": ["txt000"], "table": ["tbl000"], "image": ["img000"]}) == {
        text_document, records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"],
        records["table/tbl000/corpus/table/tbl000/rows-0001.md"]["document_id"],
        records["image/img000/" + str(tmp_path / "image000.jpg")]["document_id"]}
    image_candidates = parse_candidates([
        candidate("doc-b", 0.2), candidate("doc-a", 0.9), {"id": 3, "metadata": {}}])
    assert [item["document_id"] for item in image_candidates] == ["doc-a", "doc-b"]
    assert select_evidence(image_candidates, {"doc-b"}, top_k=5) == [image_candidates[1]]
    assert select_evidence(image_candidates, None, top_k=1) == [image_candidates[0]]
    with pytest.raises(ValueError, match="top_k must be positive"):
        select_evidence(image_candidates, None, top_k=0)


def test_evidence_metrics_report_recall_coverage_and_first_hit(tmp_path):
    registry, records = registry_for(tmp_path)
    rows = [records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"],
            records["table/tbl000/corpus/table/tbl000/rows-0001.md"]["document_id"]]
    assert gold_support_resources({"supporting_context": [
        {"doc_id": "tbl000", "doc_part": "table"}, {"doc_id": "tbl000", "doc_part": "table"}]}) == ["tbl000"]
    metrics = evidence_metrics(registry, [{"document_id": "unrelated"}, {"document_id": rows[0]}],
                               ["tbl000"])
    assert metrics["supporting_recall"] == 1.0 and metrics["full_coverage"]
    assert metrics["first_hit_rank"] == 2 and metrics["missing_resources"] == []
    partial = evidence_metrics(registry, [], ["tbl000"])
    assert partial["supporting_recall"] == 0.0 and not partial["full_coverage"]
    assert partial["first_hit_rank"] is None


def test_score_question_separates_pool_constrained_and_served_evidence(tmp_path):
    registry, records = registry_for(tmp_path)
    table_documents = sorted(records[key]["document_id"] for key in records if key.startswith("table/"))
    context = {"text": ["txt000"], "table": ["tbl000"], "image": ["img000"]}
    gold = {"candidate_context": context,
            "supporting_context": [{"doc_id": "tbl000", "doc_part": "table"}]}
    pool = [candidate("distractor", 0.99), candidate(table_documents[0], 0.5)]
    scored = score_question(registry=registry, gold=gold, candidate_context=context,
                            candidates=pool, citations=[candidate("distractor", 0.99)],
                            top_k=1, constraint="candidates")
    assert scored["pool_evidence"]["supporting_recall"] == 1.0
    assert scored["constrained_evidence"]["supporting_recall"] == 1.0
    assert scored["constrained_evidence"]["selected_resources"] == ["tbl000"]
    assert scored["served_evidence"]["supporting_recall"] == 0.0
    assert scored["answer_evidence_matches_served"] is False
    unconstrained = score_question(registry=registry, gold=gold, candidate_context=context,
                                   candidates=pool, citations=[], top_k=1, constraint="none")
    assert unconstrained["constrained_evidence"]["supporting_recall"] == 0.0
    assert unconstrained["candidate_document_ids"] is None
    with pytest.raises(ValueError, match="constraint must be"):
        score_question(registry=registry, gold=gold, candidate_context=context,
                       candidates=pool, citations=[], top_k=1, constraint="pool")


def test_summary_groups_metrics_and_skips_failed_questions(tmp_path):
    registry, records = registry_for(tmp_path)
    gold = {"supporting_context": [{"doc_id": "tbl000", "doc_part": "table"}]}
    table_document = records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"]
    hit = score_question(registry=registry, gold=gold, candidate_context={"table": ["tbl000"]},
                         candidates=[candidate(table_document, 0.4)], citations=[], top_k=1,
                         constraint="candidates")
    record = {"qid": "q1", "modality_group": "table", "hop_type": "Single-hop",
              "retrieval": hit, "score": {"list_em": 1.0, "list_f1": 1.0},
              "end_to_end_latency_ms": 10.0}
    failure = {"qid": "q2", "modality_group": "table", "hop_type": "Single-hop",
               "retrieval": None, "score": {"list_em": 0.0, "list_f1": 0.0},
               "end_to_end_latency_ms": 20.0}
    summary = summarize([record, failure])
    assert summary["questions"] == 2 and summary["scored_questions"] == 1
    assert summary["failed_questions"] == 1 and summary["constraint"] == "candidates"
    assert summary["overall"]["list_em"] == 1.0
    assert summary["modality_group"]["table"]["constrained_full_coverage_rate"] == 1.0
    assert summary["hop_type"]["Single-hop"]["pool_supporting_recall"] == 1.0


def test_summary_survives_a_failed_first_question(tmp_path):
    registry, records = registry_for(tmp_path)
    gold = {"supporting_context": [{"doc_id": "tbl000", "doc_part": "table"}]}
    table_document = records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"]
    hit = score_question(registry=registry, gold=gold, candidate_context={"table": ["tbl000"]},
                         candidates=[candidate(table_document, 0.4)], citations=[], top_k=1,
                         constraint="candidates")
    failure = {"qid": "q1", "modality_group": "table", "hop_type": "Single-hop",
               "retrieval": None, "score": {"list_em": 0.0, "list_f1": 0.0},
               "end_to_end_latency_ms": 20.0}
    record = {"qid": "q2", "modality_group": "table", "hop_type": "Single-hop",
              "retrieval": hit, "score": {"list_em": 1.0, "list_f1": 1.0},
              "end_to_end_latency_ms": 10.0}
    summary = summarize([failure, record])
    assert summary["questions"] == 2 and summary["scored_questions"] == 1
    assert summary["failed_questions"] == 1 and summary["constraint"] == "candidates"
    assert summary["overall"]["list_em"] == 1.0


def write_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    write_jsonl(bundle / "questions.jsonl", [
        {"qid": "q1", "question": "Which city?",
         "candidate_context": {"text": ["txt000"], "table": ["tbl000"], "image": ["img000"]}},
        {"qid": "q2", "question": "Which year?",
         "candidate_context": {"text": ["txt000"], "table": ["tbl000"], "image": ["img000"]}}])
    write_jsonl(bundle / "gold.jsonl", [
        {"qid": "q1", "answers": [{"answer": "Macau", "modality": "text"}],
         "supporting_context": [{"doc_id": "tbl000", "doc_part": "table"}],
         "question_type": "TableQ", "modality_group": "table", "hop_type": "Single-hop"},
        {"qid": "q2", "answers": [{"answer": "2019", "modality": "text"}],
         "supporting_context": [{"doc_id": "txt000", "doc_part": "text"}],
         "question_type": "TextQ", "modality_group": "text", "hop_type": "Multi-hop"}])
    return bundle


@pytest.mark.asyncio
async def test_run_writes_constrained_summary_and_scores(tmp_path, monkeypatch):
    source = make_bundle(tmp_path)
    artifacts = build_artifacts(source)
    records = records_for(artifacts)
    registry = build_registry(bundle=source, gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    bundle = write_bundle(tmp_path / "served")
    (bundle / "resources.jsonl").write_bytes((source / "resources.jsonl").read_bytes())
    registry["bundle"] = {"path": str(bundle.resolve()),
                          "resources_sha256": registry["bundle"]["resources_sha256"]}
    (bundle / "registry.json").write_text(json.dumps(registry))
    table_document = records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"]
    text_document = records["text/txt000/corpus/text/txt000.md"]["document_id"]
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        distractors = [candidate("d-distractor", 0.9, chunk_id=index) for index in range(3)]
        if body["query"] == "Which city?":
            candidates = [candidate(table_document, 0.4, modality="table")] + distractors
            return httpx.Response(200, json={"answer": "Macau", "model": "m",
                                             "candidates": candidates, "citations": distractors,
                                             "hop_trace": [], "timings_ms": {}})
        candidates = [candidate(text_document, 0.3)] + distractors
        return httpx.Response(200, json={"answer": "2019", "model": "m",
                                         "candidates": candidates, "citations": candidates[:1],
                                         "hop_trace": [], "timings_ms": {}})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.eval_mmqa_retrieval.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    output = tmp_path / "results"
    args = parse_args(["--bundle", str(bundle), "--output", str(output), "--concurrency", "2"])
    assert await run(args) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["questions"] == 2 and summary["failed_questions"] == 0
    assert summary["overall"]["constrained_supporting_recall"] == 1.0
    assert summary["overall"]["constrained_full_coverage_rate"] == 1.0
    assert summary["overall"]["served_supporting_recall"] == 0.5
    assert summary["answer_scores"]["list_em"] == 100.0
    assert summary["skipped_questions"] == 0 and summary["skipped"] == []
    assert summary["constraint_mode"] == "candidates"
    assert [body["max_rounds"] for body in requests] == [1, 2]
    assert all(body["candidate_k"] == 50 for body in requests)
    questions = json.loads((output / "manifest.json").read_text())["questions"]
    assert [item["allowed_documents"] for item in questions] == [4, 4]
    assert (output / "requests.jsonl").exists() and (output / "scores.jsonl").exists()


@pytest.mark.asyncio
async def test_retries_recover_transient_failures_but_not_client_errors(tmp_path, monkeypatch):
    """A reranker 5xx is transient; a 4xx is our own bad request."""
    source = make_bundle(tmp_path)
    artifacts = build_artifacts(source)
    records = records_for(artifacts)
    registry = build_registry(bundle=source, gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    bundle = write_bundle(tmp_path / "served")
    (bundle / "resources.jsonl").write_bytes((source / "resources.jsonl").read_bytes())
    registry["bundle"] = {"path": str(bundle.resolve()),
                          "resources_sha256": registry["bundle"]["resources_sha256"]}
    (bundle / "registry.json").write_text(json.dumps(registry))
    table_document = records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"]
    attempts = {"Which city?": 0, "Which year?": 0}

    def handler(request):
        body = json.loads(request.content)
        attempts[body["query"]] += 1
        if body["query"] == "Which city?":
            if attempts[body["query"]] == 1:
                return httpx.Response(503, json={"detail": "reranker oom"})
            return httpx.Response(200, json={
                "answer": "Macau", "model": "m", "hop_trace": [], "timings_ms": {},
                "candidates": [candidate(table_document, 0.4, modality="table")],
                "citations": [candidate(table_document, 0.4, modality="table")]})
        return httpx.Response(400, json={"detail": "bad request"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.eval_mmqa_retrieval.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    output = tmp_path / "results"
    args = parse_args(["--bundle", str(bundle), "--output", str(output), "--concurrency", "1",
                       "--retries", "2", "--retry-backoff-seconds", "0"])
    assert await run(args) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["retries"] == 2
    assert summary["retried_questions"] == 1
    assert summary["failed_questions"] == 1
    rows = {record["qid"]: record
            for record in (json.loads(line) for line in
                           (output / "requests.jsonl").read_text().splitlines() if line.strip())}
    assert rows["q1"]["attempts"] == 2 and rows["q1"]["success"] is True
    assert rows["q2"]["attempts"] == 1 and rows["q2"]["success"] is False


@pytest.mark.asyncio
async def test_run_requires_a_registry_covering_the_bundle(tmp_path):
    bundle = write_bundle(tmp_path / "served")
    (bundle / "registry.json").write_text(json.dumps(
        {"schema_version": "ragbench-mmqa-registry/v1", "bundle": {"path": str(bundle.resolve())},
         "resources": {}, "documents": {}}))
    args = parse_args(["--bundle", str(bundle), "--output", str(tmp_path / "results")])
    with pytest.raises(ValueError, match="candidates are not ingested for"):
        await run(args)


@pytest.mark.asyncio
async def test_missing_candidates_are_skipped_when_requested(tmp_path, monkeypatch):
    source = make_bundle(tmp_path)
    artifacts = build_artifacts(source)
    records = records_for(artifacts)
    registry = build_registry(bundle=source, gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    bundle = write_bundle(tmp_path / "served")
    with (bundle / "questions.jsonl").open("a") as handle:
        handle.write(json.dumps({"qid": "q3", "question": "Unmapped?",
                                 "candidate_context": {"text": ["txt999"], "table": [],
                                                       "image": []}}) + "\n")
    with (bundle / "gold.jsonl").open("a") as handle:
        handle.write(json.dumps({"qid": "q3", "answers": [{"answer": "x", "modality": "text"}],
                                 "supporting_context": [{"doc_id": "txt999", "doc_part": "text"}],
                                 "question_type": "TextQ", "modality_group": "text",
                                 "hop_type": "Single-hop"}) + "\n")
    registry["bundle"] = {"path": str(bundle.resolve()),
                          "resources_sha256": registry["bundle"]["resources_sha256"]}
    (bundle / "registry.json").write_text(json.dumps(registry))

    def handler(request):
        return httpx.Response(200, json={"answer": "Macau", "model": "m", "candidates": [],
                                         "citations": [], "hop_trace": [], "timings_ms": {}})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.eval_mmqa_retrieval.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    output = tmp_path / "results-skip"
    args = parse_args(["--bundle", str(bundle), "--output", str(output),
                       "--missing-candidates", "skip"])
    assert await run(args) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["questions"] == 2 and summary["skipped_questions"] == 1
    assert summary["skipped"] == [{"qid": "q3", "missing_resources": ["txt999"]}]
