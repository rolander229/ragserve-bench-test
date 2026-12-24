import json

import httpx
import pytest

from scripts.benchmark_ingestion import ingest_document, load_documents, run, parse_args


def document(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text("Distinctive benchmark passage")
    return load_documents([path])[0]


@pytest.mark.asyncio
async def test_retrieval_readiness_requires_matching_document_id(tmp_path):
    probes = 0

    def handler(request):
        nonlocal probes
        if request.method == "POST" and request.url.path.endswith("/documents"):
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 2})
        if "/documents/" in request.url.path:
            return httpx.Response(200, json={"status": "ready"})
        probes += 1
        return httpx.Response(200, json={"results": [{"metadata": {
            "document_id": "other" if probes == 1 else "d"}}]})

    item = document(tmp_path)
    item["query"] = "Distinctive benchmark passage"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        record = await ingest_document(client, item, base_url="http://gateway",
                                       poll_interval_seconds=0.001, timeout_seconds=1,
                                       readiness="retrieval")
    assert record["success"] is True
    assert probes == 2
    assert record["retrieval_ready_latency_ms"] > record["processing_complete_latency_ms"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status,chunks,code", [
    ("completed", 0, "empty_document"), ("failed", None, "failed"),
    ("cancelled", None, "cancelled"),
])
async def test_failed_and_empty_jobs_are_not_successful_documents(tmp_path, status, chunks, code):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        return httpx.Response(200, json={"status": status, "chunks": chunks})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row = await ingest_document(client, document(tmp_path), base_url="http://gateway",
                                    poll_interval_seconds=0.001, timeout_seconds=1)
    assert not row["success"]
    assert row["error_code"] == code


@pytest.mark.asyncio
async def test_reused_completed_document_does_not_inflate_ingestion_throughput(tmp_path):
    def handler(request):
        assert request.method == "POST"
        return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "completed"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row = await ingest_document(client, document(tmp_path), base_url="http://gateway",
                                    poll_interval_seconds=0.001, timeout_seconds=1)
    assert row["reused"] and not row["success"]


@pytest.mark.asyncio
async def test_document_lifecycle_has_a_deadline(tmp_path):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        return httpx.Response(200, json={"status": "processing"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row = await ingest_document(client, document(tmp_path), base_url="http://gateway",
                                    poll_interval_seconds=0.002, timeout_seconds=0.015)
    assert not row["success"] and row["timed_out"]


@pytest.mark.asyncio
async def test_ready_status_alone_does_not_pass_retrieval_readiness(tmp_path):
    def handler(request):
        if request.method == "POST" and request.url.path.endswith("/documents"):
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 1})
        if "/documents/" in request.url.path:
            return httpx.Response(200, json={"status": "ready"})
        return httpx.Response(200, json={"results": []})

    item = document(tmp_path)
    item["query"] = "probe"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        row = await ingest_document(client, item, base_url="http://gateway",
                                    poll_interval_seconds=0.002, timeout_seconds=0.02,
                                    readiness="retrieval")
    assert row["processing_complete_latency_ms"] is not None
    assert row["retrieval_ready_latency_ms"] is None
    assert not row["success"] and row["timed_out"]


def test_duplicate_corpus_and_missing_probe_are_rejected_before_upload(tmp_path):
    item = document(tmp_path)
    copy = tmp_path / "copy.md"
    copy.write_bytes(item["path"].read_bytes())
    with pytest.raises(ValueError, match="duplicate document"):
        load_documents([tmp_path])
    with pytest.raises(ValueError, match="missing retrieval probe"):
        load_documents([item["path"]], require_probes=True)


@pytest.mark.asyncio
async def test_status_run_writes_bundle_without_claiming_retrieval_visibility(tmp_path, monkeypatch):
    item = document(tmp_path)
    output = tmp_path / "results"

    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 2})
        return httpx.Response(200, json={"status": "ready"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.benchmark_ingestion.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    args = parse_args(["--documents", str(item["path"]), "--output", str(output), "--slo-ms", "1000"])
    assert await run(args) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["successful_documents"] == 1
    assert summary["documents_per_second"] == pytest.approx(1 / summary["measurement_seconds"])
    assert summary["retrieval_ready_documents_per_second"] is None
    assert summary["retrieval_ready_latency_ms"]["p50_ms"] is None
    assert (output / "manifest.json").exists()
    assert (output / "requests.jsonl").exists()
