import json

import httpx
import pytest

from scripts.ingest_mmqa import parse_args, resume_ready, run
from src.benchmarking import sha256_file, write_jsonl
from src.mmqa_ingest import (
    build_artifacts, build_registry, document_ids_for_resources, load_registry,
    plan_summary, registry_records, resources_for_documents, upload_artifact,
    write_registry,
)


def make_bundle(tmp_path, *, duplicate_text=False):
    """Build a three-resource bundle with one text, one split table and one image."""
    bundle = tmp_path / "bundle"
    (bundle / "corpus/text").mkdir(parents=True)
    (bundle / "corpus/table/tbl000").mkdir(parents=True)
    text = bundle / "corpus/text/txt000.md"
    text.write_text("# Text resource\n\nResource ID: txt000\n\nAlice went to Macau.\n")
    rows = []
    for index in range(2):
        row = bundle / "corpus/table/tbl000" / f"rows-{index:04d}.md"
        row.write_text(f"# Table resource\n\n| year | city |\n| --- | --- |\n| {index} | Macau |\n")
        rows.append(row)
    image = tmp_path / "image000.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0 fake jpeg bytes")
    resources = [
        {"id": "txt000", "modality": "text", "title": "Text", "url": "https://example/text",
         "artifacts": [{"path": "corpus/text/txt000.md", "sha256": sha256_file(text)}]},
        {"id": "tbl000", "modality": "table", "title": "Table", "url": "https://example/table",
         "artifacts": [{"path": f"corpus/table/tbl000/rows-{index:04d}.md",
                        "sha256": sha256_file(row)} for index, row in enumerate(rows)]},
        {"id": "img000", "modality": "image", "title": "Image", "url": "https://example/image",
         "path": str(image), "sha256": sha256_file(image), "byte_size": image.stat().st_size},
    ]
    if duplicate_text:
        copy = bundle / "corpus/text/txt001.md"
        copy.write_bytes(text.read_bytes())
        resources.append({"id": "txt001", "modality": "text", "title": "Text copy",
                          "url": "https://example/text-copy",
                          "artifacts": [{"path": "corpus/text/txt001.md", "sha256": sha256_file(copy)}]})
    write_jsonl(bundle / "resources.jsonl", resources)
    return bundle


def records_for(artifacts, *, document_id=None, success=True, reused=False):
    return {item.key: {"key": item.key, "resource_id": item.resource_id,
                       "modality": item.modality, "path": item.source, "filename": item.filename,
                       "sha256": item.sha256, "byte_size": item.byte_size,
                       "document_id": document_id or f"doc-{item.key}", "job_id": "job",
                       "chunks": 1, "success": success, "reused": reused, "resumed": False}
            for item in artifacts}


def test_plan_keeps_table_row_groups_on_one_resource(tmp_path):
    artifacts = build_artifacts(make_bundle(tmp_path))
    assert [item.filename for item in artifacts] == [
        "mmqa-text-txt000.md", "mmqa-table-tbl000-rows-0000.md",
        "mmqa-table-tbl000-rows-0001.md", "mmqa-image-img000.jpg"]
    assert plan_summary(artifacts) == {
        "resources": 3, "artifacts": 4,
        "artifact_counts": {"text": 1, "table": 2, "image": 1},
        "bytes": sum(item.byte_size for item in artifacts)}
    table = [item for item in artifacts if item.modality == "table"]
    assert {item.resource_id for item in table} == {"tbl000"}
    assert build_artifacts(make_bundle(tmp_path / "text-only"), modalities=["text"])[0].modality == "text"


def test_plan_rejects_corrupted_or_missing_content(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "corpus/text/txt000.md").write_text("tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        build_artifacts(bundle)
    bundle = make_bundle(tmp_path / "missing-image")
    image = tmp_path / "missing-image" / "image000.jpg"
    image.unlink()
    with pytest.raises(FileNotFoundError, match="missing artifact"):
        build_artifacts(bundle)


def test_table_row_groups_map_back_to_the_original_table(tmp_path):
    artifacts = build_artifacts(make_bundle(tmp_path))
    records = records_for(artifacts)
    registry = build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    table_documents = [records[item.key]["document_id"] for item in artifacts
                       if item.modality == "table"]
    assert len(set(table_documents)) == 2
    assert resources_for_documents(registry, table_documents) == ["tbl000"]
    assert document_ids_for_resources(registry, ["tbl000"]) == sorted(table_documents)
    assert document_ids_for_resources(registry, ["img000"]) == [
        records[item.key]["document_id"] for item in artifacts if item.modality == "image"]
    assert registry["counts"]["resources"] == 3
    assert registry["counts"]["documents"] == 4
    stored = registry_records(load_roundtrip(registry))
    assert set(stored) == set(records)
    assert stored["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"] == \
        records["table/tbl000/corpus/table/tbl000/rows-0000.md"]["document_id"]
    assert stored["text/txt000/corpus/text/txt000.md"]["filename"] == "mmqa-text-txt000.md"
    assert stored["image/img000/" + str(tmp_path / "image000.jpg")]["byte_size"] == \
        records[next(key for key in records if key.startswith("image/"))]["byte_size"]


def load_roundtrip(registry):
    return json.loads(json.dumps(registry))


def test_identical_content_is_recorded_against_every_resource(tmp_path):
    artifacts = build_artifacts(make_bundle(tmp_path, duplicate_text=True))
    records = records_for(artifacts)
    shared = [item for item in artifacts if item.resource_id in {"txt000", "txt001"}]
    for item in shared:
        records[item.key]["document_id"] = "doc-shared"
    registry = build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    assert registry["documents"]["doc-shared"]["resource_ids"] == ["txt000", "txt001"]
    assert registry["counts"]["shared_documents"] == 1
    assert resources_for_documents(registry, ["doc-shared"]) == ["txt000", "txt001"]


def test_failed_artifacts_are_reported_in_the_registry(tmp_path):
    artifacts = build_artifacts(make_bundle(tmp_path))
    records = records_for(artifacts)
    records[artifacts[0].key].update(success=False, document_id=None,
                                     error="boom", error_code="backend_unavailable")
    registry = build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    assert registry["counts"]["failed_artifacts"] == 1
    assert registry["failures"] == [{"resource_id": artifacts[0].resource_id,
                                     "path": artifacts[0].source, "error": "boom",
                                     "error_code": "backend_unavailable"}]
    with pytest.raises(ValueError, match="missing ingest records"):
        build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                       artifacts=artifacts, records={})
    partial = build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                             artifacts=artifacts, records=records,
                             require_complete=False)
    assert partial["counts"]["artifacts"] == 4
    checkpoint = build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                                artifacts=artifacts,
                                records={artifacts[0].key: records[artifacts[0].key]},
                                require_complete=False)
    assert checkpoint["counts"] == {"resources": 1, "artifacts": 1, "documents": 0,
                                    "failed_artifacts": 1, "shared_documents": 0}


def test_failures_without_a_message_still_count_as_failures(tmp_path):
    artifacts = build_artifacts(make_bundle(tmp_path))
    records = records_for(artifacts)
    records[artifacts[0].key].update(success=False, document_id=None, error="",
                                     error_code="ReadError")
    registry = build_registry(bundle=tmp_path / "bundle", gateway_url="http://gateway",
                              artifacts=artifacts, records=records)
    assert registry["counts"]["failed_artifacts"] == 1
    assert registry["failures"] == [{"resource_id": artifacts[0].resource_id,
                                     "path": artifacts[0].source, "error": "ReadError",
                                     "error_code": "ReadError"}]


@pytest.mark.asyncio
async def test_upload_waits_for_a_ready_document(tmp_path):
    states = ["pending", "completed"]

    def handler(request):
        if request.method == "POST":
            assert "corpus/text/txt000.md" not in str(request.url)
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": states.pop(0), "chunks": 3})
        return httpx.Response(200, json={"status": "ready"})

    item = build_artifacts(make_bundle(tmp_path))[0]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        record = await upload_artifact(client, item, base_url="http://gateway",
                                       poll_interval_seconds=0.001, timeout_seconds=1)
    assert record["success"] and record["chunks"] == 3 and not record["reused"]
    assert record["document_id"] == "d" and record["document_status"] == "ready"
    assert record["filename"] == "mmqa-text-txt000.md"


@pytest.mark.asyncio
async def test_reused_document_is_still_verified_ready(tmp_path):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "completed"})
        return httpx.Response(200, json={"status": "ready"})

    item = build_artifacts(make_bundle(tmp_path))[0]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        record = await upload_artifact(client, item, base_url="http://gateway",
                                       poll_interval_seconds=0.001, timeout_seconds=1)
    assert record["success"] and record["reused"]


@pytest.mark.asyncio
@pytest.mark.parametrize("job,code,message", [
    ({"status": "failed", "error": "boom", "error_code": "backend_unavailable"},
     "backend_unavailable", "boom"),
    ({"status": "cancelled"}, "cancelled", "cancelled"),
    ({"status": "completed", "chunks": 0}, "empty_document", "no chunks"),
    ({"status": "completed", "chunks": None}, "empty_document", "no chunks"),
])
async def test_unsuccessful_jobs_never_claim_success(tmp_path, job, code, message):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        return httpx.Response(200, json=job)

    item = build_artifacts(make_bundle(tmp_path))[0]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        record = await upload_artifact(client, item, base_url="http://gateway",
                                       poll_interval_seconds=0.001, timeout_seconds=1)
    assert not record["success"] and record["error_code"] == code
    assert message in record["error"]


@pytest.mark.asyncio
async def test_document_that_never_becomes_ready_fails_the_deadline(tmp_path):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "j", "document_id": "d", "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "processing"})
        return httpx.Response(200, json={"status": "ready"})

    item = build_artifacts(make_bundle(tmp_path))[0]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        record = await upload_artifact(client, item, base_url="http://gateway",
                                       poll_interval_seconds=0.002, timeout_seconds=0.02)
    assert not record["success"] and record["timed_out"]
    assert record["error_code"] == "ingestion_timeout"


@pytest.mark.asyncio
async def test_dry_run_writes_a_plan_without_contacting_the_gateway(tmp_path):
    bundle = make_bundle(tmp_path)
    output = tmp_path / "results"

    def handler(request):
        raise AssertionError("dry run must not contact the gateway")

    client_type = httpx.AsyncClient
    import scripts.ingest_mmqa as module
    original = module.httpx.AsyncClient
    module.httpx.AsyncClient = lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs)
    try:
        args = parse_args(["--bundle", str(bundle), "--output", str(output), "--dry-run"])
        assert await run(args) == 0
    finally:
        module.httpx.AsyncClient = original
    plan = json.loads((output / "plan.json").read_text())
    assert plan["summary"]["artifacts"] == 4
    assert not (bundle / "registry.json").exists()


@pytest.mark.asyncio
async def test_run_records_the_registry_and_resumes_ready_documents(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path)
    output = tmp_path / "results"
    uploads = {"documents": 0, "jobs": 0}

    def handler(request):
        if request.method == "POST" and request.url.path.endswith("/documents"):
            uploads["documents"] += 1
            return httpx.Response(202, json={"job_id": f"j{uploads['documents']}",
                                             "document_id": f"d{uploads['documents']}",
                                             "status": "pending"})
        if "/jobs/" in request.url.path:
            uploads["jobs"] += 1
            return httpx.Response(200, json={"status": "completed", "chunks": 2})
        return httpx.Response(200, json={"status": "ready"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.ingest_mmqa.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    args = parse_args(["--bundle", str(bundle), "--output", str(output), "--concurrency", "2"])
    assert await run(args) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["successful_artifacts"] == 4 and summary["failed_artifacts"] == 0
    assert summary["documents"] == 4 and summary["chunks"] == 8
    assert summary["text_successful_artifacts"] == 1
    assert summary["table_successful_artifacts"] == 2
    assert json.loads((output / "manifest.json").read_text())["registry"] == str(bundle / "registry.json")
    first_uploads = uploads["documents"]

    resumed_output = tmp_path / "results-resumed"
    args = parse_args(["--bundle", str(bundle), "--output", str(resumed_output)])
    assert await run(args) == 0
    assert uploads["documents"] == first_uploads
    resumed = json.loads((resumed_output / "summary.json").read_text())
    assert resumed["resumed_artifacts"] == 4 and resumed["artifacts_per_second"] == 0.0


@pytest.mark.asyncio
async def test_stale_documents_are_uploaded_again(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path)
    registry = tmp_path / "registry.json"
    uploads = {"documents": 0, "gone": False}

    def handler(request):
        if request.method == "POST" and request.url.path.endswith("/documents"):
            uploads["documents"] += 1
            if uploads["gone"]:
                return httpx.Response(202, json={"job_id": "j2", "document_id": "d2",
                                                 "status": "pending"})
            return httpx.Response(202, json={"job_id": "j1", "document_id": "d1",
                                             "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 1})
        if uploads["gone"] and request.url.path.endswith("/documents/d1"):
            return httpx.Response(404, json={"detail": "gone"})
        return httpx.Response(200, json={"status": "ready"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.ingest_mmqa.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    args = parse_args(["--bundle", str(bundle), "--registry", str(registry),
                       "--output", str(tmp_path / "results")])
    assert await run(args) == 0
    assert uploads["documents"] == 4
    uploads["gone"] = True
    args = parse_args(["--bundle", str(bundle), "--registry", str(registry),
                       "--output", str(tmp_path / "results-stale")])
    assert await run(args) == 0
    assert uploads["documents"] == 8
    assert json.loads((tmp_path / "results-stale" / "summary.json").read_text())[
        "resumed_artifacts"] == 0
    refreshed = json.loads(registry.read_text())
    assert refreshed["counts"] == {"resources": 3, "artifacts": 4, "documents": 1,
                                   "failed_artifacts": 0, "shared_documents": 1}
    assert all(entry["document_id"] == "d2" for resource in refreshed["resources"].values()
               for entry in resource["artifacts"])


@pytest.mark.asyncio
async def test_partial_reruns_merge_into_one_registry(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path)
    registry = tmp_path / "registry.json"
    uploads = {"documents": 0}

    def handler(request):
        if request.method == "POST":
            uploads["documents"] += 1
            return httpx.Response(202, json={"job_id": f"j{uploads['documents']}",
                                             "document_id": f"d{uploads['documents']}",
                                             "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 1})
        return httpx.Response(200, json={"status": "ready"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.ingest_mmqa.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    common = ["--bundle", str(bundle), "--registry", str(registry)]
    assert await run(parse_args(common + ["--modalities", "text",
                                          "--output", str(tmp_path / "text-results")])) == 0
    assert json.loads(registry.read_text())["counts"]["artifacts"] == 1
    assert await run(parse_args(common + ["--modalities", "image",
                                          "--output", str(tmp_path / "image-results")])) == 0
    merged = json.loads(registry.read_text())
    assert merged["counts"] == {"resources": 2, "artifacts": 2, "documents": 2,
                                "failed_artifacts": 0, "shared_documents": 0}
    assert set(merged["resources"]) == {"txt000", "img000"}
    assert merged["resources"]["txt000"]["artifacts"][0]["document_id"] == "d1"
    assert merged["resources"]["img000"]["artifacts"][0]["document_id"] == "d2"
    assert uploads["documents"] == 2


@pytest.mark.asyncio
async def test_checkpoints_persist_partial_progress(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path)
    registry = tmp_path / "registry.json"
    uploads = {"documents": 0}

    def handler(request):
        if request.method == "POST":
            uploads["documents"] += 1
            return httpx.Response(202, json={"job_id": f"j{uploads['documents']}",
                                             "document_id": f"d{uploads['documents']}",
                                             "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 1})
        return httpx.Response(200, json={"status": "ready"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.ingest_mmqa.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    written = []

    def capture(path, value):
        written.append(json.loads(json.dumps(value)))
        write_registry(path, value)

    monkeypatch.setattr("scripts.ingest_mmqa.write_registry", capture)
    args = parse_args(["--bundle", str(bundle), "--registry", str(registry),
                       "--concurrency", "1", "--checkpoint-interval-seconds", "0",
                       "--output", str(tmp_path / "results")])
    assert await run(args) == 0
    assert len(written) >= 5
    assert min(item["counts"]["artifacts"] for item in written[:-1]) < 4
    assert written[-1]["counts"]["artifacts"] == 4
    assert json.loads(registry.read_text())["counts"]["artifacts"] == 4


@pytest.mark.asyncio
async def test_a_failed_checkpoint_does_not_fail_the_artifact(tmp_path, monkeypatch, capsys):
    bundle = make_bundle(tmp_path)
    registry = tmp_path / "registry.json"
    uploads = {"documents": 0}

    def handler(request):
        if request.method == "POST":
            uploads["documents"] += 1
            return httpx.Response(202, json={"job_id": f"j{uploads['documents']}",
                                             "document_id": f"d{uploads['documents']}",
                                             "status": "pending"})
        if "/jobs/" in request.url.path:
            return httpx.Response(200, json={"status": "completed", "chunks": 1})
        return httpx.Response(200, json={"status": "ready"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("scripts.ingest_mmqa.httpx.AsyncClient",
                        lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    calls = {"count": 0}

    def flaky(path, value):
        calls["count"] += 1
        if calls["count"] == 1:
            raise OSError("disk full")
        write_registry(path, value)

    monkeypatch.setattr("scripts.ingest_mmqa.write_registry", flaky)
    args = parse_args(["--bundle", str(bundle), "--registry", str(registry),
                       "--concurrency", "1", "--checkpoint-interval-seconds", "0",
                       "--output", str(tmp_path / "results")])
    assert await run(args) == 0
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["successful_artifacts"] == 4 and summary["failed_artifacts"] == 0
    assert calls["count"] >= 5
    assert "checkpoint failed" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_registry_from_another_bundle_is_rejected(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path)
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"schema_version": "ragbench-mmqa-registry/v1",
                                    "bundle": {"path": "/elsewhere"},
                                    "resources": {}, "documents": {}}))
    args = parse_args(["--bundle", str(bundle), "--registry", str(registry),
                       "--output", str(tmp_path / "results")])
    with pytest.raises(ValueError, match="use --fresh"):
        await run(args)


@pytest.mark.asyncio
async def test_resume_check_survives_transient_gateway_errors():
    attempts = {"count": 0}

    def handler(request):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"detail": "busy"})
        return httpx.Response(200, json={"status": "ready"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await resume_ready(client, "http://gateway", "d", attempts=3)
    assert attempts["count"] == 2


@pytest.mark.asyncio
async def test_resume_check_reuploads_when_verification_keeps_failing(capsys):
    def handler(request):
        return httpx.Response(503, json={"detail": "busy"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert not await resume_ready(client, "http://gateway", "d", attempts=2)
    assert "re-uploading" in capsys.readouterr().out
