"""State transition tests for the persistent ingestion worker."""

import asyncio
import json
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from src.core.jobs import SQLiteJobRepository
from src.core.errors import JobLeaseLost
from src.document_processor import (
    ImageProcessor,
    PDFProcessor,
    ProcessedChunk,
    TextProcessor,
)
from src.ingestion.remote_worker import RemoteIngestionWorker
from src.rpc.generated.ragbench.v1 import services_pb2
from src.storage.filesystem import FileSystemObjectStore

WORKER_ID = "worker-test"


class FakeEmbeddingStub:
    def __init__(self):
        self.requests = []

    async def Embed(self, request, timeout):
        self.requests.append(request)
        return services_pb2.EmbedResponse(
            embeddings=[
                services_pb2.Vector(values=[0.1, 0.2])
                for _ in request.typed_inputs
            ]
        )


class FakeRetrievalStub:
    def __init__(self):
        self.upserts = []
        self.upsert_calls = 0
        self.fail_upsert_call = None
        self.fail_delete_from = None
        self.deleted_documents = []

    async def Upsert(self, request, timeout):
        self.upsert_calls += 1
        if self.upsert_calls == self.fail_upsert_call:
            raise RuntimeError("upsert failed")
        self.upserts.extend(request.records)
        return services_pb2.UpsertResponse(inserted=len(request.records))

    async def DeleteDocument(self, request, timeout):
        self.deleted_documents.append(request.document_id)
        if (
            self.fail_delete_from is not None
            and len(self.deleted_documents) >= self.fail_delete_from
        ):
            raise RuntimeError("cleanup failed")
        self.upserts.clear()
        return services_pb2.DeleteDocumentResponse(deleted=1)


def make_worker(repository, object_store):
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = repository
    worker.object_store = object_store
    worker.embedding = FakeEmbeddingStub()
    worker.retrieval = FakeRetrievalStub()
    worker.rpc_batch_size = 1
    worker.job_heartbeat_seconds = 0.01
    worker.worker_id = WORKER_ID
    worker.processors = {
        "pdf": PDFProcessor(),
        "text": TextProcessor(chunk_size=32, overlap=0),
        "image": ImageProcessor(),
    }
    return worker


@pytest.mark.asyncio
async def test_worker_periodically_recovers_stale_jobs():
    stop_requested = asyncio.Event()
    repository = MagicMock()
    claims = 0

    def claim_pending_job(lease_owner=None):
        nonlocal claims
        claims += 1
        if claims == 2:
            stop_requested.set()
        return None

    repository.claim_pending_job.side_effect = claim_pending_job
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = repository
    worker.worker_id = WORKER_ID
    worker.stale_after_seconds = 600
    worker.recovery_interval_seconds = 0
    worker.poll_seconds = 0.001

    await worker.run_forever(stop_requested)

    assert repository.recover_stale_jobs.call_count == 2
    repository.recover_stale_jobs.assert_called_with(600)


@pytest.mark.asyncio
async def test_job_lease_refreshes_running_job():
    repository = MagicMock()
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = repository
    worker.job_heartbeat_seconds = 0.01
    worker.worker_id = WORKER_ID
    stop_requested = asyncio.Event()
    lease = asyncio.create_task(
        worker._maintain_job_lease("job-1", stop_requested)
    )

    await asyncio.sleep(0.02)
    stop_requested.set()
    await lease

    assert repository.touch_job.call_count >= 1
    repository.touch_job.assert_called_with("job-1", WORKER_ID)


@pytest.mark.asyncio
async def test_job_processing_stops_when_lease_fails():
    repository = MagicMock()
    repository.touch_job.side_effect = RuntimeError("database unavailable")
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = repository
    worker.job_heartbeat_seconds = 0.01
    worker.worker_id = WORKER_ID
    never_finished = asyncio.Event()

    async def process_forever(job):
        await never_finished.wait()

    worker._process = AsyncMock(side_effect=process_forever)
    job = MagicMock(id="job-1")

    with pytest.raises(RuntimeError, match="database unavailable"):
        await worker.process(job)


def create_job(repository, object_store, filename, content):
    object_key = f"documents/{filename}"
    object_store.put(object_key, BytesIO(content), len(content))
    document = repository.create_document(filename, object_key, filename)
    repository.create_job(document.id, object_key)
    return document, repository.claim_pending_job(WORKER_ID)


@pytest.mark.asyncio
async def test_worker_rejects_job_claimed_by_another_owner(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    object_key = "documents/owned.txt"
    objects.put(object_key, BytesIO(b"owned document"), 14)
    document = repository.create_document("owned.txt", object_key, "owned")
    repository.create_job(document.id, object_key)
    job = repository.claim_pending_job("worker-other")
    worker = make_worker(repository, objects)

    with pytest.raises(JobLeaseLost):
        await worker.process(job)

    assert worker.embedding.requests == []
    assert worker.retrieval.deleted_documents == []


@pytest.mark.asyncio
async def test_worker_does_not_cleanup_after_losing_lease(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository,
        objects,
        "lease-lost.txt",
        b"first chunk with enough text second chunk with enough text",
    )
    worker = make_worker(repository, objects)
    original_upsert = worker.retrieval.Upsert

    async def upsert_after_takeover(request, timeout):
        with repository._connect() as connection:
            connection.execute(
                "UPDATE jobs SET lease_owner = ? WHERE id = ?",
                ("worker-other", job.id),
            )
        return await original_upsert(request, timeout)

    worker.retrieval.Upsert = upsert_after_takeover

    with pytest.raises(JobLeaseLost):
        await worker.process(job)

    assert worker.retrieval.deleted_documents == [document.id]


@pytest.mark.asyncio
async def test_worker_dependency_check_covers_storage_and_rpc_targets():
    repository = MagicMock()
    repository.is_ready.return_value = True
    object_store = MagicMock()
    object_store.is_ready.return_value = True
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = repository
    worker.object_store = object_store
    worker.embedding_target = "embedding:50051"
    worker.retrieval_target = "retrieval:50052"

    with patch(
        "src.ingestion.remote_worker.check_target", new_callable=AsyncMock
    ) as check:
        await worker.check_dependencies()

    assert check.await_args_list[0].args == ("embedding:50051",)
    assert check.await_args_list[1].args == ("retrieval:50052",)


@pytest.mark.asyncio
async def test_worker_dependency_check_rejects_unready_storage():
    worker = object.__new__(RemoteIngestionWorker)
    worker.repository = MagicMock()
    worker.repository.is_ready.return_value = False
    worker.object_store = MagicMock()
    worker.object_store.is_ready.return_value = True

    with pytest.raises(RuntimeError, match="Metadata repository"):
        await worker.check_dependencies()


@pytest.mark.asyncio
async def test_worker_persists_chunk_progress_and_ready_state(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository,
        objects,
        "document.txt",
        b"first chunk with enough text second chunk with enough text",
    )
    worker = make_worker(repository, objects)

    await worker.process(job)

    completed = repository.get_job(job.id)
    assert completed.status == "completed"
    assert completed.chunks == len(worker.retrieval.upserts)
    assert completed.chunks > 1
    metadata = json.loads(worker.retrieval.upserts[0].metadata_json)
    assert metadata["content"] == "first chunk with enough text sec"
    assert repository.get_document(document.id).status == "ready"
    assert worker.retrieval.deleted_documents == [document.id]


@pytest.mark.asyncio
async def test_worker_persists_image_candidate_locator(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    buffer = BytesIO()
    Image.new("RGB", (12, 8), "red").save(buffer, format="PNG")
    document, job = create_job(
        repository, objects, "image.png", buffer.getvalue()
    )
    worker = make_worker(repository, objects)

    await worker.process(job)

    request = worker.embedding.requests[0]
    metadata = json.loads(worker.retrieval.upserts[0].metadata_json)
    assert request.typed_inputs[0].image_bytes
    assert metadata["source"] == "documents/image.png"
    assert metadata["type"] == "image"
    assert metadata["width"] == 12
    assert metadata["height"] == 8
    assert metadata["document_id"] == document.id


@pytest.mark.asyncio
async def test_worker_persists_pdf_page_candidate_locator(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository, objects, "document.pdf", b"placeholder PDF"
    )
    worker = make_worker(repository, objects)
    worker.processors["pdf"] = MagicMock()
    worker.processors["pdf"].process.return_value = [
        ProcessedChunk(
            content=Image.new("RGB", (20, 30), "white"),
            modality="image",
            metadata={"type": "pdf_page", "page": 2, "total_pages": 3},
        )
    ]

    await worker.process(job)

    request = worker.embedding.requests[0]
    metadata = json.loads(worker.retrieval.upserts[0].metadata_json)
    assert request.typed_inputs[0].image_bytes
    assert metadata["source"] == "documents/document.pdf"
    assert metadata["type"] == "pdf_page"
    assert metadata["page"] == 2
    assert metadata["total_pages"] == 3
    assert metadata["document_id"] == document.id


@pytest.mark.asyncio
async def test_worker_restores_uploaded_state_when_cancelled(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository, objects, "document.txt", b"cancel this document"
    )
    repository.cancel_job(job.id)
    worker = make_worker(repository, objects)

    await worker.process(job)

    assert repository.get_job(job.id).status == "cancelled"
    assert repository.get_document(document.id).status == "uploaded"
    assert worker.embedding.requests == []


@pytest.mark.asyncio
async def test_worker_marks_document_failed_on_processing_error(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository, objects, "unsupported.bin", b"unsupported"
    )
    worker = make_worker(repository, objects)

    await worker.process(job)

    failed = repository.get_job(job.id)
    assert failed.status == "failed"
    assert "Unsupported document" in failed.error
    assert repository.get_document(document.id).status == "failed"


@pytest.mark.asyncio
async def test_worker_cleans_partial_vectors_after_batch_failure(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository,
        objects,
        "partial.txt",
        b"first chunk with enough text second chunk with enough text",
    )
    worker = make_worker(repository, objects)
    worker.retrieval.fail_upsert_call = 2

    await worker.process(job)

    failed = repository.get_job(job.id)
    assert failed.status == "failed"
    assert failed.error == "upsert failed"
    assert worker.retrieval.upserts == []
    assert worker.retrieval.deleted_documents == [document.id, document.id]
    assert repository.get_document(document.id).status == "failed"


@pytest.mark.asyncio
async def test_cancelled_worker_records_cleanup_failure(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    objects = FileSystemObjectStore(str(tmp_path / "objects"))
    document, job = create_job(
        repository,
        objects,
        "cancel-cleanup.txt",
        b"first chunk with enough text second chunk with enough text",
    )
    worker = make_worker(repository, objects)
    worker.retrieval.fail_delete_from = 2

    original_upsert = worker.retrieval.Upsert

    async def upsert_then_cancel(request, timeout):
        result = await original_upsert(request, timeout)
        repository.cancel_job(job.id)
        return result

    worker.retrieval.Upsert = upsert_then_cancel

    await worker.process(job)

    cancelled = repository.get_job(job.id)
    assert cancelled.status == "cancelled"
    assert "vector cleanup failed: cleanup failed" in cancelled.error
    assert repository.get_document(document.id).status == "failed"
