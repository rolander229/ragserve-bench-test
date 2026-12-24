"""Tests for persistent local ingestion jobs."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.core.errors import (
    ActiveJobConflict,
    IdempotencyConflict,
    JobLeaseLost,
    JobNotCancellable,
)
from src.core.jobs import SQLiteJobRepository


def test_sqlite_repository_readiness(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))

    assert repository.is_ready() is True


def test_job_survives_repository_restart(tmp_path):
    database = tmp_path / "metadata.db"
    repository = SQLiteJobRepository(str(database))
    created = repository.create("document-1", "/objects/document-1/file.txt")
    repository.update(created.id, "completed", chunks=3)

    reopened = SQLiteJobRepository(str(database))
    job = reopened.get(created.id)

    assert job.document_id == "document-1"
    assert job.status == "completed"
    assert job.chunks == 3


def test_cancel_is_idempotent(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")

    first = repository.cancel(created.id)
    second = repository.cancel(created.id)

    assert first.status == "cancelled"
    assert second.status == "cancelled"


def test_cancel_does_not_replace_terminal_state(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    repository.update(created.id, "failed", error="broken")

    job = repository.cancel(created.id)

    assert job.status == "failed"
    assert job.error == "broken"


def test_worker_update_does_not_replace_cancelled_state(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    repository.cancel(created.id)

    updated = repository.update(created.id, "completed", chunks=3)

    assert updated.status == "cancelled"
    assert updated.chunks is None


def test_terminal_job_can_record_cleanup_error(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    repository.cancel(created.id)

    recorded = repository.record_job_error(created.id, "cleanup failed")

    assert recorded.status == "cancelled"
    assert recorded.error == "cleanup failed"


def test_touch_job_preserves_running_progress(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    running = repository.update(created.id, "running", chunks=3)

    repository.touch_job(running.id)

    refreshed = repository.get_job(running.id)
    assert refreshed.status == "running"
    assert refreshed.chunks == 3


def test_touch_job_reports_lease_lost_after_recovery(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")

    with pytest.raises(JobLeaseLost):
        repository.touch_job(created.id)


def test_touch_job_allows_cooperative_cancel_cleanup(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    running = repository.update(created.id, "running")
    repository.cancel(running.id)

    repository.touch_job(running.id)


def test_job_lease_owner_guards_touch_and_update(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    running = repository.claim_pending_job("worker-a")

    assert running.id == created.id
    assert running.lease_owner == "worker-a"
    with pytest.raises(JobLeaseLost):
        repository.touch_job(running.id, "worker-b")
    with pytest.raises(JobLeaseLost):
        repository.update_job(
            running.id,
            "completed",
            chunks=1,
            lease_owner="worker-b",
        )

    completed = repository.update_job(
        running.id,
        "completed",
        chunks=1,
        lease_owner="worker-a",
    )
    assert completed.lease_owner is None


def test_stale_recovery_clears_lease_owner(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt")
    running = repository.claim_pending_job("worker-a")
    with repository._connect() as connection:
        connection.execute(
            "UPDATE jobs SET updated_at = ? WHERE id = ?",
            ("2000-01-01T00:00:00+00:00", running.id),
        )

    assert repository.recover_stale_jobs(60) == 1
    recovered = repository.get_job(created.id)
    assert recovered.status == "pending"
    assert recovered.lease_owner is None


def test_existing_sqlite_schema_adds_lease_owner_column(tmp_path):
    database = tmp_path / "metadata.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                object_path TEXT NOT NULL,
                operation TEXT NOT NULL DEFAULT 'ingest',
                status TEXT NOT NULL,
                error TEXT,
                chunks INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

    repository = SQLiteJobRepository(str(database))
    with repository._connect() as connection:
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(jobs)")
        }

    assert "lease_owner" in columns
    with repository._connect() as connection:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert "job_idempotency_keys" in tables


def test_idempotency_key_reuses_terminal_job(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create(
        "document-1",
        "/objects/file.txt",
        "delete",
        "delete-request",
    )
    repository.update_job(created.id, "completed")

    repeated = repository.create_job(
        "document-1",
        "/objects/file.txt",
        "delete",
        "delete-request",
    )

    assert repeated.id == created.id
    assert repeated.status == "completed"


def test_multiple_idempotency_keys_can_reference_active_job(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    first = repository.create(
        "document-1", "/objects/file.txt", "reindex", "request-a"
    )
    alias = repository.create_job(
        "document-1", "/objects/file.txt", "reindex", "request-b"
    )
    repository.update_job(first.id, "completed")

    repeated_alias = repository.create_job(
        "document-1", "/objects/file.txt", "reindex", "request-b"
    )

    assert alias.id == first.id
    assert repeated_alias.id == first.id
    assert repeated_alias.status == "completed"


def test_idempotency_key_rejects_different_mutation(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    repository.create(
        "document-1", "/objects/one.txt", "delete", "shared-key"
    )

    with pytest.raises(IdempotencyConflict):
        repository.create(
            "document-2", "/objects/two.txt", "delete", "shared-key"
        )


def test_concurrent_idempotent_mutation_creates_one_job(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))

    def create_job(_):
        return repository.create(
            "document-1", "/objects/file.txt", "delete", "request-key"
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = list(executor.map(create_job, range(2)))

    assert len({job.id for job in jobs}) == 1


def test_running_delete_cannot_be_cancelled(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create(
        "document-1", "/objects/file.txt", operation="delete"
    )
    running = repository.update(created.id, "running")

    with pytest.raises(JobNotCancellable):
        repository.cancel(running.id)

    assert repository.get_job(running.id).status == "running"


def test_pending_delete_can_be_cancelled(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create(
        "document-1", "/objects/file.txt", operation="delete"
    )

    assert repository.cancel(created.id).status == "cancelled"


def test_running_reindex_cannot_be_cancelled(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create(
        "document-1", "/objects/file.txt", operation="reindex"
    )
    running = repository.update(created.id, "running")

    with pytest.raises(JobNotCancellable):
        repository.cancel(running.id)

    assert repository.get_job(running.id).status == "running"


def test_document_rejects_a_different_active_mutation(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    created = repository.create("document-1", "/objects/file.txt", "ingest")

    with pytest.raises(ActiveJobConflict):
        repository.create("document-1", "/objects/file.txt", "delete")

    assert repository.create(
        "document-1", "/objects/file.txt", "ingest"
    ).id == created.id


def test_completed_ingest_is_idempotent_while_document_is_ready(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    document = repository.create_document(
        "document.txt", "documents/document.txt", "checksum"
    )
    completed = repository.create_job(document.id, document.object_key)
    repository.update_job(completed.id, "completed", chunks=1)
    repository.update_document_status(document.id, "ready")

    duplicate = repository.create_job(document.id, document.object_key)

    assert duplicate.id == completed.id
    assert duplicate.status == "completed"


def test_failed_document_can_create_a_new_ingest_job(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    document = repository.create_document(
        "document.txt", "documents/document.txt", "checksum"
    )
    failed = repository.create_job(document.id, document.object_key)
    repository.update_job(failed.id, "failed", error="failed")
    repository.update_document_status(document.id, "failed")

    retry = repository.create_job(document.id, document.object_key)

    assert retry.id != failed.id
    assert retry.status == "pending"


def test_list_documents_returns_newest_first(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    first = repository.create_document("first.txt", "documents/1", "checksum-1")
    second = repository.create_document("second.txt", "documents/2", "checksum-2")

    documents = repository.list_documents(limit=10)

    assert [document.id for document in documents] == [second.id, first.id]
    assert documents[0].created_at is not None


def test_list_documents_filters_by_status(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    document = repository.create_document("first.txt", "documents/1", "checksum-1")
    repository.update_document_status(document.id, "ready")

    assert len(repository.list_documents(status="ready")) == 1
    assert repository.list_documents(status="failed") == []


def test_list_jobs_includes_document_filename(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    document = repository.create_document("report.pdf", "documents/1", "checksum-1")
    repository.create_job(document.id, "documents/1/report.pdf")

    jobs = repository.list_jobs()

    assert len(jobs) == 1
    assert jobs[0].document_id == document.id
    assert jobs[0].document_filename == "report.pdf"
    assert jobs[0].stage == "preprocess"
    assert jobs[0].created_at is not None


def test_list_jobs_filters_by_status_and_document(tmp_path):
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    first = repository.create_document("first.txt", "documents/1", "checksum-1")
    second = repository.create_document("second.txt", "documents/2", "checksum-2")
    repository.create_job(first.id, "documents/1/first.txt")
    pending = repository.create_job(second.id, "documents/2/second.txt")
    repository.cancel_job(pending.id)

    assert len(repository.list_jobs(status="pending")) == 1
    assert len(repository.list_jobs(document_id=second.id)) == 1
    assert repository.list_jobs(status="completed") == []
