"""Opt-in integration tests for the PostgreSQL metadata repository."""

import os
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from src.core.errors import (
    ActiveJobConflict,
    IdempotencyConflict,
    JobLeaseLost,
    JobNotCancellable,
)
from src.storage.postgres import PostgresMetadataRepository
from src.storage.postgres_objects import PostgresObjectStore

POSTGRES_DSN = os.getenv("RAG_TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(
    not POSTGRES_DSN,
    reason="RAG_TEST_POSTGRES_DSN is not configured",
)


@pytest.fixture
def postgres_repository():
    import psycopg
    from psycopg import conninfo, sql

    schema = f"ragbench_test_{uuid4().hex}"
    with psycopg.connect(POSTGRES_DSN, autocommit=True) as connection:
        connection.execute(
            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
        )
    isolated_dsn = conninfo.make_conninfo(
        POSTGRES_DSN,
        options=f"-c search_path={schema}",
    )
    repository = PostgresMetadataRepository(isolated_dsn)
    try:
        yield repository
    finally:
        with psycopg.connect(POSTGRES_DSN, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


def test_postgres_schema_and_job_lifecycle(postgres_repository):
    repository = postgres_repository
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda _: repository.initialize(), range(2)))
    document = repository.create_document(
        "document.txt", "documents/document.txt", "checksum"
    )
    duplicate = repository.create_document(
        "document.txt", "documents/document.txt", "checksum"
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = list(
            executor.map(
                lambda _: repository.create_job(
                    document.id, document.object_key
                ),
                range(2),
            )
        )
    job, duplicate_job = jobs

    assert duplicate.id == document.id
    assert duplicate_job.id == job.id
    with pytest.raises(ActiveJobConflict):
        repository.create_job(document.id, document.object_key, "delete")
    assert repository.claim_pending_job().id == job.id
    assert repository.cancel_job(job.id).status == "cancelled"
    assert repository.update_job(job.id, "completed").status == "cancelled"

    with repository._connect() as connection:
        tables = {
            row["tablename"]
            for row in connection.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = current_schema()"
            )
        }
    assert {
        "projects",
        "documents",
        "jobs",
        "job_idempotency_keys",
        "pipelines",
        "experiments",
        "runs",
        "artifacts",
        "audit_events",
    } <= tables


def test_postgres_object_store_lifecycle(postgres_repository, tmp_path):
    store = PostgresObjectStore(postgres_repository.dsn)
    store.initialize()
    content = b"durable multi-service ingestion"

    assert store.is_ready()
    assert store.put("documents/test.md", BytesIO(content), len(content)) == (
        "documents/test.md"
    )

    destination = tmp_path / "downloaded.md"
    store.download("documents/test.md", str(destination))
    assert destination.read_bytes() == content

    store.delete("documents/test.md")
    with pytest.raises(KeyError):
        store.download("documents/test.md", str(destination))


def test_postgres_object_store_rejects_invalid_keys(postgres_repository):
    store = PostgresObjectStore(postgres_repository.dsn)

    with pytest.raises(ValueError, match="Invalid object key"):
        store.put("../escape.txt", BytesIO(b"x"), 1)


def test_postgres_claims_jobs_once_across_workers(postgres_repository):
    repository = postgres_repository
    repository.initialize()
    for index in range(2):
        document = repository.create_document(
            f"document-{index}.txt",
            f"documents/document-{index}.txt",
            f"checksum-{index}",
        )
        repository.create_job(document.id, document.object_key)

    with ThreadPoolExecutor(max_workers=2) as executor:
        claimed = list(
            executor.map(repository.claim_pending_job, ("worker-a", "worker-b"))
        )

    assert None not in claimed
    assert len({job.id for job in claimed}) == 2
    assert {job.lease_owner for job in claimed} == {"worker-a", "worker-b"}


def test_postgres_running_delete_cannot_be_cancelled(postgres_repository):
    repository = postgres_repository
    repository.initialize()
    document = repository.create_document(
        "delete.txt", "documents/delete.txt", "delete-checksum"
    )
    created = repository.create_job(
        document.id, document.object_key, operation="delete"
    )
    running = repository.claim_pending_job()

    assert running.id == created.id
    with pytest.raises(JobNotCancellable):
        repository.cancel_job(running.id)

    assert repository.get_job(running.id).status == "running"


def test_postgres_job_lease_tracks_running_state(postgres_repository):
    repository = postgres_repository
    repository.initialize()
    document = repository.create_document(
        "lease.txt", "documents/lease.txt", "lease-checksum"
    )
    pending = repository.create_job(document.id, document.object_key)

    with pytest.raises(JobLeaseLost):
        repository.touch_job(pending.id)

    running = repository.claim_pending_job()
    repository.update_job(running.id, "running", chunks=3)
    repository.touch_job(running.id)
    assert repository.get_job(running.id).chunks == 3


def test_postgres_job_lease_rejects_wrong_owner(postgres_repository):
    repository = postgres_repository
    repository.initialize()
    document = repository.create_document(
        "owned.txt", "documents/owned.txt", "owned-checksum"
    )
    repository.create_job(document.id, document.object_key)
    running = repository.claim_pending_job("worker-a")

    with pytest.raises(JobLeaseLost):
        repository.touch_job(running.id, "worker-b")
    with pytest.raises(JobLeaseLost):
        repository.update_job(
            running.id,
            "completed",
            lease_owner="worker-b",
        )

    completed = repository.update_job(
        running.id,
        "completed",
        lease_owner="worker-a",
    )
    assert completed.lease_owner is None


def test_postgres_completed_ingest_is_idempotent(postgres_repository):
    repository = postgres_repository
    repository.initialize()
    document = repository.create_document(
        "document.txt", "documents/document.txt", "checksum"
    )
    completed = repository.create_job(document.id, document.object_key)
    repository.update_job(completed.id, "completed", chunks=1)
    repository.update_document_status(document.id, "ready")

    duplicate = repository.create_job(document.id, document.object_key)

    assert duplicate.id == completed.id
    assert duplicate.status == "completed"


def test_postgres_mutation_idempotency_survives_terminal_state(
    postgres_repository,
):
    repository = postgres_repository
    repository.initialize()
    first_document = repository.create_document(
        "first.txt", "documents/first.txt", "first-checksum"
    )
    second_document = repository.create_document(
        "second.txt", "documents/second.txt", "second-checksum"
    )
    first = repository.create_job(
        first_document.id,
        first_document.object_key,
        "delete",
        "delete-request",
    )
    repository.update_job(first.id, "completed")

    repeated = repository.create_job(
        first_document.id,
        first_document.object_key,
        "delete",
        "delete-request",
    )
    with pytest.raises(IdempotencyConflict):
        repository.create_job(
            second_document.id,
            second_document.object_key,
            "delete",
            "delete-request",
        )

    assert repeated.id == first.id
    assert repeated.status == "completed"


def test_postgres_concurrent_idempotency_key_creates_one_job(
    postgres_repository,
):
    repository = postgres_repository
    repository.initialize()
    document = repository.create_document(
        "concurrent.txt",
        "documents/concurrent.txt",
        "concurrent-checksum",
    )

    def create_job(_):
        return repository.create_job(
            document.id,
            document.object_key,
            "reindex",
            "concurrent-request",
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = list(executor.map(create_job, range(2)))

    assert len({job.id for job in jobs}) == 1
