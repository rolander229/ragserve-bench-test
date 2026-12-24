"""PostgreSQL metadata repository for multi-service deployments."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from src.core.errors import (
    ActiveJobConflict,
    IdempotencyConflict,
    JobLeaseLost,
    JobNotCancellable,
)
from src.core.jobs import Job
from src.core.storage import Document


def _isoformat(value) -> str | None:
    """Render a database timestamp as an ISO 8601 string."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _row_value(row, key: str, default=None):
    try:
        return row[key]
    except (KeyError, IndexError):
        return default


class PostgresMetadataRepository:
    def __init__(self, dsn: str):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("Install 'psycopg[binary]' for PostgreSQL") from exc
        self.psycopg = psycopg
        self.dict_row = dict_row
        self.dsn = dsn

    def _connect(self):
        return self.psycopg.connect(self.dsn, row_factory=self.dict_row)

    def is_ready(self) -> bool:
        try:
            with self._connect() as connection:
                return connection.execute("SELECT 1 AS ready").fetchone()[
                    "ready"
                ] == 1
        except self.psycopg.Error:
            return False

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext('ragbench-schema-v1'))"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id UUID PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id UUID PRIMARY KEY,
                    project_id UUID REFERENCES projects(id),
                    filename TEXT NOT NULL,
                    object_key TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL,
                    UNIQUE (checksum)
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id UUID PRIMARY KEY,
                    document_id UUID NOT NULL REFERENCES documents(id),
                    object_path TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    chunks INTEGER,
                    lease_owner TEXT,
                    stage TEXT NOT NULL DEFAULT 'preprocess',
                    attempt INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                );
                ALTER TABLE jobs ADD COLUMN IF NOT EXISTS lease_owner TEXT;
                ALTER TABLE jobs ADD COLUMN IF NOT EXISTS stage TEXT NOT NULL DEFAULT 'preprocess';
                ALTER TABLE jobs ADD COLUMN IF NOT EXISTS attempt INTEGER NOT NULL DEFAULT 0;
                ALTER TABLE jobs ADD COLUMN IF NOT EXISTS error_code TEXT;
                CREATE TABLE IF NOT EXISTS job_idempotency_keys (
                    key TEXT PRIMARY KEY,
                    job_id UUID NOT NULL REFERENCES jobs(id)
                );
                CREATE INDEX IF NOT EXISTS jobs_pending_idx
                    ON jobs (created_at) WHERE status = 'pending';
                UPDATE jobs
                SET status = 'cancelled',
                    error = 'Superseded during active-job migration'
                WHERE id IN (
                    SELECT id FROM (
                        SELECT id,
                               row_number() OVER (
                                   PARTITION BY document_id
                                   ORDER BY created_at, id
                               ) AS position
                        FROM jobs
                        WHERE status IN ('pending', 'running')
                    ) ranked
                    WHERE position > 1
                );
                DROP INDEX IF EXISTS jobs_active_operation_idx;
                CREATE UNIQUE INDEX IF NOT EXISTS jobs_active_document_idx
                    ON jobs (document_id)
                    WHERE status IN ('pending', 'running');
                CREATE TABLE IF NOT EXISTS pipelines (
                    id UUID PRIMARY KEY,
                    project_id UUID REFERENCES projects(id),
                    name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    definition JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (project_id, name, version)
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    id UUID PRIMARY KEY,
                    project_id UUID REFERENCES projects(id),
                    pipeline_id UUID REFERENCES pipelines(id),
                    name TEXT NOT NULL,
                    definition JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id UUID PRIMARY KEY,
                    experiment_id UUID REFERENCES experiments(id),
                    status TEXT NOT NULL,
                    manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
                    started_at TIMESTAMPTZ,
                    finished_at TIMESTAMPTZ,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    id UUID PRIMARY KEY,
                    run_id UUID REFERENCES runs(id),
                    object_key TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id BIGSERIAL PRIMARY KEY,
                    project_id UUID REFERENCES projects(id),
                    actor TEXT,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT NOT NULL,
                    details JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                );
                """
            )

    def create_document(
        self, filename: str, object_key: str, checksum: str
    ) -> Document:
        document_id = str(uuid4())
        now = datetime.now(timezone.utc)
        with self._connect() as connection:
            row = connection.execute(
                """
                INSERT INTO documents
                    (id, filename, object_key, checksum, status, created_at, updated_at)
                VALUES (%s, %s, %s, %s, 'uploaded', %s, %s)
                ON CONFLICT (checksum) DO UPDATE SET updated_at = EXCLUDED.updated_at
                RETURNING *
                """,
                (document_id, filename, object_key, checksum, now, now),
            ).fetchone()
        return self._document(row)

    def get_document(self, document_id: str) -> Document:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = %s", (document_id,)
            ).fetchone()
        if row is None:
            raise KeyError(document_id)
        return self._document(row)

    def list_documents(
        self, *, limit: int = 50, status: str | None = None
    ) -> list[Document]:
        """Return documents newest first, optionally filtered by status."""
        query = "SELECT * FROM documents"
        parameters: list[object] = []
        if status is not None:
            query += " WHERE status = %s"
            parameters.append(status)
        query += " ORDER BY created_at DESC, id LIMIT %s"
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [self._document(row) for row in rows]

    def list_jobs(
        self,
        *,
        limit: int = 50,
        status: str | None = None,
        document_id: str | None = None,
    ) -> list[Job]:
        """Return jobs newest first, with the owning document filename."""
        query = (
            "SELECT jobs.*, documents.filename AS document_filename "
            "FROM jobs LEFT JOIN documents ON documents.id = jobs.document_id"
        )
        conditions: list[str] = []
        parameters: list[object] = []
        if status is not None:
            conditions.append("jobs.status = %s")
            parameters.append(status)
        if document_id is not None:
            conditions.append("jobs.document_id = %s")
            parameters.append(document_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY jobs.created_at DESC, jobs.id LIMIT %s"
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [self._job(row) for row in rows]

    def create_job(
        self,
        document_id: str,
        object_path: str,
        operation: str = "ingest",
        idempotency_key: str | None = None,
    ) -> Job:
        job_id = str(uuid4())
        now = datetime.now(timezone.utc)
        with self._connect() as connection:
            if idempotency_key is not None:
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (idempotency_key,),
                )
                idempotent = connection.execute(
                    """
                    SELECT jobs.* FROM job_idempotency_keys
                    JOIN jobs ON jobs.id = job_idempotency_keys.job_id
                    WHERE job_idempotency_keys.key=%s
                    """,
                    (idempotency_key,),
                ).fetchone()
                if idempotent is not None:
                    if (
                        str(idempotent["document_id"]) != document_id
                        or idempotent["operation"] != operation
                    ):
                        raise IdempotencyConflict(idempotency_key)
                    return self._job(idempotent)
            document = connection.execute(
                "SELECT status FROM documents WHERE id=%s FOR UPDATE",
                (document_id,),
            ).fetchone()
            if document is None:
                raise KeyError(document_id)
            row = connection.execute(
                """
                SELECT * FROM jobs
                WHERE document_id=%s
                  AND status IN ('pending', 'running')
                """,
                (document_id,),
            ).fetchone()
            if row is not None:
                if row["operation"] != operation:
                    raise ActiveJobConflict(row["operation"], operation)
                if idempotency_key is not None:
                    connection.execute(
                        """
                        INSERT INTO job_idempotency_keys (key, job_id)
                        VALUES (%s, %s)
                        """,
                        (idempotency_key, row["id"]),
                    )
                return self._job(row)
            if operation == "ingest" and document["status"] == "ready":
                row = connection.execute(
                    """
                    SELECT * FROM jobs
                    WHERE document_id=%s
                      AND operation='ingest'
                      AND status='completed'
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (document_id,),
                ).fetchone()
                if row is not None:
                    if idempotency_key is not None:
                        connection.execute(
                            """
                            INSERT INTO job_idempotency_keys (key, job_id)
                            VALUES (%s, %s)
                            """,
                            (idempotency_key, row["id"]),
                        )
                    return self._job(row)
            row = connection.execute(
                """
                INSERT INTO jobs
                    (id, document_id, object_path, operation, status,
                     created_at, updated_at)
                VALUES (%s, %s, %s, %s, 'pending', %s, %s)
                RETURNING jobs.*
                """,
                (
                    job_id,
                    document_id,
                    object_path,
                    operation,
                    now,
                    now,
                ),
            ).fetchone()
            if idempotency_key is not None:
                connection.execute(
                    """
                    INSERT INTO job_idempotency_keys (key, job_id)
                    VALUES (%s, %s)
                    """,
                    (idempotency_key, row["id"]),
                )
        return self._job(row)

    def get_job(self, job_id: str) -> Job:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = %s", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._job(row)

    def claim_pending_job(self, lease_owner: str | None = None) -> Job | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                WITH selected AS (
                    SELECT id FROM jobs WHERE status = 'pending'
                    ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1
                )
                UPDATE jobs
                SET status = 'running', updated_at = now(), lease_owner = %s, attempt = attempt + 1
                WHERE id = (SELECT id FROM selected) RETURNING *
                """,
                (lease_owner,),
            ).fetchone()
        return self._job(row) if row else None

    def recover_stale_jobs(self, stale_after_seconds: int) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status='pending', updated_at=now(), lease_owner=NULL
                WHERE status='running'
                  AND updated_at < now() - (%s * interval '1 second')
                """,
                (stale_after_seconds,),
            )
        return cursor.rowcount

    def touch_job(
        self, job_id: str, lease_owner: str | None = None
    ) -> None:
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE jobs SET updated_at=now()
                WHERE id=%s AND status='running'
                  AND (%s::text IS NULL OR lease_owner=%s::text)
                RETURNING id
                """,
                (job_id, lease_owner, lease_owner),
            ).fetchone()
            if row is None:
                current = connection.execute(
                    "SELECT status, lease_owner FROM jobs WHERE id=%s",
                    (job_id,),
                ).fetchone()
                if current is None:
                    raise KeyError(job_id)
                if current["status"] == "pending" or (
                    lease_owner is not None
                    and current["status"] == "running"
                    and current["lease_owner"] != lease_owner
                ):
                    raise JobLeaseLost(job_id)

    def update_job(
        self,
        job_id: str,
        status: str,
        *,
        error=None,
        chunks=None,
        lease_owner: str | None = None,
    ) -> Job:
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE jobs
                SET status=%s, error=%s, chunks=%s, updated_at=now(),
                    lease_owner=CASE
                        WHEN %s IN ('completed', 'failed', 'cancelled') THEN NULL
                        ELSE lease_owner
                    END
                WHERE id=%s
                  AND status NOT IN ('completed', 'failed', 'cancelled')
                  AND (%s::text IS NULL OR lease_owner=%s::text)
                RETURNING *
                """,
                (
                    status, error, chunks, status, job_id,
                    lease_owner, lease_owner,
                ),
            ).fetchone()
        if row is None:
            current = self.get_job(job_id)
            if lease_owner is not None and current.status in {
                "pending", "running",
            }:
                raise JobLeaseLost(job_id)
            return current
        return self._job(row)

    def record_job_error(self, job_id: str, error: str) -> Job:
        with self._connect() as connection:
            row = connection.execute(
                """
                UPDATE jobs SET error=%s, updated_at=now()
                WHERE id=%s RETURNING *
                """,
                (error, job_id),
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._job(row)

    def cancel_job(self, job_id: str) -> Job:
        with self._connect() as connection:
            current = connection.execute(
                "SELECT * FROM jobs WHERE id=%s FOR UPDATE", (job_id,)
            ).fetchone()
            if current is None:
                raise KeyError(job_id)
            if (
                current["status"] == "running"
                and current["operation"] != "ingest"
            ):
                raise JobNotCancellable(
                    current["operation"], current["status"]
                )
            row = connection.execute(
                """
                UPDATE jobs
                SET status='cancelled', updated_at=now(), lease_owner=NULL
                WHERE id=%s
                  AND (
                      status='pending'
                      OR (status='running' AND operation='ingest')
                  )
                RETURNING *
                """,
                (job_id,),
            ).fetchone()
        return self._job(row) if row else self._job(current)

    def update_document_status(self, document_id: str, status: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE documents SET status=%s, updated_at=now() WHERE id=%s",
                (status, document_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(document_id)

    def update_stage(self, job_id: str, stage: str, *, error_code: str | None = None,
                     lease_owner: str | None = None) -> Job:
        if stage not in {"preprocess", "embedding", "upsert", "completed", "failed"}:
            raise ValueError("Unsupported job stage")
        with self._connect() as connection:
            row = connection.execute(
                """UPDATE jobs
                      SET stage=%s, error_code=%s, updated_at=now()
                    WHERE id=%s
                      AND ((status='completed' AND %s='completed')
                           OR (status='failed' AND %s='failed')
                           OR (status NOT IN ('completed','failed','cancelled')
                               AND (%s::text IS NULL OR lease_owner=%s::text)))
                 RETURNING *""",
                (stage, error_code, job_id, stage, stage, lease_owner, lease_owner),
            ).fetchone()
        if row is None:
            return self.get_job(job_id)
        return self._job(row)

    @staticmethod
    def _document(row) -> Document:
        return Document(
            id=str(row["id"]), filename=row["filename"],
            object_key=row["object_key"], checksum=row["checksum"],
            status=row["status"],
            created_at=_isoformat(_row_value(row, "created_at")),
            updated_at=_isoformat(_row_value(row, "updated_at")),
        )

    @staticmethod
    def _job(row) -> Job:
        return Job(
            id=str(row["id"]), document_id=str(row["document_id"]),
            object_path=row["object_path"], operation=row["operation"],
            status=row["status"],
            error=row["error"], chunks=row["chunks"],
            lease_owner=row["lease_owner"],
            stage=row.get("stage", "preprocess"),
            attempt=int(row.get("attempt", 0) or 0),
            error_code=row.get("error_code"),
            document_filename=_row_value(row, "document_filename"),
            created_at=_isoformat(_row_value(row, "created_at")),
            updated_at=_isoformat(_row_value(row, "updated_at")),
        )
