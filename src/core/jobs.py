"""SQLite-backed metadata repository for local ingestion jobs."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .errors import (
    ActiveJobConflict,
    IdempotencyConflict,
    JobLeaseLost,
    JobNotCancellable,
)


@dataclass
class Job:
    id: str
    document_id: str
    object_path: str
    operation: str
    status: str
    error: str | None
    chunks: int | None
    lease_owner: str | None = None
    stage: str = "preprocess"
    attempt: int = 0
    error_code: str | None = None
    document_filename: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class SQLiteJobRepository:
    """Persist local document jobs across process restarts."""

    def __init__(self, path: str):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def is_ready(self) -> bool:
        try:
            with self._connect() as connection:
                return connection.execute("SELECT 1").fetchone()[0] == 1
        except sqlite3.Error:
            return False

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    object_path TEXT NOT NULL,
                    operation TEXT NOT NULL DEFAULT 'ingest',
                    status TEXT NOT NULL,
                    error TEXT,
                    chunks INTEGER,
                    lease_owner TEXT,
                    stage TEXT NOT NULL DEFAULT 'preprocess',
                    attempt INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    object_key TEXT NOT NULL,
                    checksum TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS job_idempotency_keys (
                    key TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL REFERENCES jobs(id)
                );
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(jobs)")
            }
            if "operation" not in columns:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN operation TEXT NOT NULL DEFAULT 'ingest'"
                )
            if "lease_owner" not in columns:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN lease_owner TEXT"
                )
            if "stage" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN stage TEXT NOT NULL DEFAULT 'preprocess'")
            if "attempt" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN attempt INTEGER NOT NULL DEFAULT 0")
            if "error_code" not in columns:
                connection.execute("ALTER TABLE jobs ADD COLUMN error_code TEXT")
            connection.executescript(
                """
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
                """
            )

    def create_document(self, filename: str, object_key: str, checksum: str):

        document_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM documents WHERE checksum = ?", (checksum,)
            ).fetchone()
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO documents
                        (id, filename, object_key, checksum, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'uploaded', ?, ?)
                    """,
                    (document_id, filename, object_key, checksum, now, now),
                )
            else:
                document_id = existing["id"]
        return self.get_document(document_id)

    def get_document(self, document_id: str):
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        if row is None:
            raise KeyError(document_id)
        return self._document(row)

    @staticmethod
    def _document(row: sqlite3.Row):
        from .storage import Document

        return Document(
            id=row["id"], filename=row["filename"],
            object_key=row["object_key"], checksum=row["checksum"],
            status=row["status"],
            created_at=row["created_at"] if "created_at" in row.keys() else None,
            updated_at=row["updated_at"] if "updated_at" in row.keys() else None,
        )

    def list_documents(
        self, *, limit: int = 50, status: str | None = None
    ):
        """Return documents newest first, optionally filtered by status."""
        query = "SELECT * FROM documents"
        parameters: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            parameters.append(status)
        query += " ORDER BY created_at DESC, id LIMIT ?"
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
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
        parameters: list[Any] = []
        if status is not None:
            conditions.append("jobs.status = ?")
            parameters.append(status)
        if document_id is not None:
            conditions.append("jobs.document_id = ?")
            parameters.append(document_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY jobs.created_at DESC, jobs.id LIMIT ?"
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [self._job(row) for row in rows]

    def create(
        self,
        document_id: str,
        object_path: str,
        operation: str = "ingest",
        idempotency_key: str | None = None,
    ) -> Job:
        job_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                idempotent = connection.execute(
                    """
                    SELECT jobs.* FROM job_idempotency_keys
                    JOIN jobs ON jobs.id = job_idempotency_keys.job_id
                    WHERE job_idempotency_keys.key = ?
                    """,
                    (idempotency_key,),
                ).fetchone()
                if idempotent is not None:
                    if (
                        idempotent["document_id"] != document_id
                        or idempotent["operation"] != operation
                    ):
                        raise IdempotencyConflict(idempotency_key)
                    return self._job(idempotent)
            existing = connection.execute(
                """
                SELECT * FROM jobs
                WHERE document_id = ?
                  AND status IN ('pending', 'running')
                """,
                (document_id,),
            ).fetchone()
            if existing is not None:
                if existing["operation"] != operation:
                    raise ActiveJobConflict(existing["operation"], operation)
                if idempotency_key is not None:
                    connection.execute(
                        "INSERT INTO job_idempotency_keys (key, job_id) VALUES (?, ?)",
                        (idempotency_key, existing["id"]),
                    )
                return self._job(existing)
            document = connection.execute(
                "SELECT status FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if operation == "ingest" and document is not None:
                completed = connection.execute(
                    """
                    SELECT * FROM jobs
                    WHERE document_id = ?
                      AND operation = 'ingest'
                      AND status = 'completed'
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (document_id,),
                ).fetchone()
                if document["status"] == "ready" and completed is not None:
                    if idempotency_key is not None:
                        connection.execute(
                            "INSERT INTO job_idempotency_keys (key, job_id) VALUES (?, ?)",
                            (idempotency_key, completed["id"]),
                        )
                    return self._job(completed)
            connection.execute(
                """
                INSERT INTO jobs
                    (id, document_id, object_path, operation, status,
                     created_at, updated_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    job_id,
                    document_id,
                    object_path,
                    operation,
                    now,
                    now,
                ),
            )
            if idempotency_key is not None:
                connection.execute(
                    "INSERT INTO job_idempotency_keys (key, job_id) VALUES (?, ?)",
                    (idempotency_key, job_id),
                )
        return self.get(job_id)

    def create_job(
        self,
        document_id: str,
        object_path: str,
        operation: str = "ingest",
        idempotency_key: str | None = None,
    ) -> Job:
        return self.create(
            document_id, object_path, operation, idempotency_key
        )

    def get(self, job_id: str) -> Job:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._job(row)

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            document_id=row["document_id"],
            object_path=row["object_path"],
            operation=row["operation"],
            status=row["status"],
            error=row["error"],
            chunks=row["chunks"],
            lease_owner=row["lease_owner"],
            stage=row["stage"] if "stage" in row.keys() else "preprocess",
            attempt=int(row["attempt"] or 0) if "attempt" in row.keys() else 0,
            error_code=row["error_code"] if "error_code" in row.keys() else None,
            document_filename=(
                row["document_filename"]
                if "document_filename" in row.keys()
                else None
            ),
            created_at=row["created_at"] if "created_at" in row.keys() else None,
            updated_at=row["updated_at"] if "updated_at" in row.keys() else None,
        )

    def get_job(self, job_id: str) -> Job:
        return self.get(job_id)

    def update(
        self,
        job_id: str,
        status: str,
        *,
        error: str | None = None,
        chunks: int | None = None,
        lease_owner: str | None = None,
    ) -> Job:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = ?, error = ?, chunks = ?, updated_at = ?,
                    lease_owner = CASE
                        WHEN ? IN ('completed', 'failed', 'cancelled') THEN NULL
                        ELSE lease_owner
                    END
                WHERE id = ?
                  AND status NOT IN ('completed', 'failed', 'cancelled')
                  AND (? IS NULL OR lease_owner = ?)
                """,
                (
                    status, error, chunks, now, status, job_id,
                    lease_owner, lease_owner,
                ),
            )
        if cursor.rowcount == 0:
            current = self.get(job_id)
            if lease_owner is not None and current.status in {
                "pending", "running",
            }:
                raise JobLeaseLost(job_id)
            return current
        return self.get(job_id)

    def update_job(self, job_id: str, status: str, **kwargs) -> Job:
        return self.update(job_id, status, **kwargs)

    def update_stage(self, job_id: str, stage: str, *, error_code: str | None = None,
                     lease_owner: str | None = None) -> Job:
        if stage not in {"preprocess", "embedding", "upsert", "completed", "failed"}:
            raise ValueError("Unsupported job stage")
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE jobs
                   SET stage = ?, error_code = ?, updated_at = ?
                 WHERE id = ?
                   AND ((status = 'completed' AND ? = 'completed')
                        OR (status = 'failed' AND ? = 'failed')
                        OR (status NOT IN ('completed','failed','cancelled')
                            AND (? IS NULL OR lease_owner = ?)))""",
                (stage, error_code, datetime.now(timezone.utc).isoformat(), job_id,
                 stage, stage, lease_owner, lease_owner),
            )
        if cursor.rowcount == 0:
            current = self.get(job_id)
            if lease_owner is not None and current.status in {"pending", "running"}:
                raise JobLeaseLost(job_id)
            return current
        return self.get(job_id)

    def record_job_error(self, job_id: str, error: str) -> Job:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET error = ?, updated_at = ? WHERE id = ?",
                (error, datetime.now(timezone.utc).isoformat(), job_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(job_id)
        return self.get(job_id)

    def claim_pending_job(self, lease_owner: str | None = None) -> Job | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT id FROM jobs WHERE status = 'pending' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                """
                UPDATE jobs SET status = 'running', updated_at = ?, lease_owner = ?, attempt = attempt + 1
                WHERE id = ?
                """,
                (datetime.now(timezone.utc).isoformat(), lease_owner, row["id"]),
            )
        return self.get(row["id"])

    def recover_stale_jobs(self, stale_after_seconds: int) -> int:
        threshold = (
            datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)
        ).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'pending', updated_at = ?, lease_owner = NULL
                WHERE status = 'running' AND updated_at < ?
                """,
                (datetime.now(timezone.utc).isoformat(), threshold),
            )
        return cursor.rowcount

    def touch_job(
        self, job_id: str, lease_owner: str | None = None
    ) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs SET updated_at = ?
                WHERE id = ? AND status = 'running'
                  AND (? IS NULL OR lease_owner = ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(), job_id,
                    lease_owner, lease_owner,
                ),
            )
        if cursor.rowcount == 0:
            job = self.get(job_id)
            if job.status == "pending" or (
                lease_owner is not None
                and job.status == "running"
                and job.lease_owner != lease_owner
            ):
                raise JobLeaseLost(job_id)

    def cancel(self, job_id: str) -> Job:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row["status"] == "running" and row["operation"] != "ingest":
                raise JobNotCancellable(row["operation"], row["status"])
            cursor = connection.execute(
                """
                UPDATE jobs
                SET status = 'cancelled', updated_at = ?, lease_owner = NULL
                WHERE id = ?
                  AND (
                      status = 'pending'
                      OR (status = 'running' AND operation = 'ingest')
                  )
                """,
                (now, job_id),
            )
        if cursor.rowcount == 0:
            return self._job(row)
        return self.get(job_id)

    def cancel_job(self, job_id: str) -> Job:
        return self.cancel(job_id)

    def update_document_status(self, document_id: str, status: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE id = ?",
                (status, datetime.now(timezone.utc).isoformat(), document_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(document_id)
