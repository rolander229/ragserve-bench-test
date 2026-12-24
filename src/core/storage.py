"""Storage contracts shared by local and production adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO, Protocol

from .jobs import Job


@dataclass
class Document:
    id: str
    filename: str
    object_key: str
    checksum: str
    status: str
    created_at: str | None = None
    updated_at: str | None = None


class MetadataRepository(Protocol):
    def is_ready(self) -> bool: ...

    def create_document(
        self, filename: str, object_key: str, checksum: str
    ) -> Document: ...

    def get_document(self, document_id: str) -> Document: ...

    def list_documents(
        self, *, limit: int = 50, status: str | None = None
    ) -> list[Document]: ...

    def create_job(
        self,
        document_id: str,
        object_path: str,
        operation: str = "ingest",
        idempotency_key: str | None = None,
    ) -> Job: ...

    def get_job(self, job_id: str) -> Job: ...

    def list_jobs(
        self,
        *,
        limit: int = 50,
        status: str | None = None,
        document_id: str | None = None,
    ) -> list[Job]: ...

    def claim_pending_job(
        self, lease_owner: str | None = None
    ) -> Job | None: ...

    def recover_stale_jobs(self, stale_after_seconds: int) -> int: ...

    def touch_job(
        self, job_id: str, lease_owner: str | None = None
    ) -> None: ...

    def update_job(
        self,
        job_id: str,
        status: str,
        *,
        error: str | None = None,
        chunks: int | None = None,
        lease_owner: str | None = None,
    ) -> Job: ...

    def record_job_error(self, job_id: str, error: str) -> Job: ...

    def cancel_job(self, job_id: str) -> Job: ...

    def update_document_status(self, document_id: str, status: str) -> None: ...

    def update_stage(self, job_id: str, stage: str, *, error_code: str | None = None,
                     lease_owner: str | None = None) -> Job: ...


class ObjectStore(Protocol):
    def is_ready(self) -> bool: ...

    def put(self, object_key: str, source: BinaryIO, length: int) -> str: ...

    def download(self, object_key: str, destination: str) -> None: ...

    def delete(self, object_key: str) -> None: ...
