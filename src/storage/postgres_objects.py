"""PostgreSQL-backed source document storage for the text-only MVP."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import BinaryIO


class PostgresObjectStore:
    """Store bounded source documents in the metadata PostgreSQL database."""

    def __init__(self, dsn: str):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "Install 'psycopg[binary]' for PostgreSQL"
            ) from exc
        self.psycopg = psycopg
        self.dsn = dsn

    def _connect(self):
        return self.psycopg.connect(self.dsn)

    @staticmethod
    def _validate_key(object_key: str) -> str:
        path = PurePosixPath(object_key)
        if not object_key or path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid object key")
        return object_key

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "SELECT pg_advisory_xact_lock("
                "hashtext('ragbench-object-schema-v1'))"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS document_objects (
                    object_key TEXT PRIMARY KEY,
                    content BYTEA NOT NULL,
                    size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )

    def is_ready(self) -> bool:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT to_regclass('document_objects') IS NOT NULL"
                ).fetchone()
                return bool(row and row[0])
        except self.psycopg.Error:
            return False

    def put(self, object_key: str, source: BinaryIO, length: int) -> str:
        key = self._validate_key(object_key)
        content = source.read(length + 1)
        if len(content) != length:
            raise ValueError("Object length does not match uploaded content")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO document_objects (object_key, content, size_bytes)
                VALUES (%s, %s, %s)
                ON CONFLICT (object_key) DO UPDATE
                SET content = EXCLUDED.content,
                    size_bytes = EXCLUDED.size_bytes,
                    updated_at = now()
                """,
                (key, content, length),
            )
        return key

    def download(self, object_key: str, destination: str) -> None:
        key = self._validate_key(object_key)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT content FROM document_objects WHERE object_key = %s",
                (key,),
            ).fetchone()
        if row is None:
            raise KeyError(key)
        with open(destination, "wb") as output:
            output.write(bytes(row[0]))

    def delete(self, object_key: str) -> None:
        key = self._validate_key(object_key)
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM document_objects WHERE object_key = %s", (key,)
            )
