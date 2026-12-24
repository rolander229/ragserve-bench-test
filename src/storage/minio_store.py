"""MinIO/S3 adapter for an existing, externally provisioned bucket."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import BinaryIO

from minio import Minio
from minio.error import S3Error
from urllib3 import PoolManager, Retry, Timeout
from urllib3.exceptions import HTTPError


class MinioObjectStore:
    """Share source objects between the gateway and ingestion workers.

    Construction does not perform network I/O or create buckets. Provision the
    bucket separately and give both services access to the same bucket.
    """

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        *,
        secure: bool = False,
    ):
        if not bucket or not bucket.strip():
            raise ValueError("MinIO bucket must not be empty")
        if not access_key or not secret_key:
            raise ValueError("MinIO access and secret keys are required")
        self.bucket = bucket
        self.client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            http_client=PoolManager(
                timeout=Timeout(connect=5.0, read=30.0),
                retries=Retry(total=2, backoff_factor=0.2),
            ),
        )

    @staticmethod
    def _validate_key(object_key: str) -> str:
        path = PurePosixPath(object_key)
        if (
            not object_key
            or not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\x00" in object_key
        ):
            raise ValueError("Invalid object key")
        return object_key

    def is_ready(self) -> bool:
        """Check bucket visibility; this does not prove write permission."""
        try:
            return self.client.bucket_exists(bucket_name=self.bucket)
        except (S3Error, HTTPError, OSError):
            return False

    def put(self, object_key: str, source: BinaryIO, length: int) -> str:
        key = self._validate_key(object_key)
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("Object length must be a non-negative integer")
        # Let the SDK stream and validate short reads rather than buffering the
        # full upload in memory. The caller owns and closes the input stream.
        self.client.put_object(
            bucket_name=self.bucket, object_name=key, data=source, length=length
        )
        return key

    def download(self, object_key: str, destination: str) -> None:
        self.client.fget_object(
            bucket_name=self.bucket,
            object_name=self._validate_key(object_key),
            file_path=destination,
        )

    def delete(self, object_key: str) -> None:
        self.client.remove_object(
            bucket_name=self.bucket, object_name=self._validate_key(object_key)
        )
