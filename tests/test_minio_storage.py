"""MinIO adapter contracts and gateway startup regression coverage."""

import io
import os
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from minio.error import S3Error
from urllib3.exceptions import MaxRetryError

from src.storage.minio_store import MinioObjectStore


@pytest.fixture
def store():
    with patch("src.storage.minio_store.Minio") as constructor:
        instance = MinioObjectStore("minio:9000", "access", "secret", "ragbench")
        constructor.assert_called_once()
        assert constructor.call_args.kwargs["secure"] is False
        constructor.return_value.bucket_exists.assert_not_called()
        yield instance


def test_stream_upload_download_and_delete(store, tmp_path):
    source = io.BytesIO(b"content")
    assert store.put("documents/a.txt", source, 7) == "documents/a.txt"
    store.client.put_object.assert_called_once_with(
        bucket_name="ragbench", object_name="documents/a.txt", data=source, length=7
    )
    destination = str(tmp_path / "a.txt")
    store.download("documents/a.txt", destination)
    store.client.fget_object.assert_called_once_with(
        bucket_name="ragbench", object_name="documents/a.txt", file_path=destination
    )
    store.delete("documents/a.txt")
    store.client.remove_object.assert_called_once_with(
        bucket_name="ragbench", object_name="documents/a.txt"
    )
    assert not source.closed


@pytest.mark.parametrize("key", ["", ".", "../outside", "/absolute", "a/../b", "a\x00b"])
def test_invalid_keys_are_rejected_for_all_operations(store, key, tmp_path):
    with pytest.raises(ValueError):
        store.put(key, io.BytesIO(b"x"), 1)
    with pytest.raises(ValueError):
        store.download(key, str(tmp_path / "out"))
    with pytest.raises(ValueError):
        store.delete(key)
    store.client.put_object.assert_not_called()
    store.client.fget_object.assert_not_called()
    store.client.remove_object.assert_not_called()


@pytest.mark.parametrize("length", [-1, True, 1.5])
def test_invalid_lengths_do_not_reach_server(store, length):
    with pytest.raises(ValueError):
        store.put("a", io.BytesIO(b"x"), length)
    store.client.put_object.assert_not_called()


def test_readiness_and_storage_failures(store):
    store.client.bucket_exists.return_value = True
    assert store.is_ready() is True
    store.client.bucket_exists.return_value = False
    assert store.is_ready() is False
    denied = S3Error("AccessDenied", "denied", "/ragbench", "request", "host", None)
    for failure in [denied, MaxRetryError(None, "/"), OSError("offline")]:
        store.client.bucket_exists.side_effect = failure
        assert store.is_ready() is False
    store.client.put_object.side_effect = denied
    with pytest.raises(S3Error):
        store.put("a", io.BytesIO(b"x"), 1)


@pytest.mark.asyncio
async def test_gateway_lifespan_loads_minio_backend(tmp_path, monkeypatch):
    from src.serving import routes
    from src.serving.app import app, lifespan

    environment = {
        "RAG_DEPLOYMENT_MODE": "remote",
        "RAG_METADATA_BACKEND": "sqlite",
        "RAG_METADATA_DB_PATH": str(tmp_path / "metadata.db"),
        "RAG_OBJECT_STORE_BACKEND": "minio",
        "RAG_MINIO_ENDPOINT": "minio:9000",
        "RAG_MINIO_ACCESS_KEY": "test-access",
        "RAG_MINIO_SECRET_KEY": "test-secret",
        "RAG_MINIO_BUCKET": "ragbench",
        "RAG_MINIO_SECURE": "true",
        "RAG_GENERATION_BASE_URL": "",
    }
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    with patch("src.storage.minio_store.Minio", return_value=MagicMock()) as constructor:
        async with lifespan(app):
            assert isinstance(routes.object_store, MinioObjectStore)
            assert routes.object_store.bucket == "ragbench"
            assert constructor.call_args.kwargs["secure"] is True
    assert routes.object_store is None


@pytest.mark.skipif(
    not os.getenv("RAG_TEST_MINIO_ENDPOINT"),
    reason="RAG_TEST_MINIO_ENDPOINT is not configured",
)
def test_real_minio_round_trip(tmp_path):
    """Use a pre-existing test bucket; clean up only this test's unique key."""
    store = MinioObjectStore(
        os.environ["RAG_TEST_MINIO_ENDPOINT"],
        os.environ["RAG_TEST_MINIO_ACCESS_KEY"],
        os.environ["RAG_TEST_MINIO_SECRET_KEY"],
        os.environ["RAG_TEST_MINIO_BUCKET"],
        secure=os.getenv("RAG_TEST_MINIO_SECURE", "false").lower() == "true",
    )
    key = f"ragbench-tests/{uuid4().hex}.txt"
    payload = b"MinIO object storage round trip"
    destination = tmp_path / "download.txt"
    assert store.is_ready()
    try:
        assert store.put(key, io.BytesIO(payload), len(payload)) == key
        store.download(key, str(destination))
        assert destination.read_bytes() == payload
        store.delete(key)
        store.delete(key)  # Missing-object deletion is idempotent.
        with pytest.raises(S3Error) as error:
            store.download(key, str(tmp_path / "deleted.txt"))
        assert error.value.code in {"NoSuchKey", "NoSuchObject"}
    finally:
        store.delete(key)
