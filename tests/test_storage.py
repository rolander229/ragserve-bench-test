"""Tests for local object storage behavior."""

import io

import pytest

from src.storage.filesystem import FileSystemObjectStore


def test_filesystem_object_store_round_trip(tmp_path):
    store = FileSystemObjectStore(str(tmp_path / "objects"))
    store.put("documents/a.txt", io.BytesIO(b"content"), 7)
    destination = tmp_path / "download.txt"

    store.download("documents/a.txt", str(destination))

    assert destination.read_bytes() == b"content"
    store.delete("documents/a.txt")
    assert not destination.parent.joinpath("objects/documents/a.txt").exists()
    assert store.is_ready() is True


def test_filesystem_object_store_rejects_path_escape(tmp_path):
    store = FileSystemObjectStore(str(tmp_path / "objects"))

    with pytest.raises(ValueError):
        store.put("../outside", io.BytesIO(b"x"), 1)
