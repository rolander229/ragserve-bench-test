"""Filesystem object store used by local development."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import BinaryIO


class FileSystemObjectStore:
    def __init__(self, root: str):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def is_ready(self) -> bool:
        return self.root.is_dir() and os.access(self.root, os.R_OK | os.W_OK)

    def _path(self, object_key: str) -> Path:
        path = (self.root / object_key).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Object key escapes storage root")
        return path

    def put(self, object_key: str, source: BinaryIO, length: int) -> str:
        destination = self._path(object_key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        return object_key

    def download(self, object_key: str, destination: str) -> None:
        shutil.copyfile(self._path(object_key), destination)

    def delete(self, object_key: str) -> None:
        self._path(object_key).unlink(missing_ok=True)
