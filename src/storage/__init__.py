"""Local and production persistence adapters."""

from .filesystem import FileSystemObjectStore
from .postgres_objects import PostgresObjectStore

__all__ = ["FileSystemObjectStore", "PostgresObjectStore"]
