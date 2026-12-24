"""Deterministic fake backends for offline service and deployment smoke tests."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from src.core.contracts import GenerationResult


class FakeEmbeddingService:
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.embedding_dim = dimension
        self.model_path = "fake"
        self.model_name = "fake-embedding"
        self.revision = "fake-revision"

    def is_ready(self) -> bool:
        return self.dimension > 0

    def _encode(self, inputs: list[Any]) -> np.ndarray:
        vectors = []
        for value in inputs:
            digest = hashlib.sha256(repr(value).encode()).digest()
            repeated = (digest * ((self.dimension // len(digest)) + 1))[
                : self.dimension
            ]
            vector = np.frombuffer(repeated, dtype=np.uint8).astype(np.float32)
            vector = vector - vector.mean()
            norm = np.linalg.norm(vector) or 1.0
            vectors.append(vector / norm)
        return np.asarray(vectors)

    def encode_queries(self, inputs: list[Any]) -> np.ndarray:
        return self._encode(inputs)

    def encode_documents(self, inputs: list[Any]) -> np.ndarray:
        return self._encode(inputs)


class FakeVectorStore:
    def __init__(self):
        self.records: list[dict[str, Any]] = []
        self.dim: int | None = None

    def insert(self, embeddings, metadata_list) -> list[int]:
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or len(matrix) != len(metadata_list):
            raise ValueError("embeddings and metadata must have matching rows")
        if self.dim is None:
            self.dim = int(matrix.shape[1])
        if matrix.shape[1] != self.dim:
            raise ValueError("embedding dimension mismatch")
        ids = []
        for embedding, metadata in zip(matrix, metadata_list, strict=True):
            record_id = len(self.records) + 1
            self.records.append(
                {
                    "id": record_id,
                    "vector": np.asarray(embedding),
                    "metadata": metadata,
                    "source": metadata.get("source", ""),
                    "modality": metadata.get("type", "unknown"),
                }
            )
            ids.append(record_id)
        return ids

    def insert_routed(self, embeddings_by_route, metadata):
        ids = []
        metadata_rows = metadata if isinstance(metadata, list) else [metadata]
        for route, matrix in embeddings_by_route.items():
            import numpy as np
            arr = np.asarray(matrix)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            rows = []
            if len(arr) not in {1, len(metadata_rows)}:
                raise ValueError("routed vectors and metadata must have matching rows")
            for index, _ in enumerate(arr):
                item = dict(metadata_rows[0] if len(metadata_rows) == 1 else metadata_rows[index])
                item["route"] = route
                item["logical_candidate_id"] = f"{item.get('document_id','')}:{item.get('segment_id','')}"
                rows.append(item)
            ids.extend(self.insert(arr, rows))
        return ids

    def is_ready(self) -> bool:
        return True

    def search(self, query_embedding, top_k=10, filter_expr=None):
        query = np.asarray(query_embedding)
        records = self.records
        if filter_expr and '"' in filter_expr:
            modality = filter_expr.split('"')[1]
            records = [item for item in records if item["modality"] == modality]
        ranked = sorted(
            records,
            key=lambda item: float(np.dot(query, item["vector"])),
            reverse=True,
        )
        return [
            {
                "id": item["id"],
                "score": float(np.dot(query, item["vector"])),
                "source": item["source"],
                "modality": item["modality"],
                "metadata": item["metadata"],
                "retrieval_score": float(np.dot(query, item["vector"])),
            }
            for item in ranked[:top_k]
        ]

    def delete_by_document_id(self, document_id: str) -> int:
        before = len(self.records)
        self.records = [
            item
            for item in self.records
            if item["metadata"].get("document_id") != document_id
        ]
        return before - len(self.records)


class FakeGenerator:
    async def generate(self, *, query: str, context: str) -> GenerationResult:
        return GenerationResult(
            answer=f"fake-answer:{query}", model="fake", usage={}
        )

    async def stream(self, *, query: str, context: str) -> AsyncIterator[str]:
        yield "fake-answer:"
        yield query

    def is_ready(self) -> bool:
        return True
