"""Project multimodal queries/candidates into jina-reranker-m0 inputs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.core.contracts import Candidate, ContentPart, QueryInput


@dataclass(frozen=True)
class ProjectedRerank:
    query: Any
    candidates: list[Candidate]
    skipped: dict[int, str]


class RerankInputProjector:
    """Build supported text/image reranker payloads from multimodal data."""

    def __init__(self, loader: Any | None = None):
        self.loader = loader

    def project(self, query: QueryInput, candidates: list[Candidate]) -> ProjectedRerank:
        query_value = self._query_value(query)
        accepted: list[Candidate] = []
        skipped: dict[int, str] = {}
        for candidate in candidates:
            value = self._candidate_value(candidate)
            if value is None:
                skipped[candidate.id] = "missing_derived_content"
                continue
            accepted.append(candidate)
        return ProjectedRerank(query_value, accepted, skipped)

    @staticmethod
    def _query_value(query: QueryInput) -> Any:
        if query.parts:
            texts = [part.value for part in query.parts if part.kind == "text" and isinstance(part.value, str)]
            if texts:
                return "\n".join(texts)
            for part in query.parts:
                if part.kind == "image":
                    return part.value
            return "\n".join(f"[{part.kind} query part]" for part in query.parts)
        if query.kind == "text":
            return query.value
        if query.kind in {"audio", "video"}:
            return f"[{query.kind} query part]"
        return query.value

    def _candidate_value(self, candidate: Candidate) -> Any:
        metadata = candidate.metadata
        if self.loader is not None and candidate.modality in {"image", "pdf_page", "video_segment"}:
            try:
                value = self.loader.load(candidate)
                if value is not None:
                    return value
            except Exception:
                pass
        if candidate.modality == "audio_segment":
            return metadata.get("derived_text") or metadata.get("transcript") or metadata.get("caption")
        if candidate.modality == "video_segment":
            return (
                metadata.get("representative_frame")
                or metadata.get("derived_text")
                or metadata.get("transcript")
                or metadata.get("caption")
            )
        if candidate.modality in {"text", "text_chunk"}:
            return metadata.get("content") or metadata.get("derived_text")
        return (
            metadata.get("representative_frame")
            or metadata.get("content")
            or metadata.get("image")
            or candidate.source
        )
