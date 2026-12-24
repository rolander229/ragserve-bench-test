"""Model-independent reranker orchestration.

The model adapter is deliberately injected.  This keeps media recovery,
validation and score semantics testable without downloading model weights and
allows the CUDA container to select the appropriate Jina implementation.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, ImageOps
import math
from loguru import logger

from src.core.contracts import Candidate, QueryInput
from src.core.errors import (
    InvalidArgument,
    ModelError,
    RerankInternal,
    RerankInvalidArgument,
    RerankModelUnavailable,
    RerankObjectNotFound,
    StorageError,
)


class CandidateInputLoader(Protocol):
    def load(self, candidate: Candidate) -> Any: ...


ScoreFn = Callable[[Any, list[Any]], list[float] | Awaitable[list[float]]]

_JINA_RERANKER_TRANSFORMERS_VERSION = "4.47.1"


class CallableReranker:
    """Validate candidates, materialize media, and apply an injected scorer."""

    model = "injected-reranker"
    revision = ""

    def __init__(
        self,
        scorer: ScoreFn,
        loader: CandidateInputLoader | None = None,
        *,
        max_candidates: int = 10,
    ) -> None:
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        self.scorer = scorer
        self.loader = loader
        self.max_candidates = max_candidates

    async def rerank(
        self, query: Any, candidates: list[Candidate], top_k: int = 10
    ) -> list[Candidate]:
        if not candidates:
            return []
        if top_k < 1 or top_k > len(candidates):
            raise InvalidArgument("top_k must be within candidate count")
        if len(candidates) > self.max_candidates:
            raise InvalidArgument(
                f"candidate count exceeds maximum of {self.max_candidates}"
            )
        if not isinstance(query, (str, Image.Image)):
            raise InvalidArgument("query must be text or an image")

        inputs: list[Any] = []
        for candidate in candidates:
            try:
                if candidate.modality in {"text", "text_chunk", "audio_segment", "video_segment"}:
                    value = candidate.metadata.get("content")
                    if not value:
                        value = candidate.metadata.get("derived_text") or candidate.metadata.get("transcript") or candidate.metadata.get("caption")
                elif self.loader is not None:
                    value = self.loader.load(candidate)
                else:
                    value = candidate.source
            except Exception as exc:
                raise StorageError(
                    f"Unable to load candidate media: {candidate.source}"
                ) from exc
            if value is None:
                raise StorageError(f"Candidate has no content: {candidate.id}")
            inputs.append(value)

        try:
            scores = self.scorer(query, inputs)
            if asyncio.iscoroutine(scores):
                scores = await scores
        except (InvalidArgument, StorageError):
            raise
        except Exception as exc:
            raise ModelError("Reranker model inference failed") from exc
        if len(scores) != len(candidates):
            raise ModelError("Reranker returned an invalid score count")

        ranked = []
        for candidate, score in zip(candidates, scores, strict=True):
            metadata = dict(candidate.metadata)
            metadata.setdefault(
                "retrieval_score",
                candidate.retrieval_score
                if candidate.retrieval_score is not None
                else candidate.score,
            )
            ranked.append(
                Candidate(
                    id=candidate.id,
                    score=float(score),
                    source=candidate.source,
                    modality=candidate.modality,
                    metadata=metadata,
                    retrieval_score=(
                        candidate.retrieval_score
                        if candidate.retrieval_score is not None
                        else candidate.score
                    ),
                    rerank_score=float(score),
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

    async def rerank_multimodal(self, query, candidates, top_k=10, *, context=None):
        from .projector import RerankInputProjector
        projected = RerankInputProjector().project(query, candidates)
        if not projected.candidates:
            return list(candidates)[:top_k]
        query_value = projected.query
        if isinstance(query_value, tuple):
            query_value = "\n".join(str(value) for value in query_value)
        ranked = await self.rerank(query_value, projected.candidates,
                                   min(top_k, len(projected.candidates)))
        ranked_ids = {item.id for item in ranked}
        for candidate in candidates:
            if candidate.id not in ranked_ids:
                metadata = dict(candidate.metadata)
                metadata["rerank_skipped_reason"] = projected.skipped.get(candidate.id, "not_selected")
                ranked.append(Candidate(candidate.id, candidate.score, candidate.source,
                    candidate.modality, metadata, retrieval_score=candidate.retrieval_score))
        return ranked[:top_k]

class JinaReranker:
    """Offline adapter for the pinned Jina multimodal reranker."""

    model = "jinaai/jina-reranker-m0"

    def __init__(
        self,
        model_path: str,
        revision: str,
        loader: CandidateInputLoader,
        *,
        device: str = "cuda",
        max_concurrency: int = 1,
        batch_size: int = 1,
        max_candidates: int = 10,
        max_image_edge: int = 1280,
        text_max_length: int = 1024,
        image_max_length: int = 2048,
        dual_view: bool = False,
        retrieval_rank_weight: float = 1.0,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        if not math.isfinite(retrieval_rank_weight) or retrieval_rank_weight < 0:
            raise ValueError("retrieval_rank_weight must be finite and non-negative")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        if max_image_edge < 1:
            raise ValueError("max_image_edge must be positive")
        if text_max_length < 1 or image_max_length < 1:
            raise ValueError("max lengths must be positive")
        resolved_path = Path(model_path).expanduser().resolve()
        if not resolved_path.is_dir():
            raise RerankModelUnavailable(
                f"Local reranker model directory not found: {resolved_path}"
            )
        revision_file = resolved_path / ".ragbench-model-revision"
        try:
            model_id, installed_revision = revision_file.read_text(
                encoding="utf-8"
            ).splitlines()[:2]
        except (OSError, ValueError) as exc:
            raise RerankModelUnavailable(
                "Reranker model revision marker is missing or invalid"
            ) from exc
        if model_id != self.model or installed_revision != revision:
            raise RerankModelUnavailable(
                "Reranker model revision does not match configured revision"
            )

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            import torch
            import transformers
            from transformers import AutoModel

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            is_cuda = str(device).startswith("cuda")
            if transformers.__version__ != _JINA_RERANKER_TRANSFORMERS_VERSION:
                raise RerankModelUnavailable(
                    "jina-reranker-m0 requires transformers "
                    f"=={_JINA_RERANKER_TRANSFORMERS_VERSION}; found "
                    f"{transformers.__version__}"
                )
            if is_cuda and not torch.cuda.is_available():
                raise RerankModelUnavailable("CUDA is not available")
            # The Jina checkpoint is stored as bfloat16.  Loading it as
            # float32 on CPU nearly doubles the resident set and causes the
            # first Qwen2-VL forward pass to exceed the pod memory limit.
            # bfloat16 is supported by the CPU build used in deployment
            # (including AVX2 via PyTorch/oneDNN) and keeps inference within
            # the configured memory budget.
            dtype = torch.float16 if is_cuda else torch.bfloat16
            self._model = AutoModel.from_pretrained(
                str(resolved_path),
                torch_dtype=dtype,
                trust_remote_code=True,
                local_files_only=True,
                attn_implementation="eager",
            )
            self._patch_qwen_forward_compat()
            self._model.to(device)
            self._model.eval()
        except RerankModelUnavailable:
            raise
        except Exception as exc:
            raise RerankModelUnavailable(
                "Unable to load reranker model"
            ) from exc

        self.revision = revision
        self.loader = loader
        self.device = device
        self.batch_size = batch_size
        self.max_candidates = max_candidates
        self.max_image_edge = max_image_edge
        self.text_max_length = text_max_length
        self.image_max_length = image_max_length
        self.dual_view = dual_view
        self.retrieval_rank_weight = retrieval_rank_weight
        self._semaphore = asyncio.Semaphore(max_concurrency)

    def _patch_qwen_forward_compat(self) -> None:
        """Drop a legacy multimodal kwarg unsupported by Transformers 4.47."""
        model_type = type(self._model)
        parent_type = next(
            (
                base
                for base in model_type.__mro__[1:]
                if base.__name__ == "Qwen2VLForConditionalGeneration"
            ),
            None,
        )
        if parent_type is None:
            return
        try:
            signature = inspect.signature(parent_type.forward)
        except (TypeError, ValueError, AttributeError):
            return
        if "mm_token_type_ids" in signature.parameters:
            return
        original_forward = parent_type.forward
        if getattr(original_forward, "_ragbench_mm_compat", False):
            return

        def compat_forward(instance, *args, **kwargs):
            kwargs.pop("mm_token_type_ids", None)
            return original_forward(instance, *args, **kwargs)

        compat_forward._ragbench_mm_compat = True
        parent_type.forward = compat_forward

    def is_ready(self) -> bool:
        object_store = getattr(self.loader, "object_store", None)
        if self._model is None or object_store is None:
            return False
        try:
            return bool(object_store.is_ready())
        except Exception:
            return False

    def _resize_image(self, value: Image.Image) -> Image.Image:
        image = value.convert("RGB")
        if max(image.size) > self.max_image_edge:
            image.thumbnail((self.max_image_edge, self.max_image_edge))
        # Qwen2-VL smart_resize rejects edges below its patch factor. Padding
        # also bounds extreme aspect ratios without stretching the content.
        width, height = image.size
        if min(width, height) < 56:
            image = ImageOps.expand(image, border=(0, 0, max(0, 56-width), max(0, 56-height)), fill='white')
        return image

    def _score_views(self, query, candidates, values):
        primary = self._compute_scores(query, values)
        if len(primary) != len(candidates) or not all(math.isfinite(x) for x in primary):
            raise RerankInternal("Invalid primary rerank scores")
        if not self.dual_view or not isinstance(query, str):
            return primary, [{} for _ in candidates]
        from src.image_text_retrieval import image_index_text
        text_scores = {i: score for i, (value, score) in enumerate(zip(values, primary)) if isinstance(value, str)}
        extra_indices, extra_texts = [], []
        for i, (candidate, value) in enumerate(zip(candidates, values)):
            if not isinstance(value, Image.Image):
                continue
            text = candidate.metadata.get('image_index_text') or image_index_text(
                str(candidate.metadata.get('title') or ''), candidate.metadata)
            if isinstance(text, str) and text.strip():
                extra_indices.append(i)
                extra_texts.append(text[:12000])
        if not extra_indices:
            return primary, [{} for _ in candidates]
        extra_scores = self._compute_scores(query, extra_texts)
        if len(extra_scores) != len(extra_indices) or not all(math.isfinite(x) for x in extra_scores):
            raise RerankInternal("Invalid image text rerank scores")
        text_scores.update(zip(extra_indices, extra_scores))
        primary_order = sorted(range(len(primary)), key=lambda i: -primary[i])
        text_order = sorted(text_scores, key=lambda i: -text_scores[i])
        # rrf_score is the orchestrator's full fusion score; retrieval_score
        # can retain only an earlier route component after RPC transport.
        retrieval_order = sorted(range(len(candidates)), key=lambda i: -float(
            candidates[i].metadata.get('rrf_score', candidates[i].retrieval_score
                if candidates[i].retrieval_score is not None else candidates[i].score)))
        ranks = [{i: rank for rank, i in enumerate(order, 1)}
                 for order in (primary_order, text_order, retrieval_order)]
        final, diagnostics = [], []
        for i in range(len(candidates)):
            score = 1 / (60 + ranks[0][i]) + self.retrieval_rank_weight / (60 + ranks[2][i])
            if i in ranks[1]:
                score += 1 / (60 + ranks[1][i])
            final.append(score)
            diagnostics.append({'rerank_strategy': 'dual_view_rrf_v1',
                'rerank_model_score': primary[i], 'rerank_text_score': text_scores.get(i),
                'rerank_primary_rank': ranks[0][i], 'rerank_text_rank': ranks[1].get(i),
                'rerank_retrieval_rank': ranks[2][i], 'rerank_final_score': score})
        return final, diagnostics

    def _materialize(self, candidate: Candidate) -> str | Image.Image:
        if candidate.modality in {"text", "text_chunk"}:
            content = candidate.metadata.get("content")
            if not isinstance(content, str) or not content.strip():
                raise RerankInvalidArgument(
                    f"Text candidate {candidate.id} has no content"
                )
            return content
        if candidate.modality == "audio_segment":
            derived = (candidate.metadata.get("derived_text")
                       or candidate.metadata.get("transcript")
                       or candidate.metadata.get("caption"))
            if isinstance(derived, str) and derived.strip():
                return derived
        if candidate.modality == "video_segment":
            # Prefer the representative frame loaded from the object store;
            # fall back to transcript/caption only when visual material is
            # unavailable. This preserves jina-reranker-m0's visual route.
            if self.loader is not None:
                try:
                    value = self.loader.load(candidate)
                    if isinstance(value, Image.Image):
                        return self._resize_image(value)
                except Exception:
                    pass
            derived = (candidate.metadata.get("derived_text")
                       or candidate.metadata.get("transcript")
                       or candidate.metadata.get("caption"))
            if isinstance(derived, str) and derived.strip():
                return derived
        try:
            if self.loader is None:
                raise RerankObjectNotFound(
                    f"No object loader configured for: {candidate.source}"
                )
            value = self.loader.load(candidate)
            if not isinstance(value, Image.Image):
                raise RerankObjectNotFound(
                    f"Loaded visual candidate is not an image: {candidate.source}"
                )
            return self._resize_image(value)
        except RerankObjectNotFound:
            raise
        except InvalidArgument as exc:
            raise RerankInvalidArgument(str(exc)) from exc
        except StorageError as exc:
            raise RerankObjectNotFound(str(exc)) from exc
        except Exception as exc:
            raise RerankObjectNotFound(
                f"Unable to load candidate object: {candidate.source}"
            ) from exc

    def _compute_scores(
        self, query: str | Image.Image, values: list[str | Image.Image]
    ) -> list[float]:
        query_value = (
            self._resize_image(query)
            if isinstance(query, Image.Image)
            else query
        )
        query_type = "image" if isinstance(query_value, Image.Image) else "text"
        scores = [0.0] * len(values)
        for doc_type, expected_type, max_length in (
            ("text", str, self.text_max_length),
            ("image", Image.Image, self.image_max_length),
        ):
            indexes = [
                index
                for index, value in enumerate(values)
                if isinstance(value, expected_type)
            ]
            if not indexes:
                continue
            pairs = [[query_value, values[index]] for index in indexes]
            group_scores = self._model.compute_score(
                pairs,
                batch_size=self.batch_size,
                max_length=max_length,
                query_type=query_type,
                doc_type=doc_type,
                show_progress=False,
            )
            if hasattr(group_scores, "tolist"):
                group_scores = group_scores.tolist()
            if not isinstance(group_scores, list):
                group_scores = [group_scores]
            for index, score in zip(indexes, group_scores, strict=True):
                scores[index] = float(score)
        return scores

    async def rerank(
        self, query: Any, candidates: list[Candidate], top_k: int = 10
    ) -> list[Candidate]:
        if isinstance(query, QueryInput):
            from .projector import RerankInputProjector
            projected = RerankInputProjector().project(query, candidates)
            query = projected.query
            if isinstance(query, tuple):
                query = "\n".join(str(value) for value in query)
            candidates = projected.candidates
        if isinstance(query, str) and not query.strip():
            raise RerankInvalidArgument("Query text must not be empty")
        if not isinstance(query, (str, Image.Image)):
            raise RerankInvalidArgument("Query must be text or an image")
        if not candidates:
            return []
        if top_k < 1 or top_k > len(candidates):
            raise RerankInvalidArgument(
                "top_k must be within candidate count"
            )
        if len(candidates) > self.max_candidates:
            raise RerankInvalidArgument(
                f"Candidate count exceeds maximum of {self.max_candidates}"
            )
        values = [self._materialize(candidate) for candidate in candidates]
        try:
            async with self._semaphore:
                scores, diagnostics = await asyncio.to_thread(
                    self._score_views, query, candidates, values
                )
        except (RerankInvalidArgument, RerankObjectNotFound):
            raise
        except Exception as exc:
            try:
                model_dtype = next(self._model.parameters()).dtype
            except Exception:
                model_dtype = "unknown"
            logger.exception(
                "Reranker inference failed (query_type={}, candidates={}, "
                "device={}, dtype={})",
                "image" if isinstance(query, Image.Image) else "text",
                len(candidates),
                self.device,
                model_dtype,
            )
            raise RerankInternal("Reranker model inference failed") from exc
        if len(scores) != len(candidates):
            raise RerankInternal("Reranker returned an invalid score count")

        ranked = []
        for candidate, score, diagnostic in zip(candidates, scores, diagnostics, strict=True):
            metadata = dict(candidate.metadata)
            metadata.update(diagnostic)
            metadata.setdefault(
                "retrieval_score",
                candidate.retrieval_score
                if candidate.retrieval_score is not None
                else candidate.score,
            )
            ranked.append(
                Candidate(
                    id=candidate.id,
                    score=score,
                    source=candidate.source,
                    modality=candidate.modality,
                    metadata=metadata,
                    retrieval_score=(
                        candidate.retrieval_score
                        if candidate.retrieval_score is not None
                        else candidate.score
                    ),
                    rerank_score=float(score),
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]


async def _jina_rerank_multimodal(self, query, candidates, top_k=10, *, context=None):
    """Project multimodal candidates into Jina-compatible inputs."""
    from .projector import RerankInputProjector
    projected = RerankInputProjector().project(query, candidates)
    if not projected.candidates:
        return list(candidates)[:top_k]
    query_value = projected.query
    if isinstance(query_value, tuple):
        query_value = "\n".join(str(value) for value in query_value)
    ranked = await self.rerank(query_value, projected.candidates,
                               min(top_k, len(projected.candidates)))
    ranked_ids = {item.id for item in ranked}
    for candidate in candidates:
        if candidate.id not in ranked_ids:
            metadata = dict(candidate.metadata)
            metadata["rerank_skipped_reason"] = projected.skipped.get(candidate.id, "not_selected")
            ranked.append(Candidate(candidate.id, candidate.score, candidate.source,
                candidate.modality, metadata, retrieval_score=candidate.retrieval_score))
    return ranked[:top_k]


JinaReranker.rerank_multimodal = _jina_rerank_multimodal
