"""Embedding service wrapping Jina Embeddings v5 model.

Loads the multimodal model with sentence-transformers and exposes one **parallel
entry point per modality** ("text"/"image"/"audio"/"video") plus a "composite"
entry for fused multi-part items.  All five share the same weights and the same
768-dim output space, so a deployment can run four pods of the identical
checkpoint — one modality each — without the vectors drifting apart.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from PIL import Image
from sentence_transformers import SentenceTransformer

from . import modality as modality_module

#: 模态 -> 平行入口的方法名。客户端和服务端共用按模态分派的这一份映射。
ENTRY_POINTS = {
    modality_module.TEXT: "encode_text",
    modality_module.IMAGE: "encode_image",
    modality_module.AUDIO: "encode_audio",
    modality_module.VIDEO: "encode_video",
    modality_module.COMPOSITE: "encode_composite",
}


class EmbeddingService:
    """Wraps Jina Embeddings v5 for document and query encoding.

    The retrieval variant uses asymmetric encoding:
    - Documents are encoded with prompt_name="document"
    - Queries are encoded with prompt_name="query"
    This ensures the model applies the correct LoRA adapter.

    Per-modality entry points share one instance of the model, so splitting
    modalities across pods changes where the work runs, not what the numbers are.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        *,
        model_name: str | None = None,
        expected_revision: str | None = None,
        pipeline_revision: str | None = None,
    ):
        resolved_model_path = Path(model_path).expanduser().resolve()
        if not resolved_model_path.is_dir():
            raise FileNotFoundError(
                f"Local embedding model directory not found: {resolved_model_path}. "
                "Populate the model volume before starting the service."
            )

        # Loading must never fall back to a network request in application pods.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading embedding model: {resolved_model_path} on {device}")
        self.model = SentenceTransformer(
            str(resolved_model_path),
            trust_remote_code=True,
            device=device,
            local_files_only=True,
        )
        self.device = device
        self.model_path = str(resolved_model_path)
        configured_model_name = model_name
        self.model_name = (
            model_name or "jinaai/jina-embeddings-v5-omni-nano-retrieval"
        )
        self.pipeline_revision = pipeline_revision or ""
        self.revision = ""
        revision_marker = resolved_model_path / ".ragbench-model-revision"
        try:
            marker_lines = revision_marker.read_text(encoding="utf-8").splitlines()
            if marker_lines:
                marker_model_name = marker_lines[0].strip()
                if (
                    configured_model_name
                    and marker_model_name
                    and marker_model_name != configured_model_name
                ):
                    raise ValueError(
                        "Embedding model does not match configured model"
                    )
                self.model_name = marker_model_name or self.model_name
            if len(marker_lines) > 1:
                self.revision = marker_lines[1].strip()
        except OSError:
            # Development fixtures may not carry a download marker.  The
            # loaded model is still usable, but its revision remains explicit
            # as an empty value instead of pretending to know one.
            pass
        if expected_revision and self.revision != expected_revision:
            raise ValueError(
                "Embedding model revision does not match configured revision"
            )
        self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
        logger.info(
            f"Model loaded. Embedding dim: {self.embedding_dim}, Device: {device}"
        )

    def is_ready(self) -> bool:
        """Return whether a model was loaded and exposes an embedding shape."""
        return bool(
            getattr(self, "model", None) is not None
            and isinstance(getattr(self, "embedding_dim", None), int)
            and self.embedding_dim > 0
        )

    # ------------------------------------------------------------------
    # 输入归一化：一个模态一个校验器
    #
    # 每个校验器只接受自己模态的输入，别的类型直接 TypeError。老实现是一个
    # "什么都收、收不下就猜" 的 _normalize_input，把 tuple[PIL, ...] 一律当成
    # 视频帧，于是 (img1, img2) 这种图文融合项被静默拼成 (T,H,W,3)，而
    # (img, "text") 又会在 .convert() 上抛 AttributeError。显式校验器让错误
    # 落在调用点，而不是落到模型里变成一个形状不对的张量。
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_text(value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError(
                f"Text embedding expects str, got {type(value).__name__}"
            )
        if not value.strip():
            raise ValueError("Text embedding input must not be empty")
        return value

    @staticmethod
    def _normalize_image(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.ndim != 3:
                raise TypeError(
                    f"Image array must be (H,W,3), got shape {value.shape!r}"
                )
            return value
        if not isinstance(value, Image.Image):
            raise TypeError(
                f"Image embedding expects PIL.Image or (H,W,3) array, "
                f"got {type(value).__name__}"
            )
        return value.convert("RGB")

    @staticmethod
    def _normalize_audio(value: Any) -> Any:
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        if isinstance(value, np.ndarray) and value.ndim == 1:
            return value
        raise TypeError(
            f"Audio embedding expects bytes or a 1-D waveform, "
            f"got {type(value).__name__}"
        )

    @staticmethod
    def _normalize_video(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.ndim != 4:
                raise TypeError(
                    f"Video array must be (T,H,W,3), got shape {value.shape!r}"
                )
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        if isinstance(value, (tuple, list)):
            frames = list(value)
            if not frames:
                raise ValueError("Video embedding needs at least one frame")
            if not all(isinstance(frame, Image.Image) for frame in frames):
                raise TypeError(
                    "Video frame sequence must contain only PIL.Image items"
                )
            return np.stack(
                [np.array(frame.convert("RGB"), dtype=np.uint8) for frame in frames],
                axis=0,
            )
        raise TypeError(
            f"Video embedding expects frames, a (T,H,W,3) array or bytes, "
            f"got {type(value).__name__}"
        )

    @staticmethod
    def _normalize_composite(value: Any) -> tuple:
        if not isinstance(value, (tuple, list)):
            raise TypeError(
                f"Composite embedding expects a tuple of parts, "
                f"got {type(value).__name__}"
            )
        parts = tuple(value)
        if not parts:
            raise ValueError("Composite embedding input must not be empty")
        for part in parts:
            if not (
                isinstance(part, str)
                or isinstance(part, Image.Image)
                or isinstance(part, (bytes, bytearray, memoryview))
                or isinstance(part, np.ndarray)
            ):
                raise TypeError(
                    f"Unsupported composite part: {type(part).__name__}"
                )
        return parts

    # ------------------------------------------------------------------
    # 五条平行入口
    #
    # 四条模态入口 + 一条融合入口，结构完全一致：校验 -> 同一个 self.model ->
    # 校验输出形状。差别只在用哪个校验器，以及 ``composite`` 描述的是"一个
    # 融合项"而不是单一模态。拆分副本时，每个 Pod 只装载其中一个校验器能通过的
    # 请求，出错能直接定位到模态。
    # ------------------------------------------------------------------

    def _validate_result(self, embeddings: Any, expected_count: int) -> np.ndarray:
        """Reject anything the model returns that is not ``(N, dim)`` and finite."""
        matrix = np.asarray(embeddings, dtype=np.float32)
        if (
            matrix.ndim != 2
            or matrix.shape[0] != expected_count
            or matrix.shape[1] != self.embedding_dim
        ):
            raise ValueError(
                f"Embedding result must have shape "
                f"({expected_count}, {self.embedding_dim})"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("Embedding result contains non-finite values")
        return matrix

    def _encode(
        self,
        inputs: list[Any],
        normalize: Any,
        *,
        prompt_name: str,
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not inputs:
            raise ValueError("Embedding inputs must not be empty")
        normalized = [normalize(value) for value in inputs]
        kwargs: dict[str, Any] = {"prompt_name": prompt_name}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        embeddings = self.model.encode(
            normalized, show_progress_bar=show_progress_bar, **kwargs
        )
        return self._validate_result(embeddings, len(inputs))

    def encode_text(
        self,
        inputs: list[Any],
        *,
        prompt_name: str = "document",
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode text inputs."""
        return self._encode(
            inputs,
            self._normalize_text,
            prompt_name=prompt_name,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def encode_image(
        self,
        inputs: list[Any],
        *,
        prompt_name: str = "document",
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode images (PIL.Image or (H,W,3) arrays)."""
        return self._encode(
            inputs,
            self._normalize_image,
            prompt_name=prompt_name,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def encode_audio(
        self,
        inputs: list[Any],
        *,
        prompt_name: str = "document",
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode audio (encoded bytes or 1-D waveforms)."""
        return self._encode(
            inputs,
            self._normalize_audio,
            prompt_name=prompt_name,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def encode_video(
        self,
        inputs: list[Any],
        *,
        prompt_name: str = "document",
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode videos as frame sequences or (T,H,W,3) arrays."""
        return self._encode(
            inputs,
            self._normalize_video,
            prompt_name=prompt_name,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def encode_composite(
        self,
        inputs: list[Any],
        *,
        prompt_name: str = "document",
        batch_size: int | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode fused multi-part items (one vector per tuple)."""
        return self._encode(
            inputs,
            self._normalize_composite,
            prompt_name=prompt_name,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

    def encode_modality(self, modality: str, inputs: list[Any], **kwargs: Any) -> np.ndarray:
        """Dispatch to the entry point for ``modality`` (explicit, no guessing)."""
        try:
            entry_point = ENTRY_POINTS[modality]
        except KeyError as exc:
            raise ValueError(f"Unknown embedding modality {modality!r}") from exc
        return getattr(self, entry_point)(inputs, **kwargs)

    def encode_documents(
        self,
        inputs: list[Any],
        batch_size: int = 16,
        *,
        modality: str | None = None,
    ) -> np.ndarray:
        """Encode documents for offline indexing.

        ``modality`` 由调用方显式给出时只走那一条入口；留空则按
        :mod:`src.embedding.modality` 的唯一一套规则逐项判定，按模态拆批、编码
        后按原下标拼回，所以调用方无论传混合批次还是单一模态批次，看到的结果
        顺序都一样。
        """
        return self._encode_dispatch(
            inputs,
            prompt_name="document",
            batch_size=batch_size,
            show_progress_bar=True,
            modality=modality,
        )

    def encode_queries(
        self,
        inputs: list[Any],
        *,
        modality: str | None = None,
    ) -> np.ndarray:
        """Encode queries for online retrieval (asymmetric ``query`` prompt)."""
        return self._encode_dispatch(
            inputs,
            prompt_name="query",
            batch_size=None,
            show_progress_bar=False,
            modality=modality,
        )

    def _encode_dispatch(
        self,
        inputs: list[Any],
        *,
        prompt_name: str,
        batch_size: int | None,
        show_progress_bar: bool,
        modality: str | None,
    ) -> np.ndarray:
        if not inputs:
            raise ValueError("Embedding inputs must not be empty")
        if modality is not None:
            return self.encode_modality(
                modality,
                inputs,
                prompt_name=prompt_name,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
        grouped = modality_module.group_indices_by_modality(inputs)
        if len(grouped) == 1:
            return self.encode_modality(
                next(iter(grouped)),
                inputs,
                prompt_name=prompt_name,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
        # 混合批次：按模态分别编码，再按原下标还原顺序。
        merged: np.ndarray | None = None
        for group_modality, indices in grouped.items():
            vectors = self.encode_modality(
                group_modality,
                [inputs[index] for index in indices],
                prompt_name=prompt_name,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
            )
            if merged is None:
                merged = np.empty(
                    (len(inputs), vectors.shape[1]), dtype=vectors.dtype
                )
            merged[indices] = vectors
        assert merged is not None
        return merged

    def encode_query(self, value: Any) -> np.ndarray:
        """Encode one retrieval query (the explicit singular API)."""
        return self.encode_queries([value])[0]

    def encode_parts(self, parts: list[tuple[Any, ...]], *, query: bool = True) -> np.ndarray:
        """Encode multimodal tuple parts, preserving one vector per tuple."""
        values = [tuple(part) if len(part) > 1 else part[0] for part in parts]
        method = self.encode_queries if query else self.encode_documents
        return method(values)

    def encode_document(self, value: Any) -> np.ndarray:
        """Encode one document input (the explicit singular API)."""
        return self.encode_documents([value])[0]
