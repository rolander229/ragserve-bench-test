"""Embedding service plus the modality rules its callers share.

``EmbeddingService`` 那一边是重的：``sentence_transformers`` 会一路拉进
``transformers`` / ``sklearn`` / ``torch``，冷启动十几秒。而 gRPC 客户端、摄取
worker、gRPC 服务端和健康探针都只需要 ``modality``（numpy + PIL）。所以模型栈
按需加载 —— 否则一句 ``from src.embedding import modality`` 就会把这些进程一起
拖慢十几秒，健康探针给的 5s 超时根本不够用。
"""

from typing import Any

from .modality import (
    ALL,
    AUDIO,
    COMPOSITE,
    IMAGE,
    SELECTABLE_MODALITIES,
    SERVEABLE_MODALITIES,
    TEXT,
    VIDEO,
    VideoFrames,
    group_indices_by_modality,
    infer_modality,
    parse_serving_modality,
)

__all__ = [
    "ALL",
    "AUDIO",
    "COMPOSITE",
    "ENTRY_POINTS",
    "IMAGE",
    "SELECTABLE_MODALITIES",
    "SERVEABLE_MODALITIES",
    "TEXT",
    "VIDEO",
    "VideoFrames",
    "EmbeddingService",
    "group_indices_by_modality",
    "infer_modality",
    "parse_serving_modality",
]

#: 需要模型栈的名字，第一次访问时才 import 对应的模块。
_LAZY_EXPORTS = frozenset({"ENTRY_POINTS", "EmbeddingService"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        from . import embedding_service

        return getattr(embedding_service, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
