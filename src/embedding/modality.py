"""Embedding modality classification, shared by the service and its clients.

一个输入属于哪种模态，只允许有**一套**判定规则，并且请求发出去之前和落到模型
之前用的是同一套。老实现把这件事留在 ``EmbeddingService._normalize_input`` 里
用"首元素是不是 PIL"猜，于是同一份输入在客户端和服务端可以解释成不同模态
（``(img1, img2)`` 在服务端被拼成视频张量、在客户端却按融合项组装）。

规则本身是全覆盖的：每个受支持的输入都恰好映射到一个模态，认不出来就报错，
不会退回某个默认模态。

- ``str``                          -> text
- ``PIL.Image.Image``              -> image
- ``np.ndarray`` ndim==3 (H,W,3)   -> image
- ``np.ndarray`` ndim==4 (T,H,W,3) -> video
- ``np.ndarray`` ndim==1           -> audio（16kHz 波形）
- ``bytes`` / ``bytearray`` / memoryview -> audio（编码后的音频负载）
- ``tuple`` / ``list``             -> composite

``composite`` 是刻意的：模型把 tuple 当作**一个融合项**（模型自带
``custom_st.py`` 的 ``_encode_composite_parts``，注释写明 "A tuple is ONE fused
item"），不是"多帧视频"。视频必须走 ``np.ndarray``、``VideoFrames``，或显式声明
模态，不能靠"几张 PIL 拼在一起"来暗示。
"""

from typing import Any, Iterable

import numpy as np
from PIL import Image

TEXT = "text"
IMAGE = "image"
AUDIO = "audio"
VIDEO = "video"
COMPOSITE = "composite"


class VideoFrames(tuple):
    """一段视频的帧序列，显式声明成 ``video`` 模态。

    客户端里一个普通 tuple 默认是"融合项"（``composite``），所以调用方得有一种
    办法说清"这是视频帧，请按 ``(T,H,W,3)`` 编码并送去 video 副本"。用 tuple 的
    子类而不是新容器，是因为它同时满足两个要求：任何按序列处理的地方都能直接用，
    而 ``infer_modality`` 能把这两种语义区分开。
    """

    __slots__ = ()

#: 每个副本可以只服务其中一种模态；``ALL`` 表示不限制（拆分前的行为）。
ALL = "all"

SERVEABLE_MODALITIES = (TEXT, IMAGE, AUDIO, VIDEO, COMPOSITE)
SELECTABLE_MODALITIES = (ALL,) + SERVEABLE_MODALITIES


def parse_serving_modality(value: str | None) -> str:
    """Normalize a configured serving modality, rejecting unknown names.

    配置错误要在启动时就报出来，而不是等某个模态的请求打进来才发现没人在服务它。
    """
    normalized = (value or ALL).strip().lower()
    if normalized not in SELECTABLE_MODALITIES:
        raise ValueError(
            f"Unknown embedding modality {value!r}; "
            f"expected one of {', '.join(SELECTABLE_MODALITIES)}"
        )
    return normalized


def infer_modality(value: Any) -> str:
    """Return the single modality ``value`` belongs to, or raise ``TypeError``."""
    if isinstance(value, str):
        return TEXT
    if isinstance(value, Image.Image):
        return IMAGE
    if isinstance(value, (bytes, bytearray, memoryview)):
        return AUDIO
    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            return AUDIO
        if value.ndim == 3:
            return IMAGE
        if value.ndim == 4:
            return VIDEO
        raise TypeError(
            f"Unsupported numpy array shape for embedding: {value.shape!r}"
        )
    # VideoFrames 是 tuple 的子类，必须排在通用的 tuple/list 判定之前。
    if isinstance(value, VideoFrames):
        return VIDEO
    if isinstance(value, (tuple, list)):
        return COMPOSITE
    raise TypeError(f"Unsupported embedding input: {type(value).__name__}")


def group_indices_by_modality(values: Iterable[Any]) -> dict[str, list[int]]:
    """Bucket ``values`` by modality, preserving the original index order.

    客户端可以据此把一个混合批次拆成每个模态一个请求，再把结果按原下标拼回去；
    这样调用方仍然看到"一个批次进、一个批次出"，不需要自己关心目标副本怎么排布。
    """
    grouped: dict[str, list[int]] = {}
    for index, value in enumerate(values):
        grouped.setdefault(infer_modality(value), []).append(index)
    return grouped
