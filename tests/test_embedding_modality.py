"""Tests for the single modality-classification rule shared by client and server."""

import numpy as np
import pytest
from PIL import Image

from src.embedding import modality as m


def test_text_image_audio_and_video_are_distinguished():
    assert m.infer_modality("caption") == m.TEXT
    assert m.infer_modality(Image.new("RGB", (4, 4))) == m.IMAGE
    assert m.infer_modality(b"payload") == m.AUDIO
    assert m.infer_modality(np.zeros(16000, dtype=np.float32)) == m.AUDIO
    assert m.infer_modality(np.zeros((8, 8, 3), dtype=np.uint8)) == m.IMAGE
    assert m.infer_modality(np.zeros((4, 8, 8, 3), dtype=np.uint8)) == m.VIDEO


def test_unknown_types_are_rejected_instead_of_defaulting():
    with pytest.raises(TypeError, match="Unsupported embedding input"):
        m.infer_modality(3.14)
    with pytest.raises(TypeError, match="Unsupported numpy array shape"):
        m.infer_modality(np.zeros((4, 4), dtype=np.float32))


class TestCompositeIsOneFusedItem:
    """tuple 是"一个融合项"，不是"多帧视频" —— 三个静默错误都出在这条规则上。"""

    def test_image_pair_is_composite_not_video(self):
        pair = (Image.new("RGB", (4, 4)), Image.new("RGB", (4, 4)))
        assert m.infer_modality(pair) == m.COMPOSITE

    def test_leading_text_does_not_change_the_rule(self):
        # 老实现按"首元素是不是 PIL"判断，("text", img) 两边都不认。
        assert m.infer_modality(("text", Image.new("RGB", (4, 4)))) == m.COMPOSITE
        assert m.infer_modality((Image.new("RGB", (4, 4)), "text")) == m.COMPOSITE

    def test_lists_follow_the_same_rule(self):
        assert m.infer_modality(["a", "b"]) == m.COMPOSITE


def test_grouping_preserves_original_indices():
    values = ["text", b"audio", (1, 2), "more text"]
    grouped = m.group_indices_by_modality(values)
    assert grouped == {"text": [0, 3], "audio": [1], "composite": [2]}


@pytest.mark.parametrize(
    "configured, expected",
    [("text", "text"), ("IMAGE", "image"), (" all ", "all"), (None, "all")],
)
def test_serving_modality_is_normalized(configured, expected):
    assert m.parse_serving_modality(configured) == expected


def test_unknown_serving_modality_fails_at_startup():
    with pytest.raises(ValueError, match="Unknown embedding modality"):
        m.parse_serving_modality("depth")
