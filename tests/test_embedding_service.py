"""Tests for offline embedding model loading and the per-modality entry points."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.embedding import EmbeddingService


def test_missing_local_model_fails_fast(tmp_path):
    with pytest.raises(FileNotFoundError, match="Local embedding model"):
        EmbeddingService(str(tmp_path / "missing"), device="cpu")


def test_model_is_loaded_in_offline_mode(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")

    with patch("src.embedding.embedding_service.SentenceTransformer") as model:
        EmbeddingService(str(model_dir), device="cpu")

    model.assert_called_once_with(
        str(model_dir.resolve()),
        trust_remote_code=True,
        device="cpu",
        local_files_only=True,
    )
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"
    assert __import__("os").environ["TRANSFORMERS_OFFLINE"] == "1"


DIMENSION = 768


@pytest.fixture
def service(tmp_path):
    """An EmbeddingService whose model records what it was asked to encode."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    def fake_encode(items, **kwargs):
        recorded = getattr(fake_encode, "calls", [])
        recorded.append((list(items), kwargs))
        fake_encode.calls = recorded
        return np.zeros((len(items), DIMENSION), dtype=np.float32)

    fake_encode.calls = []
    with patch("src.embedding.embedding_service.SentenceTransformer") as mock_model:
        mock_model.return_value.get_sentence_embedding_dimension.return_value = DIMENSION
        mock_model.return_value.encode.side_effect = fake_encode
        instance = EmbeddingService(str(model_dir), device="cpu")
    instance._recorded_calls = fake_encode.calls
    instance._fake_encode = fake_encode
    return instance


class TestModalityEntryPoints:
    """每条入口只接受自己模态的输入：认不出来就报错，不退回别的模态。"""

    def test_parallel_entry_points_share_one_shape(self, service):
        entries = [
            service.encode_text,
            service.encode_image,
            service.encode_audio,
            service.encode_video,
            service.encode_composite,
        ]
        for entry in entries:
            assert callable(entry)
            # 五个入口的签名一致：inputs + 同一组关键字参数。
            assert {"prompt_name", "batch_size", "show_progress_bar"} <= set(
                entry.__code__.co_varnames
            )

    def test_text_entry_encodes_text(self, service):
        service.encode_text(["hello"])
        items, kwargs = service._fake_encode.calls[-1]
        assert items == ["hello"]
        assert kwargs["prompt_name"] == "document"

    def test_text_entry_rejects_images(self, service):
        with pytest.raises(TypeError, match="expects str"):
            service.encode_text([Image.new("RGB", (8, 8))])

    def test_image_entry_converts_to_rgb(self, service):
        rgba = Image.new("RGBA", (8, 8))
        service.encode_image([rgba])
        items, kwargs = service._fake_encode.calls[-1]
        assert items[0].mode == "RGB"
        assert kwargs["prompt_name"] == "document"

    def test_image_entry_rejects_text(self, service):
        with pytest.raises(TypeError, match="expects PIL.Image"):
            service.encode_image(["hello"])

    def test_audio_entry_accepts_bytes_and_waveform(self, service):
        waveform = np.zeros(16000, dtype=np.float32)
        service.encode_audio([b"payload", waveform])
        items, _ = service._fake_encode.calls[-1]
        assert items == [b"payload", waveform]

    def test_audio_entry_rejects_text(self, service):
        with pytest.raises(TypeError, match="expects bytes"):
            service.encode_audio(["hello"])

    def test_video_entry_stacks_frames(self, service):
        frames = tuple(Image.new("RGB", (32, 24)) for _ in range(3))
        service.encode_video([frames])
        items, _ = service._fake_encode.calls[-1]
        assert isinstance(items[0], np.ndarray)
        assert items[0].shape == (3, 24, 32, 3)
        assert items[0].dtype == np.uint8

    def test_video_entry_accepts_arrays(self, service):
        array = np.zeros((4, 16, 16, 3), dtype=np.uint8)
        service.encode_video([array])
        items, _ = service._fake_encode.calls[-1]
        assert items[0] is array

    def test_video_entry_rejects_image_arrays(self, service):
        with pytest.raises(TypeError, match=r"must be \(T,H,W,3\)"):
            service.encode_video([np.zeros((16, 16, 3), dtype=np.uint8)])

    def test_video_entry_reports_broken_frames(self, service):
        broken = MagicMock(spec=Image.Image)
        broken.convert.side_effect = RuntimeError("Conversion failed")
        with pytest.raises(RuntimeError, match="Conversion failed"):
            service.encode_video([(broken,)])

    def test_composite_entry_preserves_mixed_tuple(self, service):
        parts = ("caption", Image.new("RGB", (8, 8)), b"audio")
        service.encode_composite([parts])
        items, _ = service._fake_encode.calls[-1]
        assert isinstance(items[0], tuple)
        assert items[0][0] == "caption"
        assert isinstance(items[0][1], Image.Image)
        assert items[0][2] == b"audio"

    def test_composite_entry_rejects_bare_text(self, service):
        with pytest.raises(TypeError, match="expects a tuple"):
            service.encode_composite(["hello"])

    def test_composite_entry_rejects_unknown_part(self, service):
        with pytest.raises(TypeError, match="Unsupported composite part"):
            service.encode_composite([("text", object())])


class TestModalityDispatch:
    """``encode_documents`` / ``encode_queries`` 是兼容入口，按模态拆批再拼回。"""

    def test_documents_use_document_prompt(self, service):
        service.encode_documents(["a", "b"], batch_size=8)
        _, kwargs = service._fake_encode.calls[-1]
        assert kwargs["prompt_name"] == "document"
        assert kwargs["batch_size"] == 8

    def test_queries_use_query_prompt(self, service):
        service.encode_queries(["a"])
        _, kwargs = service._fake_encode.calls[-1]
        assert kwargs["prompt_name"] == "query"
        assert "batch_size" not in kwargs

    def test_mixed_batch_is_split_per_modality_and_reordered(self, service):
        values = ["text-only", Image.new("RGB", (8, 8)), b"audio"]
        result = service.encode_documents(values)

        assert result.shape == (3, DIMENSION)
        # 三种模态各走一次模型调用，而不是把 PIL/bytes 塞进文本批次。
        assert len(service._fake_encode.calls) == 3
        for items, _ in service._fake_encode.calls:
            assert len(items) == 1

    def test_explicit_modality_skips_inference(self, service):
        frames = tuple(Image.new("RGB", (8, 8)) for _ in range(2))
        service.encode_documents([frames], modality="video")
        items, _ = service._fake_encode.calls[-1]
        assert isinstance(items[0], np.ndarray)
        assert items[0].shape[0] == 2

    def test_unknown_modality_is_rejected(self, service):
        with pytest.raises(ValueError, match="Unknown embedding modality"):
            service.encode_modality("depth", ["x"])

    def test_empty_inputs_are_rejected(self, service):
        with pytest.raises(ValueError, match="must not be empty"):
            service.encode_documents([])

    def test_singular_helpers_delegate(self, service):
        assert service.encode_query("hi").shape == (DIMENSION,)
        assert service.encode_document("hi").shape == (DIMENSION,)

    def test_parts_keep_one_vector_per_tuple(self, service):
        parts = [("caption", Image.new("RGB", (8, 8))), ("plain",)]
        result = service.encode_parts(parts)
        assert result.shape == (2, DIMENSION)
