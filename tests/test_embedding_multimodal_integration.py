"""Integration tests for multimodal embedding encoding."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.embedding import EmbeddingService
from src.ingestion.remote_worker import CHUNK_MODALITIES


@pytest.fixture
def mock_embedding_service(tmp_path):
    """Create a mock EmbeddingService that simulates encoding."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    with patch("src.embedding.embedding_service.SentenceTransformer") as mock_model:
        # Mock the model's encode method to return fake embeddings
        mock_instance = MagicMock()
        mock_instance.get_sentence_embedding_dimension.return_value = 768
        # 一个批次现在会按模态拆成多次 model.encode 调用，每次的输入个数不同，
        # 所以返回值必须按输入长度生成，而不是固定 (1, 768)。
        mock_instance.encode.side_effect = (
            lambda inputs, **kwargs: np.random.randn(len(inputs), 768).astype(np.float32)
        )
        mock_model.return_value = mock_instance

        service = EmbeddingService(str(model_dir), device="cpu")
        return service


class TestMultimodalEncodingIntegration:
    """Test that all four modalities can be encoded together."""

    def test_encode_text_query(self, mock_embedding_service):
        """Test encoding a text query."""
        result = mock_embedding_service.encode_queries(["hello world"])
        assert result.shape == (1, 768)
        assert result.dtype == np.float32

    def test_encode_image_query(self, mock_embedding_service):
        """Test encoding an image query."""
        img = Image.new("RGB", (224, 224))
        result = mock_embedding_service.encode_queries([img])
        assert result.shape == (1, 768)

    def test_encode_audio_bytes_query(self, mock_embedding_service):
        """Test encoding audio bytes as query."""
        # Simulate audio bytes
        audio_bytes = b"\x00\x01" * 8000  # 16kB of audio data
        result = mock_embedding_service.encode_queries([audio_bytes])
        assert result.shape == (1, 768)

    def test_encode_audio_numpy_query(self, mock_embedding_service):
        """Test encoding audio numpy array as query."""
        # Simulate 1 second of audio at 16kHz
        audio_array = np.random.randn(16000).astype(np.float32)
        result = mock_embedding_service.encode_queries([audio_array])
        assert result.shape == (1, 768)

    def test_encode_video_frames_query(self, mock_embedding_service):
        """Test encoding video frames (tuple of PIL Images) as query.

        视频必须由调用方显式声明：裸 tuple 的语义是"融合项"（composite），
        否则 (img1, img2) 会被静默当成一段两帧视频。
        """
        # Simulate 8 video frames
        frames = tuple([Image.new("RGB", (320, 240)) for _ in range(8)])
        result = mock_embedding_service.encode_queries([frames], modality="video")
        assert result.shape == (1, 768)

    def test_encode_video_numpy_query(self, mock_embedding_service):
        """Test encoding video as (T,H,W,3) numpy array."""
        # Simulate 8 frames at 320x240 resolution
        video_array = np.random.randint(0, 255, (8, 240, 320, 3), dtype=np.uint8)
        result = mock_embedding_service.encode_queries([video_array])
        assert result.shape == (1, 768)

    def test_encode_mixed_modalities(self, mock_embedding_service):
        """Test encoding multiple modalities in one batch."""
        text = "search query"
        img = Image.new("RGB", (224, 224))
        audio = np.random.randn(16000).astype(np.float32)
        video = tuple([Image.new("RGB", (320, 240)) for _ in range(4)])

        # text/image/audio 在类型上就能判定，混合批次不需要调用方声明。
        result = mock_embedding_service.encode_queries([text, img, audio])
        assert result.shape == (3, 768)
        # 拆成每个模态一次调用，但调用方看到的仍是"一批进、一批出、顺序不变"。
        assert mock_embedding_service.model.encode.call_count == 3

        # 视频段是 PIL 帧元组，类型上和"融合项"同形，只能显式声明，所以单独一批。
        video_result = mock_embedding_service.encode_queries([video], modality="video")
        assert video_result.shape == (1, 768)

    def test_encode_documents_with_video_frames(self, mock_embedding_service):
        """Test document encoding (offline indexing) with video frames."""
        frames = tuple([Image.new("RGB", (320, 240)) for _ in range(8)])

        result = mock_embedding_service.encode_documents(
            [frames], batch_size=16, modality="video"
        )
        assert result.shape == (1, 768)

        # Verify encode was called with normalized input
        call_args = mock_embedding_service.model.encode.call_args
        normalized_input = call_args[0][0][0]
        assert isinstance(normalized_input, np.ndarray)
        assert normalized_input.shape == (8, 240, 320, 3)
        assert normalized_input.dtype == np.uint8

    def test_encode_multimodal_fusion_tuple(self, mock_embedding_service):
        """Test encoding a fusion tuple (text + image) for hybrid query."""
        fusion_input = ("query text", Image.new("RGB", (224, 224)))

        result = mock_embedding_service.encode_queries([fusion_input])
        assert result.shape == (1, 768)

        # Verify the tuple was passed through (not converted to video)
        call_args = mock_embedding_service.model.encode.call_args
        normalized_input = call_args[0][0][0]
        assert isinstance(normalized_input, tuple)
        assert normalized_input[0] == "query text"


class TestVideoProcessorOutput:
    """Test that VideoProcessor output is correctly normalized."""

    def test_video_processor_frames_normalized(self, mock_embedding_service):
        """Test that tuple[PIL.Image, ...] from VideoProcessor is normalized."""
        from src.document_processor.base import ProcessedChunk

        # Simulate VideoProcessor output
        frames = tuple([Image.new("RGB", (320, 240)) for _ in range(8)])
        chunk = ProcessedChunk(
            content=frames,
            modality="video_segment",
            metadata={"source": "test.mp4", "start_seconds": 0, "end_seconds": 10},
            segment_id="00000000",
        )

        # Encode the chunk content. 模态由调用方从 chunk.modality 翻译过来
        # （摄取侧见 src/ingestion/remote_worker.py 的 CHUNK_MODALITIES），
        # 服务端不会、也不应该靠 content 的类型去猜。
        modality = CHUNK_MODALITIES[chunk.modality]
        assert modality == "video"
        result = mock_embedding_service.encode_documents(
            [chunk.content], modality=modality
        )

        assert result.shape == (1, 768)

        # Verify normalization happened
        call_args = mock_embedding_service.model.encode.call_args
        normalized = call_args[0][0][0]
        assert isinstance(normalized, np.ndarray)
        assert normalized.shape == (8, 240, 320, 3)
        assert normalized.dtype == np.uint8


class TestAudioProcessorOutput:
    """Test that AudioProcessor output is correctly handled."""

    def test_audio_processor_numpy_array_passes_through(self, mock_embedding_service):
        """Test that numpy array from AudioProcessor passes through."""
        from src.document_processor.base import ProcessedChunk

        # Simulate AudioProcessor output (librosa returns numpy array)
        audio_array = np.random.randn(160000).astype(np.float32)  # 10 seconds at 16kHz
        chunk = ProcessedChunk(
            content=audio_array,
            modality="audio_segment",
            metadata={"source": "test.mp3", "start_seconds": 0, "end_seconds": 10},
            segment_id="00000000",
        )

        # Encode the chunk content
        mock_embedding_service.model.encode.return_value = np.random.randn(1, 768).astype(np.float32)
        result = mock_embedding_service.encode_documents([chunk.content])

        assert result.shape == (1, 768)

        # Verify numpy array passed through unchanged
        call_args = mock_embedding_service.model.encode.call_args
        normalized = call_args[0][0][0]
        assert isinstance(normalized, np.ndarray)
        assert np.array_equal(normalized, audio_array)
