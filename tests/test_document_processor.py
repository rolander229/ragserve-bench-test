"""Tests for document processors."""

import pytest
from PIL import Image

from src.document_processor import TextProcessor, ImageProcessor, ProcessedChunk


class TestTextProcessor:
    """Tests for TextProcessor."""

    def test_basic_chunking(self, sample_text_file):
        """Test that text is split into chunks."""
        processor = TextProcessor(chunk_size=100, overlap=20)
        chunks = processor.process(sample_text_file)

        assert len(chunks) > 0
        assert all(isinstance(c, ProcessedChunk) for c in chunks)
        assert all(c.modality == "text" for c in chunks)

    def test_chunk_metadata(self, sample_text_file):
        """Test that chunk metadata is correct."""
        processor = TextProcessor(chunk_size=100, overlap=20)
        chunks = processor.process(sample_text_file)

        for i, chunk in enumerate(chunks):
            assert "source" in chunk.metadata
            assert "chunk_id" in chunk.metadata
            assert "start_char" in chunk.metadata
            assert "end_char" in chunk.metadata
            assert chunk.metadata["type"] == "text_chunk"
            assert chunk.metadata["chunk_id"] == i

    def test_chunk_content_is_string(self, sample_text_file):
        """Test that chunk content is a string."""
        processor = TextProcessor(chunk_size=100, overlap=20)
        chunks = processor.process(sample_text_file)

        for chunk in chunks:
            assert isinstance(chunk.content, str)
            assert len(chunk.content) > 0

    def test_overlap_validation(self):
        """Test that overlap >= chunk_size raises ValueError."""
        with pytest.raises(ValueError):
            TextProcessor(chunk_size=100, overlap=100)

        with pytest.raises(ValueError):
            TextProcessor(chunk_size=100, overlap=200)

    def test_empty_file(self, tmp_path):
        """Test processing an empty file."""
        empty_file = tmp_path / "empty.txt"
        empty_file.write_text("")

        processor = TextProcessor()
        chunks = processor.process(str(empty_file))
        assert chunks == []

    def test_markdown_file(self, sample_md_file):
        """Test processing a markdown file."""
        processor = TextProcessor(chunk_size=50, overlap=10)
        chunks = processor.process(sample_md_file)

        assert len(chunks) > 0
        assert all(c.modality == "text" for c in chunks)


class TestImageProcessor:
    """Tests for ImageProcessor."""

    def test_load_image(self, sample_image_file):
        """Test that an image is loaded correctly."""
        processor = ImageProcessor()
        chunks = processor.process(sample_image_file)

        assert len(chunks) == 1
        assert chunks[0].modality == "image"
        assert isinstance(chunks[0].content, Image.Image)

    def test_image_metadata(self, sample_image_file):
        """Test that image metadata is correct."""
        processor = ImageProcessor()
        chunks = processor.process(sample_image_file)

        meta = chunks[0].metadata
        assert "source" in meta
        assert meta["type"] == "image"
        assert meta["width"] == 100
        assert meta["height"] == 100

    def test_image_is_rgb(self, sample_image_file):
        """Test that the loaded image is converted to RGB."""
        processor = ImageProcessor()
        chunks = processor.process(sample_image_file)

        assert chunks[0].content.mode == "RGB"
