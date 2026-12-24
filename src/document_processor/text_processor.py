"""Text document processor.

Splits text files into overlapping chunks for embedding.
"""

from pathlib import Path

from loguru import logger

from .base import BaseProcessor, ProcessedChunk


class TextProcessor(BaseProcessor):
    """Processes text files by splitting into overlapping chunks."""

    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        if overlap >= chunk_size:
            raise ValueError(
                f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.overlap = overlap

    def process(self, file_path: str) -> list[ProcessedChunk]:
        """Split a text file into overlapping chunks.

        Args:
            file_path: Path to the text file (.txt, .md, etc.).

        Returns:
            List of ProcessedChunk with modality="text".
        """
        file_path = str(Path(file_path).resolve())
        logger.debug(f"Processing text: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        if not text.strip():
            logger.warning(f"  Empty file: {file_path}")
            return []

        chunks = []
        start = 0
        chunk_id = 0
        step = self.chunk_size - self.overlap

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]

            # Skip chunks that are only whitespace
            if chunk_text.strip():
                chunks.append(
                    ProcessedChunk(
                        content=chunk_text,
                        modality="text",
                        segment_id=f"{chunk_id:08d}",
                        metadata={
                            "source": file_path,
                            "chunk_id": chunk_id,
                            "start_char": start,
                            "end_char": end,
                            "type": "text_chunk",
                        },
                    )
                )
                chunk_id += 1

            # If we've reached the end, stop
            if end >= len(text):
                break

            start += step

        logger.debug(f"  Text generated {len(chunks)} chunks")
        return chunks

    def __repr__(self) -> str:
        return f"TextProcessor(chunk_size={self.chunk_size}, overlap={self.overlap})"
