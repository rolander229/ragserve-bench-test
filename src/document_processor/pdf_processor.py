"""PDF document processor.

Converts each PDF page to a PIL Image using pdf2image.
Jina v5 model understands PDF pages visually, preserving layout,
tables, charts, and other structural information.
"""

from pathlib import Path

from loguru import logger
from pdf2image import convert_from_path

from .base import BaseProcessor, ProcessedChunk


class PDFProcessor(BaseProcessor):
    """Processes PDF files by converting each page to an image."""

    def __init__(self, dpi: int = 200):
        self.dpi = dpi

    def process(self, file_path: str) -> list[ProcessedChunk]:
        """Convert each PDF page to a PIL Image chunk.

        Args:
            file_path: Path to the PDF file.

        Returns:
            List of ProcessedChunk, one per page, with modality="image".
        """
        file_path = str(Path(file_path).resolve())
        logger.debug(f"Processing PDF: {file_path} (dpi={self.dpi})")

        images = convert_from_path(file_path, dpi=self.dpi)
        chunks = []

        for page_num, img in enumerate(images, 1):
            chunks.append(
                ProcessedChunk(
                    content=img,
                    modality="image",
                    segment_id=f"{page_num - 1:08d}",
                    metadata={
                        "source": file_path,
                        "page": page_num,
                        "total_pages": len(images),
                        "type": "pdf_page",
                    },
                )
            )

        logger.debug(f"  PDF generated {len(chunks)} page images")
        return chunks

    def __repr__(self) -> str:
        return f"PDFProcessor(dpi={self.dpi})"
