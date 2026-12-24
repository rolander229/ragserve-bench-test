"""Image file processor.

Loads image files as PIL Images for embedding.
"""

from pathlib import Path

from loguru import logger
from PIL import Image

from .base import BaseProcessor, ProcessedChunk


class ImageProcessor(BaseProcessor):
    """Processes image files by loading them as PIL Images."""

    def process(self, file_path: str) -> list[ProcessedChunk]:
        """Load an image file.

        Args:
            file_path: Path to the image file (.jpg, .png, etc.).

        Returns:
            List containing a single ProcessedChunk with modality="image".
        """
        file_path = str(Path(file_path).resolve())
        logger.debug(f"Processing image: {file_path}")

        img = Image.open(file_path).convert("RGB")

        return [
            ProcessedChunk(
                content=img,
                modality="image",
                segment_id="00000000",
                metadata={
                    "source": file_path,
                    "type": "image",
                    "width": img.width,
                    "height": img.height,
                },
            )
        ]
