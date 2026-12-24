from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Union

from PIL import Image


@dataclass
class ProcessedChunk:
    """A processed document chunk ready for embedding.

    Attributes:
        content: The actual content — text, image, audio samples, or video frames.
        modality: The modality type: text/image/audio_segment/video_segment.
        metadata: Source information including file path, page number, chunk ID, etc.
    """

    content: Any
    modality: str  # text | image | audio_segment | video_segment
    metadata: dict = field(default_factory=dict)
    document_id: str | None = None
    segment_id: str | None = None
    start_seconds: float | None = None
    end_seconds: float | None = None
    derived_text: str | None = None
    representative_frame: Any | None = None
    model_revision: str = ""
    pipeline_revision: str = ""


class BaseProcessor(ABC):
    """Abstract base class for document processors."""

    @abstractmethod
    def process(self, file_path: str) -> list[ProcessedChunk]:
        """Process a file and return a list of chunks.

        Args:
            file_path: Absolute or relative path to the file.

        Returns:
            A list of ProcessedChunk objects.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
