"""Restore visual retrieval candidates from the source object store."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from pdf2image import convert_from_path
from PIL import Image

from src.core.contracts import Candidate
from src.core.errors import InvalidArgument, RagbenchError, StorageError
from src.core.storage import ObjectStore


class VisualCandidateLoader:
    """Load an image or rendered PDF page for a retrieval candidate."""

    def __init__(self, object_store: ObjectStore, pdf_dpi: int = 200):
        if pdf_dpi < 1:
            raise ValueError("pdf_dpi must be positive")
        self.object_store = object_store
        self.pdf_dpi = pdf_dpi

    def load(self, candidate: Candidate) -> Image.Image:
        """Return the candidate media as a fully loaded RGB image."""
        source = candidate.source or candidate.metadata.get("source", "")
        if not source:
            raise InvalidArgument("Visual candidate source is required")
        if candidate.modality not in {"image", "pdf_page", "video_segment"}:
            raise InvalidArgument(
                f"Unsupported visual candidate modality: {candidate.modality}"
            )

        with TemporaryDirectory() as directory:
            filename = Path(source).name or "source"
            local_path = str(Path(directory) / filename)
            try:
                self.object_store.download(source, local_path)
            except RagbenchError:
                raise
            except Exception as exc:
                raise StorageError(
                    f"Unable to load visual candidate source: {source}"
                ) from exc

            if candidate.modality == "image":
                return self._load_image(local_path)
            if candidate.modality == "video_segment":
                return self._load_video_frame(local_path, candidate)
            return self._load_pdf_page(local_path, candidate)

    @staticmethod
    def _load_image(local_path: str) -> Image.Image:
        try:
            with Image.open(local_path) as image:
                loaded = image.convert("RGB")
                loaded.load()
                return loaded
        except Exception as exc:
            raise InvalidArgument(
                "Visual candidate source is not a valid image"
            ) from exc

    def _load_pdf_page(
        self, local_path: str, candidate: Candidate
    ) -> Image.Image:
        page = candidate.metadata.get("page")
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise InvalidArgument("PDF candidate page must be a positive integer")
        total_pages = candidate.metadata.get("total_pages")
        if isinstance(total_pages, int) and page > total_pages:
            raise InvalidArgument("PDF candidate page exceeds total_pages")
        try:
            pages = convert_from_path(
                local_path,
                dpi=self.pdf_dpi,
                first_page=page,
                last_page=page,
            )
        except Exception as exc:
            raise InvalidArgument("Unable to render PDF candidate page") from exc
        if len(pages) != 1:
            raise InvalidArgument("PDF candidate page could not be rendered")
        image = pages[0].convert("RGB")
        image.load()
        return image

    @staticmethod
    def _load_video_frame(local_path: str, candidate: Candidate) -> Image.Image:
        try:
            import av
            container = av.open(local_path)
            target = float(candidate.metadata.get("start_seconds", 0.0) or 0.0)
            end = float(candidate.metadata.get("end_seconds", target) or target)
            selected = None
            for frame in container.decode(video=0):
                if float(frame.time) >= (target + end) / 2:
                    selected = frame.to_image().convert("RGB")
                    break
            container.close()
            if selected is None:
                raise ValueError("video segment has no decodable frame")
            selected.load()
            return selected
        except Exception as exc:
            raise InvalidArgument("Unable to decode video candidate frame") from exc
