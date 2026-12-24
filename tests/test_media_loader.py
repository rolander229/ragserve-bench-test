"""Tests for restoring visual candidates from source objects."""

from io import BytesIO
from unittest.mock import patch

import pytest
from PIL import Image

from src.core.contracts import Candidate
from src.core.errors import InvalidArgument, StorageError
from src.document_processor import VisualCandidateLoader
from src.storage.filesystem import FileSystemObjectStore


def _candidate(modality, source, metadata=None):
    return Candidate(
        id=1,
        score=0.9,
        source=source,
        modality=modality,
        metadata=metadata or {},
    )


def test_loads_image_candidate_as_rgb(tmp_path):
    store = FileSystemObjectStore(str(tmp_path / "objects"))
    buffer = BytesIO()
    Image.new("RGBA", (12, 8), (255, 0, 0, 128)).save(buffer, format="PNG")
    content = buffer.getvalue()
    store.put("documents/image.png", BytesIO(content), len(content))

    image = VisualCandidateLoader(store).load(
        _candidate("image", "documents/image.png")
    )

    assert image.mode == "RGB"
    assert image.size == (12, 8)


def test_renders_only_requested_pdf_page(tmp_path):
    store = FileSystemObjectStore(str(tmp_path / "objects"))
    content = b"placeholder PDF"
    store.put("documents/file.pdf", BytesIO(content), len(content))
    rendered = Image.new("RGB", (20, 30), "white")

    with patch(
        "src.document_processor.media_loader.convert_from_path",
        return_value=[rendered],
    ) as convert:
        image = VisualCandidateLoader(store, pdf_dpi=144).load(
            _candidate(
                "pdf_page",
                "documents/file.pdf",
                {"page": 3, "total_pages": 5},
            )
        )

    assert image.size == (20, 30)
    assert convert.call_args.kwargs == {
        "dpi": 144,
        "first_page": 3,
        "last_page": 3,
    }


@pytest.mark.parametrize("page", [None, 0, -1, "1", True])
def test_rejects_invalid_pdf_page(tmp_path, page):
    store = FileSystemObjectStore(str(tmp_path / "objects"))
    content = b"placeholder PDF"
    store.put("documents/file.pdf", BytesIO(content), len(content))

    with pytest.raises(InvalidArgument, match="positive integer"):
        VisualCandidateLoader(store).load(
            _candidate("pdf_page", "documents/file.pdf", {"page": page})
        )


def test_rejects_missing_source_object(tmp_path):
    store = FileSystemObjectStore(str(tmp_path / "objects"))

    with pytest.raises(StorageError, match="Unable to load"):
        VisualCandidateLoader(store).load(
            _candidate("image", "documents/missing.png")
        )
