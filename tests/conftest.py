"""Shared test fixtures."""

import sys
from pathlib import Path

import pytest

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


@pytest.fixture
def sample_text_file(tmp_path):
    """Create a sample text file for testing."""
    text_file = tmp_path / "sample.txt"
    text_file.write_text(
        "Machine learning is a subset of artificial intelligence. "
        "It enables systems to learn and improve from experience "
        "without being explicitly programmed. Deep learning is "
        "a further subset of machine learning that uses neural "
        "networks with many layers."
    )
    return str(text_file)


@pytest.fixture
def sample_image_file(tmp_path):
    """Create a sample image file for testing."""
    from PIL import Image

    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    img_path = tmp_path / "sample.png"
    img.save(str(img_path))
    return str(img_path)


@pytest.fixture
def sample_md_file(tmp_path):
    """Create a sample markdown file for testing."""
    md_file = tmp_path / "sample.md"
    md_file.write_text(
        "# Introduction\n\n"
        "This is a sample markdown document for testing purposes.\n\n"
        "## Section 1\n\n"
        "Some content about RAG systems and vector databases.\n"
    )
    return str(md_file)
