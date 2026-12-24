"""Ingestion metadata propagation tests."""

from unittest.mock import MagicMock

import numpy as np

from src.ingestion import IngestPipeline


def test_ingest_file_adds_logical_document_identity(tmp_path):
    document = tmp_path / "document.txt"
    document.write_text("content for ingestion")
    embedding = MagicMock()
    embedding.encode_documents.return_value = np.asarray([[0.1, 0.2]])
    vector_store = MagicMock()
    vector_store.insert.return_value = [1]
    pipeline = IngestPipeline(
        embedding,
        vector_store,
        text_chunk_size=512,
        text_chunk_overlap=0,
    )

    count = pipeline.ingest_file(
        str(document),
        document_id="document-id",
        source="documents/object-key.txt",
    )

    assert count == 1
    metadata = vector_store.insert.call_args.args[1][0]
    assert metadata["content"] == "content for ingestion"
    assert metadata["document_id"] == "document-id"
    assert metadata["source"] == "documents/object-key.txt"
