"""Tests for MilvusVectorStore."""

import numpy as np
import pytest

from src.vectorstore import MilvusVectorStore


@pytest.fixture
def vector_store(tmp_path):
    """Create a temporary MilvusVectorStore."""
    db_path = str(tmp_path / "test.db")
    store = MilvusVectorStore(
        db_path=db_path,
        collection_name="test_collection",
        dim=64,  # Use small dim for fast tests
    )
    yield store
    store.drop_collection()


class TestMilvusVectorStore:
    """Tests for MilvusVectorStore."""

    def test_create_collection(self, vector_store):
        """Test that collection is created."""
        assert vector_store.client.has_collection("test_collection")

    def test_insert_and_search(self, vector_store):
        """Test inserting vectors and searching."""
        # Create test data
        np.random.seed(42)
        embeddings = np.random.randn(5, 64).astype(np.float32)
        metadata_list = [
            {"source": f"doc_{i}.txt", "type": "text_chunk", "chunk_id": i}
            for i in range(5)
        ]

        # Insert
        ids = vector_store.insert(embeddings, metadata_list)
        assert len(ids) == 5

        # Search with the first vector
        results = vector_store.search(embeddings[0], top_k=3)
        assert len(results) <= 3
        # COSINE results are similarity scores, sorted from highest to lowest.
        assert results[0]["score"] >= results[-1]["score"]
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)
        assert results[0]["source"] == "doc_0.txt"

    def test_search_returns_metadata(self, vector_store):
        """Test that search results include metadata."""
        embeddings = np.random.randn(3, 64).astype(np.float32)
        metadata_list = [
            {"source": "test.txt", "type": "text_chunk", "info": "hello"},
            {"source": "test.pdf", "type": "pdf_page", "page": 1},
            {"source": "test.png", "type": "image", "width": 100},
        ]

        vector_store.insert(embeddings, metadata_list)
        results = vector_store.search(embeddings[0], top_k=3)

        for r in results:
            assert "id" in r
            assert "score" in r
            assert "metadata" in r
            assert "modality" in r
            assert "source" in r

    def test_search_accepts_rpc_vector_list(self, vector_store):
        embeddings = np.random.randn(1, 64).astype(np.float32)
        vector_store.insert(
            embeddings,
            [{"source": "rpc.txt", "type": "text_chunk"}],
        )

        results = vector_store.search(embeddings[0].tolist(), top_k=1)

        assert results[0]["source"] == "rpc.txt"

    def test_delete_by_document_id(self, vector_store):
        embeddings = np.random.randn(2, 64).astype(np.float32)
        vector_store.insert(
            embeddings,
            [
                {
                    "document_id": "document-a",
                    "source": "a.txt",
                    "type": "text_chunk",
                },
                {
                    "document_id": "document-b",
                    "source": "b.txt",
                    "type": "text_chunk",
                },
            ],
        )

        deleted = vector_store.delete_by_document_id("document-a")

        assert deleted == 1
        results = vector_store.search(embeddings[0], top_k=10)
        assert [result["source"] for result in results] == ["b.txt"]

    def test_collection_stats(self, vector_store):
        """Test getting collection stats."""
        stats = vector_store.get_collection_stats()
        assert isinstance(stats, dict)

    def test_drop_and_recreate(self, tmp_path):
        """Test dropping and recreating a collection."""
        db_path = str(tmp_path / "test_drop.db")
        store = MilvusVectorStore(db_path, "drop_test", dim=64)

        # Insert some data
        embeddings = np.random.randn(2, 64).astype(np.float32)
        metadata = [{"source": "a.txt", "type": "text"}, {"source": "b.txt", "type": "text"}]
        store.insert(embeddings, metadata)

        # Drop
        store.drop_collection()
        assert not store.client.has_collection("drop_test")

        # Recreate
        store2 = MilvusVectorStore(db_path, "drop_test", dim=64)
        assert store2.client.has_collection("drop_test")
        store2.drop_collection()
