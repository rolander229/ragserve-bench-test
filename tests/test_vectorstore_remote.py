from unittest.mock import MagicMock, patch

import pytest

from src.vectorstore import MilvusVectorStore
from src.vectorstore.milvus_store import (
    VECTOR_INDEX_PARAMS,
    VECTOR_INDEX_TYPE,
    VECTOR_SEARCH_PARAMS,
)


@patch("src.vectorstore.milvus_store.MilvusClient")
def test_remote_uri_passes_connection_options(mock_client):
    client = MagicMock()
    client.has_collection.return_value = True
    client.list_indexes.return_value = ["vector"]
    mock_client.return_value = client

    store = MilvusVectorStore(
        uri="http://milvus:19530",
        collection_name="multimodal_docs",
        token="user:password",
        db_name="default",
        secure=True,
        timeout=12.0,
    )

    assert store.is_lite is False
    mock_client.assert_called_once_with(
        uri="http://milvus:19530",
        token="user:password",
        db_name="default",
        secure=True,
        timeout=12.0,
    )
    client.load_collection.assert_called_once_with("multimodal_docs")


@patch("src.vectorstore.milvus_store.MilvusClient")
def test_remote_cosine_score_is_not_converted(mock_client):
    client = MagicMock()
    client.has_collection.return_value = True
    client.list_indexes.return_value = ["vector"]
    client.search.return_value = [[{
        "id": 1,
        "distance": 0.75,
        "entity": {
            "metadata": "{}",
            "modality": "text_chunk",
            "source": "doc.txt",
        },
    }]]
    mock_client.return_value = client

    store = MilvusVectorStore(uri="http://milvus:19530")
    assert store.search([1.0], top_k=1)[0]["score"] == 0.75
    assert client.search.call_args.kwargs["search_params"] == VECTOR_SEARCH_PARAMS


@patch("src.vectorstore.milvus_store.MilvusClient")
def test_remote_search_rejects_more_results_than_requested(mock_client):
    client = MagicMock()
    client.has_collection.return_value = True
    client.list_indexes.return_value = ["vector"]
    client.search.return_value = [[
        {
            "id": 1,
            "distance": 0.9,
            "entity": {
                "metadata": "{}",
                "modality": "text_chunk",
                "source": "one.txt",
            },
        },
        {
            "id": 2,
            "distance": 0.8,
            "entity": {
                "metadata": "{}",
                "modality": "text_chunk",
                "source": "two.txt",
            },
        },
    ]]
    mock_client.return_value = client

    store = MilvusVectorStore(uri="http://milvus:19530")

    with pytest.raises(ValueError, match="more results"):
        store.search([1.0], top_k=1)


@patch("src.vectorstore.milvus_store.MilvusClient")
def test_remote_collection_without_index_creates_cosine_ivf_flat_index(mock_client):
    client = MagicMock()
    client.has_collection.return_value = True
    client.list_indexes.return_value = []
    mock_client.return_value = client

    MilvusVectorStore(uri="http://milvus:19530")

    index_params = client.prepare_index_params.return_value
    index_params.add_index.assert_called_once_with(
        field_name="vector",
        index_type=VECTOR_INDEX_TYPE,
        metric_type="IP",
        params=VECTOR_INDEX_PARAMS,
    )
    client.create_index.assert_called_once_with(
        collection_name="multimodal_docs",
        index_params=index_params,
    )


@patch("src.vectorstore.milvus_store.MilvusClient")
def test_remote_delete_queries_primary_keys_before_deleting(mock_client):
    client = MagicMock()
    client.has_collection.return_value = True
    client.list_indexes.return_value = ["vector"]
    client.query.return_value = [{"id": 7}, {"id": 11}]
    client.delete.return_value = {"delete_count": 2}
    mock_client.return_value = client

    store = MilvusVectorStore(uri="http://milvus:19530")

    assert store.delete_by_document_id("document-a") == 2
    client.query.assert_called_once_with(
        collection_name="multimodal_docs",
        filter='document_id == "document-a"',
        output_fields=["id"],
    )
    client.delete.assert_called_once_with(
        collection_name="multimodal_docs",
        ids=[7, 11],
    )


@patch("src.vectorstore.milvus_store.MilvusClient")
def test_remote_delete_skips_delete_when_document_has_no_vectors(mock_client):
    client = MagicMock()
    client.has_collection.return_value = True
    client.list_indexes.return_value = ["vector"]
    client.query.return_value = []
    mock_client.return_value = client

    store = MilvusVectorStore(uri="http://milvus:19530")

    assert store.delete_by_document_id("missing-document") == 0
    client.query.assert_called_once_with(
        collection_name="multimodal_docs",
        filter='document_id == "missing-document"',
        output_fields=["id"],
    )
    client.delete.assert_not_called()
