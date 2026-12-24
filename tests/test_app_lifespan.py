"""FastAPI lifespan dependency isolation tests."""

from os import environ
from unittest.mock import MagicMock, patch

import pytest

from src.serving import routes
from src.serving.app import app, lifespan
from src.serving.generation import DisabledGenerationAdapter


@pytest.mark.asyncio
async def test_remote_lifespan_resets_stale_route_dependencies(tmp_path):
    routes.embedding_service = MagicMock()
    routes.vector_store = MagicMock()
    routes.ingest_pipeline = MagicMock()
    routes.generation_adapter = MagicMock()
    environment = {
        **environ,
        "RAG_DEPLOYMENT_MODE": "remote",
        "RAG_METADATA_BACKEND": "sqlite",
        "RAG_OBJECT_STORE_BACKEND": "filesystem",
        "RAG_METADATA_DB_PATH": str(tmp_path / "metadata.db"),
        "RAG_OBJECT_STORE_ROOT": str(tmp_path / "objects"),
        "RAG_MAX_UPLOAD_BYTES": "4096",
        "RAG_GENERATION_BASE_URL": "",
        }

    with patch.dict(environ, environment, clear=True):
        async with lifespan(app):
            assert routes.embedding_service is None
            assert routes.vector_store is None
            assert routes.ingest_pipeline is None
            assert isinstance(
                routes.generation_adapter, DisabledGenerationAdapter
            )
            assert routes.job_repository is not None
            assert routes.object_store is not None
            assert routes.max_upload_bytes == 4096

    assert routes.job_repository is None
    assert routes.object_store is None
    assert isinstance(routes.generation_adapter, DisabledGenerationAdapter)
