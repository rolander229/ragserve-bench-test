#!/usr/bin/env python3
"""Run the standalone retrieval gRPC service."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from src.fakes import FakeVectorStore
from src.rpc.lifecycle import bind_insecure_port, serve_until_stopped
from src.rpc.servers import create_server
from src.vectorstore import MilvusVectorStore


async def main() -> None:
    settings = Settings()
    store = (
        FakeVectorStore()
        if settings.fake_services
        else MilvusVectorStore(
            uri=settings.vector_store_uri,
            collection_name=settings.collection_name,
            image_text_enabled=settings.image_text_retrieval_enabled,
            dim=settings.embedding_dim,
            token=settings.vector_store_token,
            db_name=settings.vector_store_db_name,
            secure=settings.vector_store_secure,
            timeout=settings.vector_store_timeout_seconds,
            embedding_model=settings.embedding_model,
            embedding_revision=settings.model_revision or None,
            pipeline_revision=settings.pipeline_revision,
        )
    )
    server = await create_server(
        retrieval=store, max_message_bytes=settings.grpc_max_message_bytes
    )
    bind_insecure_port(server, f"{settings.grpc_host}:{settings.grpc_port}")
    await serve_until_stopped(server)


if __name__ == "__main__":
    asyncio.run(main())
