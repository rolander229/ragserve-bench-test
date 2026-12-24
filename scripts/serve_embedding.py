#!/usr/bin/env python3
"""Run the standalone embedding gRPC service."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from src.embedding import EmbeddingService
from src.fakes import FakeEmbeddingService
from src.rpc.lifecycle import bind_insecure_port, serve_until_stopped
from src.rpc.servers import create_server


async def main() -> None:
    settings = Settings()
    service = (
        FakeEmbeddingService(settings.embedding_dim)
        if settings.fake_services
        else EmbeddingService(
            settings.model_path,
            settings.device,
            model_name=settings.embedding_model,
            expected_revision=settings.model_revision or None,
            pipeline_revision=settings.pipeline_revision,
        )
    )
    if getattr(service, "embedding_dim", settings.embedding_dim) != settings.embedding_dim:
        raise ValueError(
            "Embedding model dimension does not match configured dimension: "
            f"loaded {getattr(service, 'embedding_dim', None)}, expected {settings.embedding_dim}"
        )
    server = await create_server(
        embedding=service,
        embedding_max_concurrency=settings.embedding_max_concurrency,
        embedding_query_concurrency=settings.embedding_query_concurrency,
        embedding_document_concurrency=settings.embedding_document_concurrency,
        embedding_max_batch_size=settings.embedding_max_batch_size,
        embedding_batch_wait_ms=settings.embedding_batch_wait_ms,
        embedding_queue_size=settings.embedding_queue_size,
        embedding_modality=settings.embedding_modality,
        max_message_bytes=settings.grpc_max_message_bytes,
    )
    bind_insecure_port(server, f"{settings.grpc_host}:{settings.grpc_port}")
    await serve_until_stopped(server)


if __name__ == "__main__":
    asyncio.run(main())
