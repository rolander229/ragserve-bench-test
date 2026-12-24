#!/usr/bin/env python3
"""Run the standalone multimodal reranker gRPC service."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from src.document_processor import VisualCandidateLoader
from src.reranker import JinaReranker
from src.rpc.lifecycle import bind_insecure_port, serve_until_stopped
from src.rpc.servers import create_server
from src.storage.filesystem import FileSystemObjectStore


def build_object_store(settings: Settings):
    if settings.object_store_backend == "postgres":
        if not settings.postgres_dsn:
            raise ValueError("RAG_POSTGRES_DSN is required for PostgreSQL")
        from src.storage.postgres_objects import PostgresObjectStore

        store = PostgresObjectStore(settings.postgres_dsn)
        store.initialize()
        return store
    if settings.object_store_backend == "minio":
        if not settings.minio_access_key or not settings.minio_secret_key:
            raise ValueError("MinIO access and secret keys are required")
        from src.storage.minio_store import MinioObjectStore

        return MinioObjectStore(
            settings.minio_endpoint,
            settings.minio_access_key,
            settings.minio_secret_key,
            settings.minio_bucket,
            secure=settings.minio_secure,
        )
    return FileSystemObjectStore(settings.object_store_root)


async def main() -> None:
    settings = Settings()
    object_store = build_object_store(settings)
    service = JinaReranker(
        settings.reranker_model_path,
        settings.reranker_model_revision,
        VisualCandidateLoader(object_store, settings.pdf_dpi),
        device=settings.device,
        max_concurrency=settings.reranker_max_concurrency,
        batch_size=settings.reranker_batch_size,
        max_candidates=settings.reranker_max_candidates,
        max_image_edge=settings.reranker_max_image_edge,
        text_max_length=settings.reranker_text_max_length,
        image_max_length=settings.reranker_image_max_length,
        dual_view=settings.reranker_dual_view,
        retrieval_rank_weight=settings.reranker_retrieval_rank_weight,
    )
    server = await create_server(
        reranker=service,
        max_message_bytes=settings.grpc_max_message_bytes,
    )
    bind_insecure_port(server, f"{settings.grpc_host}:{settings.grpc_port}")
    await serve_until_stopped(server)


if __name__ == "__main__":
    asyncio.run(main())
