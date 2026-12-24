#!/usr/bin/env python3
"""Run the persistent remote ingestion worker."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import Settings
from src.core.jobs import SQLiteJobRepository
from src.ingestion import SmolVLMVision, WhisperASR
from src.ingestion.remote_worker import RemoteIngestionWorker
from src.rpc.lifecycle import maintain_heartbeat, shutdown_event
from src.storage.filesystem import FileSystemObjectStore


async def main() -> None:
    settings = Settings()
    if settings.fake_services:
        repository = SQLiteJobRepository(settings.metadata_db_path)
        objects = FileSystemObjectStore(settings.object_store_root)
    else:
        if not settings.postgres_dsn:
            raise ValueError("RAG_POSTGRES_DSN is required")
        from src.storage.postgres import PostgresMetadataRepository

        repository = PostgresMetadataRepository(settings.postgres_dsn)
        repository.initialize()
        if settings.object_store_backend == "postgres":
            from src.storage.postgres_objects import PostgresObjectStore

            objects = PostgresObjectStore(settings.postgres_dsn)
            objects.initialize()
        elif settings.object_store_backend == "minio":
            if not settings.minio_access_key or not settings.minio_secret_key:
                raise ValueError("MinIO credentials are required")
            from src.storage.minio_store import MinioObjectStore

            objects = MinioObjectStore(
                settings.minio_endpoint,
                settings.minio_access_key,
                settings.minio_secret_key,
                settings.minio_bucket,
                secure=settings.minio_secure,
            )
        else:
            objects = FileSystemObjectStore(settings.object_store_root)
    worker = RemoteIngestionWorker(
        repository,
        objects,
        settings.embedding_grpc_target,
        settings.retrieval_grpc_target,
        settings.media_preprocess_grpc_target,
        # 拆分后的 embedding 副本拓扑；未配置的模态回退到总入口。
        embedding_targets=settings.embedding_targets(),
        stale_after_seconds=settings.ingestion_stale_after_seconds,
        recovery_interval_seconds=settings.ingestion_recovery_interval_seconds,
        job_heartbeat_seconds=settings.ingestion_job_heartbeat_seconds,
        rpc_batch_size=settings.ingestion_rpc_batch_size,
        max_message_bytes=settings.grpc_max_message_bytes,
        text_chunk_size=settings.text_chunk_size,
        text_chunk_overlap=settings.text_chunk_overlap,
        pdf_dpi=settings.pdf_dpi,
        media_segment_seconds=settings.media_segment_seconds,
        media_overlap_seconds=settings.media_overlap_seconds,
        media_frames_per_segment=settings.media_frames_per_segment,
        media_sample_rate=settings.media_sample_rate,
        media_max_audio_seconds=settings.media_max_audio_seconds,
        media_max_video_seconds=settings.media_max_video_seconds,
        media_max_video_fps=settings.media_max_video_fps,
        media_preprocess_timeout_seconds=settings.media_preprocess_timeout_seconds,
        media_preprocess_retries=settings.media_preprocess_retries,
        job_timeout_seconds=settings.ingestion_job_timeout_seconds,
        model_revision=settings.model_revision,
        pipeline_revision=settings.pipeline_revision,
        embedding_model=settings.embedding_model,
    )
    # Remote deployments keep heavyweight media models out of the ingestion
    # pod. Only initialize the local fallback when no preprocessor target is
    # configured; otherwise all media decoding/derivation happens remotely.
    if not settings.media_preprocess_grpc_target:
        media_device = settings.device if settings.device != "auto" else "cpu"
        worker.local_media_preprocess.asr = (
            WhisperASR(
                settings.media_asr_model,
                media_device,
                expected_revision=settings.media_asr_revision,
            )
            if settings.media_enable_asr else None
        )
        worker.local_media_preprocess.vision = (
            SmolVLMVision(
                settings.media_vision_model,
                media_device,
                expected_revision=settings.media_vision_revision,
            )
            if settings.media_enable_vision else None
        )
    try:
        await worker.check_dependencies()
        async with shutdown_event() as stop_requested:
            heartbeat = asyncio.create_task(
                maintain_heartbeat(
                    settings.ingestion_heartbeat_path,
                    stop_requested,
                    interval_seconds=settings.ingestion_heartbeat_seconds,
                )
            )
            try:
                await worker.run_forever(stop_requested)
            finally:
                stop_requested.set()
                await heartbeat
    finally:
        await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
