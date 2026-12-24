#!/usr/bin/env python3
"""Offline document ingestion script.

Usage:
    python scripts/ingest.py --input ./data/documents
    python scripts/ingest.py --input ./data/documents/paper.pdf
    python scripts/ingest.py --input ./data/documents --reset
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from loguru import logger

from config.settings import Settings
from src.embedding import EmbeddingService
from src.ingestion import IngestPipeline, SmolVLMVision, WhisperASR
from src.vectorstore import MilvusVectorStore


def main():
    parser = argparse.ArgumentParser(description="Offline document ingestion")
    parser.add_argument(
        "--input", required=True, help="File or directory path to ingest"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override batch size"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the collection before ingestion",
    )
    args = parser.parse_args()

    # Load settings
    settings = Settings()
    if args.batch_size:
        settings.batch_size = args.batch_size

    # Initialize components
    logger.info("Initializing embedding service...")
    embedding_service = EmbeddingService(
        model_path=settings.model_path,
        device=settings.device,
        model_name=settings.embedding_model,
        expected_revision=settings.model_revision or None,
        pipeline_revision=settings.pipeline_revision,
    )

    logger.info("Initializing vector store...")
    embedding_model = getattr(embedding_service, "model_name", None)
    if not isinstance(embedding_model, str) or not embedding_model:
        embedding_model = getattr(embedding_service, "model_path", None)
    embedding_revision = (
        getattr(embedding_service, "revision", None)
        or settings.model_revision
    )
    vector_store = MilvusVectorStore(
        uri=settings.vector_store_uri,
        collection_name=settings.collection_name,
        dim=settings.embedding_dim,
        embedding_model=embedding_model,
        embedding_revision=embedding_revision or None,
        pipeline_revision=settings.pipeline_revision,
    )

    # Reset if requested
    if args.reset:
        logger.warning("Resetting collection...")
        vector_store.drop_collection()
        vector_store = MilvusVectorStore(
            uri=settings.vector_store_uri,
            collection_name=settings.collection_name,
            dim=settings.embedding_dim,
            embedding_model=embedding_model,
            embedding_revision=embedding_revision or None,
            pipeline_revision=settings.pipeline_revision,
        )

    # Derived text is mandatory for media/visual generation context. Models
    # remain opt-in for the lightweight offline command, but a media document
    # will fail explicitly when the corresponding adapter is disabled.
    media_device = settings.device if settings.device != "auto" else "cpu"
    asr = (
        WhisperASR(
            settings.media_asr_model,
            media_device,
            expected_revision=settings.media_asr_revision,
        )
        if settings.media_enable_asr else None
    )
    vision = (
        SmolVLMVision(
            settings.media_vision_model,
            media_device,
            expected_revision=settings.media_vision_revision,
        )
        if settings.media_enable_vision else None
    )

    # Create pipeline
    pipeline = IngestPipeline(
        embedding_service=embedding_service,
        vector_store=vector_store,
        batch_size=settings.batch_size,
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
        asr=asr,
        vision=vision,
        model_revision=embedding_revision,
        pipeline_revision=settings.pipeline_revision,
    )

    # Run ingestion
    input_path = args.input
    if Path(input_path).is_file():
        count = pipeline.ingest_file(input_path)
        logger.info(f"Done. Ingested {count} chunks from {input_path}")
    elif Path(input_path).is_dir():
        stats = pipeline.ingest_directory(input_path)
        logger.info(f"Done. Stats: {stats}")
    else:
        logger.error(f"Path does not exist: {input_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
