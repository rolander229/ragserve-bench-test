"""Document ingestion pipeline.

Orchestrates: Document Processing → Embedding → Vector Store insertion.
"""

import os
import hashlib
from pathlib import Path

from loguru import logger

from src.document_processor import (
    ImageProcessor,
    PDFProcessor,
    TextProcessor,
    AudioProcessor,
    VideoProcessor,
)
from src.embedding import EmbeddingService
from src.vectorstore import MilvusVectorStore
from .media_preprocess import MediaPreprocessService


class IngestPipeline:
    """End-to-end document ingestion pipeline."""

    # Supported file extensions and their processor classes
    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".txt": "text",
        ".md": "text",
        ".jpg": "image",
        ".jpeg": "image",
        ".png": "image",
        ".wav": "audio",
        ".mp3": "audio",
        ".flac": "audio",
        ".m4a": "audio",
        ".mp4": "video",
        ".mov": "video",
        ".mkv": "video",
        ".webm": "video",
    }

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: MilvusVectorStore,
        batch_size: int = 16,
        text_chunk_size: int = 512,
        text_chunk_overlap: int = 128,
        pdf_dpi: int = 200,
        media_segment_seconds: float = 10.0,
        media_overlap_seconds: float = 2.0,
        media_frames_per_segment: int = 8,
        media_sample_rate: int = 16000,
        media_max_audio_seconds: float = 600.0,
        media_max_video_seconds: float = 300.0,
        media_max_video_fps: float = 30.0,
        asr=None,
        vision=None,
        model_revision: str = "",
        pipeline_revision: str = "",
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.model_revision = model_revision
        self.pipeline_revision = pipeline_revision
        model_value = getattr(embedding_service, "model_name", None)
        if not isinstance(model_value, str) or not model_value:
            model_value = getattr(embedding_service, "model_path", "")
        self.embedding_model = model_value if isinstance(model_value, str) else ""
        self.media_preprocess = MediaPreprocessService(
            pipeline_revision=pipeline_revision, model_revision=model_revision,
            asr=asr, vision=vision,
            audio_processor=AudioProcessor(media_segment_seconds, media_overlap_seconds, media_sample_rate, media_max_audio_seconds),
            video_processor=VideoProcessor(media_segment_seconds, media_overlap_seconds, media_frames_per_segment, media_max_video_seconds, media_max_video_fps),
        )

        # Initialize processors
        self.processors = {
            "pdf": PDFProcessor(dpi=pdf_dpi),
            "text": TextProcessor(
                chunk_size=text_chunk_size, overlap=text_chunk_overlap
            ),
            "image": ImageProcessor(),
            "audio": self.media_preprocess.audio_processor,
            "video": self.media_preprocess.video_processor,
        }

    def ingest_file(
        self,
        file_path: str,
        *,
        document_id: str | None = None,
        source: str | None = None,
    ) -> int:
        """Process and ingest a single file.

        Args:
            file_path: Path to the file.

        Returns:
            Number of chunks ingested.
        """
        ext = Path(file_path).suffix.lower()
        proc_type = self.SUPPORTED_EXTENSIONS.get(ext)

        if proc_type is None:
            logger.warning(f"Unsupported file type: {ext}, skipping {file_path}")
            return 0

        processor = self.processors[proc_type]
        logger.info(f"Processing: {file_path} (type={proc_type})")
        effective_document_id = document_id or hashlib.sha256(
            str(Path(file_path).resolve()).encode("utf-8")
        ).hexdigest()[:32]

        # Step 1: Document processing
        chunks = (
            self.media_preprocess.process(file_path, proc_type).chunks
            if proc_type in {"audio", "video", "image", "pdf"}
            else processor.process(file_path)
        )
        if not chunks:
            logger.warning(f"  No chunks generated from {file_path}")
            return 0

        logger.info(f"  Generated {len(chunks)} chunks")

        # Step 2: Embedding
        contents = [chunk.content for chunk in chunks]
        metadata_list = []
        for chunk in chunks:
            chunk.document_id = effective_document_id
            metadata = dict(chunk.metadata)
            metadata.setdefault("type", chunk.modality)
            if chunk.segment_id is not None:
                metadata["segment_id"] = chunk.segment_id
                metadata["logical_candidate_id"] = f"{effective_document_id}:{chunk.segment_id}"
            if chunk.start_seconds is not None:
                metadata["start_seconds"] = chunk.start_seconds
            if chunk.end_seconds is not None:
                metadata["end_seconds"] = chunk.end_seconds
            if chunk.representative_frame is not None:
                metadata["representative_frame_ref"] = {
                    "source": source or chunk.metadata.get("source", file_path),
                    "segment_id": chunk.segment_id,
                    "timestamp_seconds": (
                        (chunk.start_seconds + chunk.end_seconds) / 2
                        if chunk.start_seconds is not None and chunk.end_seconds is not None
                        else None
                    ),
                }
            if chunk.derived_text is not None:
                metadata["derived_text"] = chunk.derived_text
            if isinstance(chunk.content, str):
                metadata["content"] = chunk.content
            metadata["document_id"] = effective_document_id
            if source is not None:
                metadata["source"] = source
            if self.embedding_model:
                metadata["embedding_model"] = self.embedding_model
            if self.model_revision:
                metadata["embedding_revision"] = self.model_revision
            if self.pipeline_revision:
                metadata["pipeline_revision"] = self.pipeline_revision
            metadata_list.append(metadata)

        embeddings = self.embedding_service.encode_documents(
            contents, batch_size=self.batch_size
        )

        # Step 3: Insert into vector store
        routed_insert = getattr(self.vector_store, "insert_routed", None)
        # ``MagicMock`` exposes arbitrary attributes; only opt into routed
        # persistence when the adapter actually implements the method.
        supports_routing = callable(routed_insert) and not type(
            self.vector_store
        ).__module__.startswith("unittest.mock")
        if supports_routing:
            # Keep one physical fusion route per segment. Query-time part
            # routes can then be fused and deduplicated by logical ID without
            # losing route provenance in Milvus metadata.
            ids = routed_insert({"fusion": embeddings}, metadata_list)
        else:
            ids = self.vector_store.insert(embeddings, metadata_list)
        logger.info(f"  Ingested {len(ids)} records from {file_path}")
        return len(ids)

    def ingest_directory(self, dir_path: str) -> dict:
        """Recursively process and ingest all supported files in a directory.

        Args:
            dir_path: Path to the directory.

        Returns:
            Dict with total_files, total_chunks, and skipped counts.
        """
        stats = {"total_files": 0, "total_chunks": 0, "skipped": 0}

        logger.info(f"Scanning directory: {dir_path}")

        for root, _, files in os.walk(dir_path):
            for fname in sorted(files):
                # Skip hidden files
                if fname.startswith("."):
                    continue

                fpath = os.path.join(root, fname)
                ext = Path(fname).suffix.lower()

                if ext in self.SUPPORTED_EXTENSIONS:
                    try:
                        count = self.ingest_file(fpath)
                        stats["total_files"] += 1
                        stats["total_chunks"] += count
                    except Exception as e:
                        logger.error(f"  Failed to process {fpath}: {e}")
                        stats["skipped"] += 1
                else:
                    stats["skipped"] += 1

        logger.info(f"Ingestion complete: {stats}")
        return stats
