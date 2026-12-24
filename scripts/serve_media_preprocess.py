#!/usr/bin/env python3
"""Run the standalone media preprocessing gRPC service."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import Settings
from src.ingestion.media_preprocess import MediaPreprocessService, WhisperASR, SmolVLMVision
from src.document_processor import AudioProcessor, PDFProcessor, VideoProcessor
from src.core.media_validation import MediaLimits
from src.rpc.lifecycle import bind_insecure_port, serve_until_stopped
from src.rpc.servers import create_server


async def main() -> None:
    settings = Settings()
    device = _resolve_device(settings.device)
    asr = WhisperASR(
        settings.media_asr_model,
        device,
        expected_revision=settings.media_asr_revision,
    ) if settings.media_enable_asr else None
    vision = SmolVLMVision(
        settings.media_vision_model,
        device,
        expected_revision=settings.media_vision_revision,
    ) if settings.media_enable_vision else None
    service = MediaPreprocessService(
        pipeline_revision=settings.pipeline_revision,
        model_revision=settings.model_revision,
        audio_processor=AudioProcessor(
            settings.media_segment_seconds, settings.media_overlap_seconds, settings.media_sample_rate,
            settings.media_max_audio_seconds,
        ),
        # PDF 页是这一侧渲染的，所以 dpi 要跟着 RAG_PDF_DPI 走，否则 gateway/ingestion
        # 里配的分辨率对这种模态不生效（PDFProcessor 默认 200 只是巧合地和 chart 默认一致）。
        pdf_processor=PDFProcessor(settings.pdf_dpi),
        video_processor=VideoProcessor(
            settings.media_segment_seconds, settings.media_overlap_seconds, settings.media_frames_per_segment,
            settings.media_max_video_seconds, settings.media_max_video_fps,
        ),
        asr=asr, vision=vision,
    )
    server = await create_server(
        media_preprocess=service,
        max_message_bytes=settings.grpc_max_message_bytes,
        media_limits=MediaLimits(
            max_part_bytes=settings.media_max_part_bytes,
            max_image_pixels=settings.media_max_image_pixels,
            max_image_edge=settings.media_max_image_edge,
            max_audio_seconds=settings.media_max_audio_seconds,
            max_video_seconds=settings.media_max_video_seconds,
            max_video_fps=settings.media_max_video_fps,
            sample_rate=settings.media_sample_rate,
        ),
        media_preprocess_max_concurrency=settings.media_preprocess_max_concurrency,
    )
    bind_insecure_port(server, f"{settings.grpc_host}:{settings.grpc_port}")
    await serve_until_stopped(server)


def _resolve_device(configured: str) -> str:
    """把 "auto" 解析成实际设备，避免 GPU 镜像里静默退回 CPU 推理。"""
    if configured != "auto":
        return configured
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


if __name__ == "__main__":
    asyncio.run(main())
