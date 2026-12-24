"""Shared, deterministic media boundary validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import io

from .errors import InvalidArgument, ResourceExhausted


@dataclass(frozen=True)
class MediaLimits:
    max_part_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 16_777_216
    max_image_edge: int = 8192
    max_audio_seconds: float = 600.0
    max_video_seconds: float = 300.0
    max_video_fps: float = 30.0
    sample_rate: int = 16000


class MediaValidator:
    def __init__(self, limits: MediaLimits | None = None):
        self.limits = limits or MediaLimits()

    def validate(self, kind: str, payload: Any, mime_type: str | None = None) -> Any:
        if kind not in {"image", "audio", "video", "pdf"}:
            raise InvalidArgument("Unsupported media kind")
        if mime_type is not None:
            if not isinstance(mime_type, str) or "/" not in mime_type:
                raise InvalidArgument("mime_type must be a valid MIME type")
            mime_prefix = mime_type.split("/", 1)[0].lower()
        else:
            mime_prefix = None
        if mime_prefix and mime_prefix != kind and not (kind == "pdf" and mime_type.lower() == "application/pdf"):
            raise InvalidArgument("Media MIME type does not match kind")
        size = len(payload) if isinstance(payload, (bytes, bytearray, memoryview)) else 0
        if isinstance(payload, (bytes, bytearray, memoryview)) and size == 0:
            raise InvalidArgument("Media payload must not be empty")
        if size > self.limits.max_part_bytes:
            raise ResourceExhausted("Media part exceeds size limit")
        if kind == "pdf":
            return payload
        if kind == "image":
            try:
                from PIL import Image
                image = payload if isinstance(payload, Image.Image) else Image.open(io.BytesIO(bytes(payload)))
                if image.width > self.limits.max_image_edge or image.height > self.limits.max_image_edge or image.width * image.height > self.limits.max_image_pixels:
                    raise ResourceExhausted("Image dimensions exceed limit")
            except (InvalidArgument, ResourceExhausted):
                raise
            except Exception as exc:
                raise InvalidArgument("Invalid image payload") from exc
        elif kind == "audio" and size:
            try:
                import soundfile as sf
                info = sf.info(io.BytesIO(bytes(payload)))
                if info.duration > self.limits.max_audio_seconds:
                    raise ResourceExhausted("Audio duration exceeds limit")
            except (InvalidArgument, ResourceExhausted):
                raise
            except Exception as exc:
                # libsndfile does not decode every container (notably MP3 and
                # M4A). Let the processor/FFmpeg path validate those formats
                # rather than rejecting valid media at the API boundary.
                compressed = {
                    "audio/mpeg", "audio/mp3", "audio/mp4", "audio/x-m4a",
                    "audio/aac", "audio/ogg", "audio/webm",
                }
                if mime_type and mime_type.lower() in compressed:
                    # The downstream AudioProcessor performs authoritative
                    # FFmpeg/librosa decoding and duration checks.
                    pass
                else:
                    raise InvalidArgument("Invalid audio payload") from exc
        elif kind == "video" and size:
            try:
                import av
                container = av.open(io.BytesIO(bytes(payload)))
                stream = container.streams.video[0]
                duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
                fps = float(stream.average_rate or 0.0)
                container.close()
                if duration > self.limits.max_video_seconds or fps > self.limits.max_video_fps:
                    raise ResourceExhausted("Video duration or frame rate exceeds limit")
            except (InvalidArgument, ResourceExhausted):
                raise
            except ImportError:
                pass
            except Exception as exc:
                raise InvalidArgument("Invalid video payload") from exc
        return payload
