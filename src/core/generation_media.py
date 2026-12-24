"""Bounded image evidence shared by local, HTTP and gRPC generation paths."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

from PIL import Image

from .contracts import QueryInput
from .errors import InvalidArgument, ResourceExhausted
from .media_validation import MediaValidator


def image_data_url(value) -> str:
    """Encode visual pixels losslessly; no captions or arbitrary URLs are substituted."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        data = bytes(value)
        MediaValidator().validate("image", data)
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.format in {"JPEG", "PNG", "WEBP"}:
                return f"data:image/{image.format.lower()};base64," + base64.b64encode(data).decode()
            value = image.copy()
    if not isinstance(value, Image.Image):
        raise InvalidArgument("Generation image must contain decoded pixels or image bytes")
    MediaValidator().validate("image", value)
    output = io.BytesIO()
    value.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()


def image_url_bytes(url: str) -> bytes:
    if not isinstance(url, str) or not url.startswith((
        "data:image/jpeg;base64,", "data:image/png;base64,", "data:image/webp;base64,"
    )):
        raise InvalidArgument("Generation images must be inline JPEG/PNG/WebP data URLs")
    if len(url) > 32_000_000:
        raise ResourceExhausted("Generation image exceeds size limit")
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
    except (ValueError, TypeError) as exc:
        raise InvalidArgument("Generation image data URL is invalid") from exc
    MediaValidator().validate("image", data)
    return data


@dataclass
class GenerationEvidence:
    context: str
    image_urls: list[str]


def build_generation_evidence(query, candidates, context: str, visual_loader,
                              *, max_images=16) -> GenerationEvidence:
    urls, markers = [], []
    total_chars = 0

    def attach(value, marker):
        nonlocal total_chars
        if len(urls) >= max_images:
            raise ResourceExhausted("Generation image count exceeds limit")
        url = image_data_url(value)
        total_chars += len(url)
        if total_chars > 32_000_000:
            raise ResourceExhausted("Generation image payload exceeds size limit")
        urls.append(url)
        markers.append(f"[attached image {len(urls)}: {marker}]")

    if isinstance(query, QueryInput):
        if query.parts:
            for index, part in enumerate(query.parts, 1):
                if part.kind == "image":
                    attach(part.value, f"user query part {index}")
        elif query.kind == "image":
            attach(query.value, "user query image")
    elif isinstance(query, Image.Image):
        attach(query, "user query image")

    seen = set()
    for candidate in candidates:
        if candidate.modality not in {"image", "pdf_page", "video_segment"}:
            continue
        key = (candidate.source, candidate.modality, candidate.metadata.get("page"),
               candidate.metadata.get("start_seconds"), candidate.metadata.get("end_seconds"))
        if key in seen:
            continue
        seen.add(key)
        if visual_loader is None:
            raise InvalidArgument("Visual generation requires a candidate image loader")
        attach(visual_loader.load(candidate),
               f"candidate id={candidate.id} source={candidate.source} modality={candidate.modality}"
               f" page={candidate.metadata.get('page')}")
    if markers:
        context += "\n\nVisual evidence (images follow in this order):\n" + "\n".join(markers)
    return GenerationEvidence(context, urls)
