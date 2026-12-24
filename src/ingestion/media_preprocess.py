"""Media preprocessing service boundary shared by local and remote workers."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.document_processor import (
    AudioProcessor,
    ImageProcessor,
    PDFProcessor,
    VideoProcessor,
)


@dataclass(frozen=True)
class PreprocessedMedia:
    chunks: list[Any]
    pipeline_revision: str = ""
    model_revision: str = ""


class MediaPreprocessService:
    """Decode and segment audio/video; OCR/ASR adapters can be injected."""

    def __init__(self, *, audio_processor=None, video_processor=None,
                 image_processor=None, pdf_processor=None,
                 asr=None, vision=None, pipeline_revision="", model_revision=""):
        self.audio_processor = audio_processor or AudioProcessor()
        self.video_processor = video_processor or VideoProcessor()
        self.image_processor = image_processor or ImageProcessor()
        self.pdf_processor = pdf_processor or PDFProcessor()
        self.asr, self.vision = asr, vision
        self.pipeline_revision, self.model_revision = pipeline_revision, model_revision

    def process(self, file_path: str, modality: str | None = None) -> PreprocessedMedia:
        suffix = file_path.lower()
        if modality == "image" or suffix.endswith((".jpg", ".jpeg", ".png", ".webp")):
            processor = self.image_processor
        elif modality in {"pdf", "application"} or suffix.endswith(".pdf"):
            processor = self.pdf_processor
        elif modality == "video" or suffix.endswith((".mp4", ".mov", ".mkv", ".webm")):
            processor = self.video_processor
        else:
            processor = self.audio_processor
        chunks = processor.process(file_path)
        if not chunks and modality in {"audio", "video"}:
            raise ValueError(f"No decodable {modality} segments were produced")
        for chunk in chunks:
            if chunk.modality == "audio_segment":
                if self.asr is None:
                    raise ValueError("ASR is required to preprocess audio")
                chunk.derived_text = str(self.asr(chunk.content) or "").strip()
            if chunk.modality in {"video_segment", "image", "pdf_page"}:
                if self.vision is None:
                    raise ValueError("Vision caption/OCR is required to preprocess visual media")
                chunk.derived_text = str(
                    self.vision(chunk.representative_frame or chunk.content) or ""
                ).strip()
            if chunk.modality in {"audio_segment", "video_segment", "image", "pdf_page"} and not chunk.derived_text:
                raise ValueError(
                    f"Derived text is empty for {chunk.modality} segment {chunk.segment_id or ''}"
                )
            if chunk.derived_text:
                if chunk.modality == "audio_segment":
                    chunk.metadata["transcript"] = chunk.derived_text
                elif chunk.modality == "video_segment":
                    chunk.metadata["caption"] = chunk.derived_text
                else:
                    chunk.metadata["ocr"] = chunk.derived_text
            chunk.pipeline_revision = self.pipeline_revision
            chunk.model_revision = self.model_revision
        return PreprocessedMedia(chunks, self.pipeline_revision, self.model_revision)

    def is_ready(self) -> bool:
        # Readiness covers decoder availability. Adapter absence is handled
        # as an explicit preprocessing failure (and persisted job error), so
        # a CPU-only deployment can still serve the modalities it enables.
        return self.audio_processor is not None and self.video_processor is not None


class WhisperASR:
    """Lazy Whisper ASR adapter; model loading occurs only when instantiated."""

    def __init__(
        self,
        model_name: str = "openai/whisper-small",
        device: str = "cpu",
        *,
        expected_revision: str = "",
        expected_model_id: str = "openai/whisper-small",
    ):
        from transformers import pipeline
        _validate_model_marker(model_name, expected_model_id, expected_revision)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.pipe = pipeline("automatic-speech-recognition", model=model_name,
                             device=0 if device.startswith("cuda") else -1,
                             model_kwargs={"local_files_only": True})

    def __call__(self, audio: Any) -> str:
        result = self.pipe(audio, generate_kwargs={"language": "en"})
        return str(result.get("text", "")).strip() if isinstance(result, dict) else str(result)


class SmolVLMVision:
    """Lazy vision-language adapter with an injectable callable interface."""

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
        device: str = "cpu",
        *,
        expected_revision: str = "",
        expected_model_id: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
    ):
        from transformers import AutoModelForVision2Seq, AutoProcessor
        _validate_model_marker(model_name, expected_model_id, expected_revision)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.processor = AutoProcessor.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name, local_files_only=True
        ).to(device)
        self.device = device

    def __call__(self, image: Any) -> str:
        # Idefics3 系处理器（SmolVLM）会校验文本里的 image token 数量与传入图片数相等，
        # 缺了这个前缀会直接抛 INVALID_ARGUMENT：images in the text [0] != images [1]。
        # 这个 token 由处理器自己定义，所以从处理器上取而不是硬编码字面量。
        image_token = getattr(getattr(self.processor, "image_token", None), "content", "<image>")
        inputs = self.processor(
            images=image, text=f"{image_token}Describe this image.", return_tensors="pt"
        ).to(self.device)
        # 128 token 对整页 PDF 文字常常不够，模型还在描版式就被截断。
        output = self.model.generate(**inputs, max_new_tokens=256)
        # 只解码新生成的部分：整段解码会把输入 prompt（"Describe this image."）一起带出来，
        # 而这段文本是 derived_text，要进 metadata["ocr"] 和 embedding，不能被 prompt 污染。
        generated = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


def _validate_model_marker(
    model_name: str, expected_model_id: str, expected_revision: str
) -> None:
    """Require a matching immutable marker for local model paths."""
    model_path = Path(model_name).expanduser()
    if not model_path.is_dir():
        return
    marker = model_path / ".ragbench-model-revision"
    try:
        model_id, revision = marker.read_text(encoding="utf-8").splitlines()[:2]
    except (OSError, ValueError) as exc:
        raise ValueError(f"Media model revision marker is missing or invalid: {model_path}") from exc
    if model_id != expected_model_id:
        raise ValueError(
            f"Media model marker ID mismatch: expected {expected_model_id}, found {model_id}"
        )
    if expected_revision and revision != expected_revision:
        raise ValueError(
            f"Media model revision mismatch for {expected_model_id}: "
            f"expected {expected_revision}, found {revision}"
        )
