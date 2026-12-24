"""Lightweight audio segmentation processor."""
from pathlib import Path
from .base import BaseProcessor, ProcessedChunk


class AudioProcessor(BaseProcessor):
    def __init__(self, segment_seconds: float = 10.0, overlap_seconds: float = 2.0, sample_rate: int = 16000, max_duration_seconds: float = 600.0):
        if segment_seconds <= overlap_seconds or overlap_seconds < 0:
            raise ValueError("segment_seconds must exceed overlap_seconds")
        self.segment_seconds, self.overlap_seconds, self.sample_rate = segment_seconds, overlap_seconds, sample_rate
        self.max_duration_seconds = max_duration_seconds

    def process(self, file_path: str) -> list[ProcessedChunk]:
        try:
            import librosa
            audio, _ = librosa.load(file_path, sr=self.sample_rate, mono=True)
            if len(audio) / self.sample_rate > self.max_duration_seconds:
                raise ValueError("audio duration exceeds configured limit")
        except Exception as exc:
            raise ValueError(f"Unable to decode audio: {Path(file_path).name}") from exc
        step = self.segment_seconds - self.overlap_seconds
        chunks = []
        for index, start in enumerate(range(0, max(1, len(audio)), max(1, int(step * self.sample_rate)))):
            end = min(len(audio), int((start / self.sample_rate + self.segment_seconds) * self.sample_rate))
            if start >= len(audio):
                break
            chunks.append(ProcessedChunk(audio[start:end], "audio_segment", {
                "source": file_path, "segment_index": index,
                "start_seconds": start / self.sample_rate, "end_seconds": end / self.sample_rate,
                "sample_rate": self.sample_rate,
            }, start_seconds=start / self.sample_rate, end_seconds=end / self.sample_rate,
            segment_id=f"{index:08d}"))
        return chunks
