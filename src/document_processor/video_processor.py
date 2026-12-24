"""Video segmentation and frame extraction processor."""
from pathlib import Path
from .base import BaseProcessor, ProcessedChunk


class VideoProcessor(BaseProcessor):
    def __init__(self, segment_seconds: float = 10.0, overlap_seconds: float = 2.0, frames_per_segment: int = 8, max_duration_seconds: float = 300.0, max_fps: float = 30.0):
        if segment_seconds <= overlap_seconds or frames_per_segment < 1:
            raise ValueError("invalid video segmentation settings")
        self.segment_seconds, self.overlap_seconds, self.frames_per_segment = segment_seconds, overlap_seconds, frames_per_segment
        self.max_duration_seconds = max_duration_seconds
        self.max_fps = max_fps

    def process(self, file_path: str) -> list[ProcessedChunk]:
        container = None
        try:
            import av
            container = av.open(file_path)
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 30)
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            if duration > self.max_duration_seconds or fps > self.max_fps:
                raise ValueError("video duration or frame rate exceeds configured limit")
            all_frames = []
            for index, frame in enumerate(container.decode(video=0)):
                timestamp = getattr(frame, "time", None)
                if timestamp is None:
                    pts = getattr(frame, "pts", None)
                    time_base = getattr(stream, "time_base", None)
                    if pts is not None and time_base is not None:
                        timestamp = float(pts * time_base)
                    else:
                        timestamp = index / max(fps, 1.0)
                all_frames.append((float(timestamp), frame.to_image().convert("RGB")))
            if all_frames:
                # ``frame.time`` points to the frame start; account for one
                # frame interval so a clip ending exactly at t=10s is not
                # truncated to 9.97s.
                duration = max(duration, all_frames[-1][0] + 1.0 / max(fps, 1.0))
            if duration > self.max_duration_seconds:
                raise ValueError("video duration exceeds configured limit")
            chunks = []
            step = self.segment_seconds - self.overlap_seconds
            index, start = 0, 0.0
            while start < duration or (index == 0 and duration == 0):
                end = min(duration, start + self.segment_seconds) if duration else self.segment_seconds
                available = [(timestamp, image) for timestamp, image in all_frames if start <= timestamp <= end]
                if len(available) <= self.frames_per_segment:
                    frames = [image for _, image in available]
                else:
                    # Use temporal coverage rather than the first decoded
                    # frames, which otherwise biases every segment toward its
                    # beginning and loses events near its end.
                    indexes = (
                        [len(available) // 2]
                        if self.frames_per_segment == 1
                        else [round(value) for value in (
                            position * (len(available) - 1) / (self.frames_per_segment - 1)
                            for position in range(self.frames_per_segment)
                        )]
                    )
                    frames = [available[position][1] for position in indexes]
                chunks.append(ProcessedChunk(tuple(frames), "video_segment", {
                    "source": file_path, "segment_index": index, "start_seconds": start,
                    "end_seconds": end, "fps": fps, "frame_count": len(frames),
                }, start_seconds=start, end_seconds=end, segment_id=f"{index:08d}",
                representative_frame=frames[len(frames)//2] if frames else None))
                index += 1; start += step
                if duration == 0: break
            return chunks
        except Exception as exc:
            raise ValueError(f"Unable to decode video: {Path(file_path).name}") from exc
        finally:
            if container is not None:
                container.close()
