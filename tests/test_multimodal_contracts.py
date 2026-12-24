import numpy as np
import pytest

from src.core.contracts import Candidate, ContentPart, QueryInput, weighted_rrf
from src.core.errors import InvalidArgument, ResourceExhausted
from src.core.media_validation import MediaLimits, MediaValidator
from src.document_processor.base import ProcessedChunk
from src.ingestion.media_preprocess import MediaPreprocessService


def test_query_input_supports_ordered_parts():
    query = QueryInput.from_parts([ContentPart("text", "describe"), ContentPart("audio", b"wav")])
    assert [part.kind for part in query.parts] == ["text", "audio"]


def test_weighted_rrf_merges_logical_candidates():
    first = Candidate(1, 0.5, "a", "audio_segment", {"logical_candidate_id": "doc:0"})
    second = Candidate(2, 0.4, "b", "text_chunk", {"logical_candidate_id": "doc:1"})
    duplicate = Candidate(3, 0.3, "c", "video_segment", {"logical_candidate_id": "doc:0"})
    merged = weighted_rrf({"fusion": [first, second], "part_0": [duplicate]}, {"fusion": 2})
    assert len(merged) == 2
    assert merged[0].metadata["rrf_routes"] == ["fusion", "part_0"]


def test_processed_chunk_keeps_segment_metadata():
    chunk = ProcessedChunk(np.zeros(4), "audio_segment", segment_id="00000000", start_seconds=0, end_seconds=1)
    assert chunk.segment_id == "00000000"
    assert chunk.end_seconds == 1


def test_media_validator_rejects_mismatched_mime_and_size():
    validator = MediaValidator(MediaLimits(max_part_bytes=2))
    with pytest.raises(ResourceExhausted):
        validator.validate("audio", b"123", "audio/wav")
    with pytest.raises(InvalidArgument):
        validator.validate("image", b"x", "audio/wav")


def test_media_validator_rejects_empty_payload():
    with pytest.raises(InvalidArgument):
        MediaValidator().validate("audio", b"", "audio/wav")


def test_media_preprocess_persists_transcript_and_versions(tmp_path):
    class Audio:
        def process(self, _path):
            return [ProcessedChunk(np.zeros(4), "audio_segment", segment_id="0")]

    service = MediaPreprocessService(
        audio_processor=Audio(),
        video_processor=Audio(),
        asr=lambda _audio: "hello",
        pipeline_revision="pipe-v1",
        model_revision="model-v1",
    )
    result = service.process(str(tmp_path / "sample.wav"), "audio")
    chunk = result.chunks[0]
    assert chunk.derived_text == "hello"
    assert chunk.metadata["transcript"] == "hello"
    assert result.pipeline_revision == "pipe-v1"
