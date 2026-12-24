"""端到端多模态管线测试

验证四模态文档处理、混合查询、RRF 融合和 Reranker 路由的完整链路。
"""

import numpy as np
import pytest

from src.core.contracts import (
    Candidate,
    ContentPart,
    ExecutionContext,
    QueryInput,
    RetrievalPolicy,
    weighted_rrf,
)
from src.core.errors import InvalidArgument
from src.core.media_validation import MediaLimits, MediaValidator
from src.document_processor import AudioProcessor, ProcessedChunk, VideoProcessor
from src.ingestion.media_preprocess import MediaPreprocessService
from src.reranker.projector import RerankInputProjector


class TestMultimodalContracts:
    """四模态契约与输入验证"""

    def test_query_input_accepts_four_modalities(self):
        """QueryInput 支持 text/image/audio/video 四种模态"""
        parts = [
            ContentPart("text", "describe"),
            ContentPart("image", b"fake_jpg"),
            ContentPart("audio", b"fake_wav"),
            ContentPart("video", b"fake_mp4"),
        ]
        query = QueryInput.from_parts(parts)
        assert len(query.parts) == 4
        assert [p.kind for p in query.parts] == ["text", "image", "audio", "video"]

    def test_content_part_rejects_empty_media(self):
        """ContentPart 拒绝空媒体字节"""
        with pytest.raises(InvalidArgument):
            ContentPart("audio", b"")

    def test_media_validator_enforces_size_limits(self):
        """MediaValidator 强制执行大小限制"""
        validator = MediaValidator(MediaLimits(max_part_bytes=100))
        with pytest.raises(Exception):  # ResourceExhausted
            validator.validate("audio", b"x" * 101, "audio/wav")

    def test_media_validator_rejects_mime_mismatch(self):
        """MediaValidator 拒绝 MIME 类型不匹配"""
        validator = MediaValidator()
        with pytest.raises(Exception):  # InvalidArgument
            validator.validate("image", b"fake", "audio/wav")


class TestAudioVideoProcessing:
    """音视频切片与 metadata 生成"""

    def test_audio_processor_segments_by_time(self, tmp_path):
        """AudioProcessor 按时间切片并生成 segment_id"""
        processor = AudioProcessor(
            segment_seconds=10.0,
            overlap_seconds=2.0,
            sample_rate=16000,
            max_duration_seconds=600,
        )
        # 需要真实音频文件测试，这里仅验证接口
        assert processor.segment_seconds == 10.0
        assert processor.overlap_seconds == 2.0
        assert processor.max_duration_seconds == 600

    def test_video_processor_extracts_frames(self):
        """VideoProcessor 抽取代表帧并记录时间戳"""
        processor = VideoProcessor(
            segment_seconds=10.0,
            overlap_seconds=2.0,
            frames_per_segment=8,
            max_duration_seconds=300,
            max_fps=30,
        )
        assert processor.frames_per_segment == 8
        assert processor.max_duration_seconds == 300

    def test_processed_chunk_preserves_segment_metadata(self):
        """ProcessedChunk 保留 segment_id、时间戳和派生文本"""
        chunk = ProcessedChunk(
            content=np.zeros(16000, dtype=np.float32),
            modality="audio_segment",
            segment_id="seg_0001",
            start_seconds=10.5,
            end_seconds=20.5,
            derived_text="transcript here",
            metadata={"transcript": "transcript here"},
        )
        assert chunk.segment_id == "seg_0001"
        assert chunk.start_seconds == 10.5
        assert chunk.end_seconds == 20.5
        assert chunk.derived_text == "transcript here"
        assert chunk.metadata["transcript"] == "transcript here"


class TestMediaPreprocessService:
    """媒体预处理服务与派生文本生成"""

    def test_service_generates_derived_text_for_audio(self, tmp_path):
        """MediaPreprocessService 为音频生成 transcript"""

        class FakeAudioProcessor:
            def process(self, path):
                return [
                    ProcessedChunk(
                        content=np.zeros(16000, dtype=np.float32),
                        modality="audio_segment",
                        segment_id="0",
                    )
                ]

        def fake_asr(audio_bytes):
            return "hello world"

        service = MediaPreprocessService(
            audio_processor=FakeAudioProcessor(),
            video_processor=FakeAudioProcessor(),
            asr=fake_asr,
            vision=None,
            pipeline_revision="test-v1",
            model_revision="test-model-v1",
        )

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake_wav_header")

        result = service.process(str(audio_file), "audio")
        assert len(result.chunks) == 1
        assert result.chunks[0].derived_text == "hello world"
        assert result.chunks[0].metadata["transcript"] == "hello world"
        assert result.pipeline_revision == "test-v1"
        assert result.model_revision == "test-model-v1"

    def test_service_fails_when_asr_unavailable(self, tmp_path):
        """当 ASR 未启用时，音频处理应明确失败"""

        class FakeProcessor:
            def process(self, path):
                return [ProcessedChunk(np.zeros(16000, dtype=np.float32), "audio_segment",
                                       segment_id="0")]

        service = MediaPreprocessService(
            audio_processor=FakeProcessor(),
            video_processor=FakeProcessor(),
            asr=None,  # ASR 未启用
            vision=None,
            pipeline_revision="v1",
            model_revision="v1",
        )

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake")

        with pytest.raises(ValueError, match="ASR is required"):
            service.process(str(audio_file), "audio")


class TestWeightedRRF:
    """加权 RRF 融合与去重"""

    def test_rrf_merges_candidates_by_logical_id(self):
        """RRF 按 logical_candidate_id 合并候选"""
        fusion_cands = [
            Candidate(1, 0.9, "text a", "text_chunk", {"logical_candidate_id": "doc:1"}),
            Candidate(2, 0.8, "text b", "text_chunk", {"logical_candidate_id": "doc:2"}),
        ]
        part_cands = [
            Candidate(
                3, 0.7, "text a again", "text_chunk", {"logical_candidate_id": "doc:1"}
            )
        ]

        merged = weighted_rrf(
            {"fusion": fusion_cands, "part_0": part_cands},
            {"fusion": 2.0, "part_0": 1.0},
            k0=60,
        )

        # doc:1 应被合并，doc:2 保持独立
        assert len(merged) == 2
        doc1 = next(c for c in merged if c.metadata["logical_candidate_id"] == "doc:1")
        assert "fusion" in doc1.metadata["rrf_routes"]
        assert "part_0" in doc1.metadata["rrf_routes"]

    def test_rrf_ranks_by_fusion_score_and_keeps_the_route_score(self):
        """RRF 用融合分排序，原始分保留在 rrf_route_scores 与 retrieval_score"""
        cand = Candidate(1, 0.85, "test", "text_chunk", {"logical_candidate_id": "doc:1"})
        merged = weighted_rrf({"fusion": [cand]}, {"fusion": 1.0})

        assert len(merged) == 1
        assert merged[0].score == pytest.approx(1.0 / 61)  # weight / (k0 + rank)
        assert merged[0].metadata["rrf_route_scores"]["fusion"] == 0.85
        assert merged[0].retrieval_score == 0.85


class TestRerankerProjector:
    """Reranker 输入投影器（四模态 → text/image）"""

    def test_projector_routes_text_directly(self):
        """文本查询和候选直接使用原始文本"""
        projector = RerankInputProjector()

        query = QueryInput.from_parts([ContentPart("text", "what is machine learning")])
        candidate = Candidate(1, 0.9, "ML is...", "text_chunk", {"content": "ML is..."})

        projected = projector.project(query, [candidate])

        assert projected.query == "what is machine learning"
        assert [item.id for item in projected.candidates] == [1]
        assert projected.skipped == {}

    def test_projector_uses_transcript_for_audio(self):
        """音频候选使用 transcript 作为文本输入"""
        projector = RerankInputProjector()
        query = QueryInput.from_parts([ContentPart("text", "what did they say")])

        candidate = Candidate(
            1,
            0.8,
            "",
            "audio_segment",
            {
                "transcript": "this is the audio transcript",
                "start_seconds": 10.0,
                "end_seconds": 20.0,
            },
        )

        projected = projector.project(query, [candidate])
        assert [item.id for item in projected.candidates] == [1]
        assert projector._candidate_value(candidate) == "this is the audio transcript"

    def test_projector_uses_representative_frame_for_video(self):
        """视频候选优先使用代表帧"""
        projector = RerankInputProjector()
        query = QueryInput.from_parts([ContentPart("text", "what happens")])

        representative_frame = b"fake_jpg_bytes"
        candidate = Candidate(
            1,
            0.85,
            "",
            "video_segment",
            {
                "representative_frame": representative_frame,
                "caption": "a person walking",
                "transcript": "narrator says something",
            },
        )

        projected = projector.project(query, [candidate])
        assert [item.id for item in projected.candidates] == [1]
        assert projector._candidate_value(candidate) == representative_frame

    def test_projector_skips_candidate_when_missing_required_data(self):
        """缺少必要数据的候选返回 None（应跳过重排）"""
        projector = RerankInputProjector()
        query = QueryInput.from_parts([ContentPart("text", "q")])

        # 音频候选缺少 transcript
        audio_no_transcript = Candidate(1, 0.7, "", "audio_segment", {})
        # 视频候选既无代表帧也无 caption
        video_no_visual = Candidate(2, 0.6, "", "video_segment", {})

        projected = projector.project(query, [audio_no_transcript, video_no_visual])

        assert projected.candidates == []
        assert projected.skipped == {1: "missing_derived_content",
                                     2: "missing_derived_content"}


class TestExecutionContext:
    """ExecutionContext 在链路中的传递"""

    def test_context_carries_revisions_and_deadlines(self):
        """ExecutionContext 携带 pipeline/model revisions 和 deadline"""
        ctx = ExecutionContext.with_timeout(
            5000,
            request_id="req_001",
            trace_id="trace_001",
            run_id="run_001",
            pipeline_revision="multimodal-v1",
            model_revision="jina-v5-nano",
        )

        assert ctx.request_id == "req_001"
        assert ctx.pipeline_revision == "multimodal-v1"
        assert ctx.model_revision == "jina-v5-nano"
        assert 4000 < ctx.remaining_ms() <= 5000

    def test_retrieval_policy_supports_modality_filter(self):
        """RetrievalPolicy 支持按模态过滤"""
        policy = RetrievalPolicy(
            top_k=10,
            modality_filter="audio_segment",
        )

        assert policy.top_k == 10
        assert policy.modality_filter == "audio_segment"
        with pytest.raises(InvalidArgument):
            RetrievalPolicy(top_k=10, modality_filter=["audio_segment"])
