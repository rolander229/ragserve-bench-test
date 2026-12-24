from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global configuration for RAGBench.
    
    All settings can be overridden via environment variables with RAG_ prefix.
    Example: RAG_MODEL_PATH=/models/jina-embeddings-v5-omni-nano-retrieval
    """

    # Model
    embedding_model: str = Field(
        default="jinaai/jina-embeddings-v5-omni-nano-retrieval",
        min_length=1,
        max_length=256,
    )
    model_path: str = "/models/jina-embeddings-v5-omni-nano-retrieval"
    model_revision: str = ""
    pipeline_revision: str = "ragbench-single-round-v1"
    embedding_dim: int = Field(default=768, gt=0, le=65536)
    device: str = "auto"  # "cpu", "cuda", "auto"

    # Milvus
    vector_store_uri: str = "/data/milvus/ragbench.db"
    collection_name: str = Field(
        default="multimodal_docs_v2", min_length=1, max_length=255
    )
    vector_store_token: str | None = None
    vector_store_db_name: str | None = None
    vector_store_secure: bool = False
    vector_store_timeout_seconds: float = Field(default=10.0, gt=0, le=300)

    # Document Processing
    text_chunk_size: int = Field(default=512, gt=0, le=1_000_000)
    text_chunk_overlap: int = Field(default=128, ge=0, le=999_999)
    pdf_dpi: int = Field(default=200, gt=0, le=1200)  # PDF page rendering resolution
    media_segment_seconds: float = Field(default=10.0, gt=0, le=3600)
    media_overlap_seconds: float = Field(default=2.0, ge=0, le=3599)
    media_frames_per_segment: int = Field(default=8, ge=1, le=64)
    media_sample_rate: int = Field(default=16000, ge=8000, le=192000)
    media_max_part_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    media_max_image_pixels: int = Field(default=16_777_216, ge=1)
    media_max_image_edge: int = Field(default=8192, ge=1)
    media_max_audio_seconds: int = Field(default=600, ge=1)
    media_max_video_seconds: int = Field(default=300, ge=1)
    media_max_video_fps: int = Field(default=30, ge=1)
    media_asr_model: str = "openai/whisper-small"
    media_asr_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d"
    media_vision_model: str = "HuggingFaceTB/SmolVLM-500M-Instruct"
    media_vision_revision: str = "a7da5b986cb59b408707209984f360a5f4ad7e47"
    media_enable_asr: bool = False
    media_enable_vision: bool = False
    media_preprocess_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    media_preprocess_retries: int = Field(default=2, ge=0, le=5)
    media_preprocess_max_concurrency: int = Field(default=1, ge=1, le=64)
    rrf_k0: int = Field(default=60, ge=1)
    rrf_fusion_weight: float = Field(default=2.0, ge=0)

    # Multi-hop stop thresholds (L2).  The reranker returns raw compute_score
    # values, not probabilities, so these stay unset until calibrated against
    # real runs; unset disables the corresponding L2 rule.
    multihop_saturation_threshold: float | None = None
    multihop_drift_threshold: float | None = None

    @field_validator(
        "multihop_saturation_threshold", "multihop_drift_threshold", mode="before"
    )
    @classmethod
    def _blank_threshold_means_unset(cls, value: object) -> object:
        """Treat an empty env var as "not configured" rather than a parse error.

        Helm renders ``KEY: ""`` whenever an operator leaves the value blank,
        and a bare float parse of ``""`` aborts gateway startup.  Empty and
        whitespace-only values therefore mean the same as an unset variable.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # Serving
    host: str = "0.0.0.0"
    port: int = 8000
    top_k: int = Field(default=10, ge=1, le=100)
    max_query_chars: int = Field(default=32_000, ge=1, le=1_000_000)

    # Generation (OpenAI-compatible HTTP backend)
    generation_base_url: str | None = None
    generation_api_key: str | None = None
    generation_model: str = "default"
    generation_timeout_seconds: float = Field(default=30.0, gt=0, le=600)
    generation_enable_vision: bool = False
    generation_max_tokens: int = Field(default=2048, ge=1)
    generation_extra_body: dict = Field(default_factory=dict)
    generation_active_probe: bool = False
    generation_probe_timeout_seconds: float = Field(default=2.0, gt=0, le=60)

    # Deployment topology
    deployment_mode: Literal["local", "remote"] = "local"
    # 拆分后的 embedding 副本拓扑。``embedding_grpc_target`` 仍是总入口，也是
    # 所有未单独指定的模态的回退目标；每个模态可以指向自己的 Pod。
    # 留空 = 回退到 embedding_grpc_target，也就是拆分前的行为。
    embedding_grpc_target: str = "embedding:50051"
    embedding_text_grpc_target: str = ""
    embedding_image_grpc_target: str = ""
    embedding_audio_grpc_target: str = ""
    embedding_video_grpc_target: str = ""
    embedding_composite_grpc_target: str = ""
    # 本进程作为 embedding 副本时只接受哪种模态（all = 不限制）。
    embedding_modality: Literal[
        "all", "text", "image", "audio", "video", "composite"
    ] = "all"
    retrieval_grpc_target: str = "retrieval:50052"
    media_preprocess_grpc_target: str = ""
    generation_grpc_target: str = "generation:50053"
    reranker_grpc_target: str = "reranker:50054"
    reranker_enabled: bool = False
    reranker_timeout_seconds: float = Field(default=15.0, gt=0, le=600)
    reranker_model_path: str = "/models/jina-reranker-m0"
    reranker_model_revision: str = "94bfe0aeb2d4dd7978362699cddd5893d4e0adc8"
    reranker_max_concurrency: int = Field(default=1, ge=1)
    reranker_batch_size: int = Field(default=1, ge=1)
    reranker_max_candidates: int = Field(default=50, ge=1, le=100)
    image_text_retrieval_enabled: bool = False
    reranker_dual_view: bool = False
    reranker_retrieval_rank_weight: float = Field(default=1.0, ge=0, le=10)
    context_max_chars: int = Field(default=12_000, ge=0, le=1_000_000)
    reranker_max_image_edge: int = Field(default=1280, ge=56, le=4096)
    reranker_text_max_length: int = Field(default=1024, ge=128, le=10240)
    reranker_image_max_length: int = Field(default=2048, ge=128, le=10240)
    grpc_host: str = "0.0.0.0"
    grpc_port: int = Field(default=50051, ge=1, le=65535)
    fake_services: bool = False
    embedding_max_concurrency: int = Field(default=2, ge=1)
    embedding_query_concurrency: int = Field(default=1, ge=1)
    embedding_document_concurrency: int | None = Field(default=None, ge=1)
    embedding_max_batch_size: int = Field(default=16, ge=1)
    embedding_batch_wait_ms: int = Field(default=5, ge=0, le=1000)
    embedding_queue_size: int = Field(default=128, ge=1)
    grpc_max_message_bytes: int = Field(
        default=32 * 1024 * 1024,
        ge=1024 * 1024,
        le=256 * 1024 * 1024,
    )
    ingestion_rpc_batch_size: int = Field(default=8, ge=1)
    ingestion_stale_after_seconds: int = Field(default=600, ge=30)
    # 单个 ingestion 作业的 ExecutionContext 截止时间。它同时封顶了媒体预处理的单次
    # gRPC 调用（remote_worker 取 min(media_preprocess_timeout_seconds, 剩余时间)），
    # 所以一份几十页的 PDF 会因为这里太小而中途 deadline_exceeded。
    ingestion_job_timeout_seconds: float = Field(default=120.0, gt=0, le=3600)
    ingestion_recovery_interval_seconds: float = Field(
        default=30.0, gt=0, le=300
    )
    ingestion_job_heartbeat_seconds: float = Field(
        default=30.0, gt=0, le=300
    )
    ingestion_heartbeat_path: str = "/tmp/ragbench-ingestion-heartbeat"
    ingestion_heartbeat_seconds: float = Field(default=5.0, gt=0, le=60)
    max_upload_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        le=4 * 1024 * 1024 * 1024,
    )

    # Ingestion
    batch_size: int = Field(default=16, ge=1, le=1000)
    document_root: str = "/data/documents"
    object_store_root: str = "/data/objects"
    metadata_db_path: str = "/data/metadata/ragbench.db"
    metadata_backend: Literal["sqlite", "postgres"] = "sqlite"
    postgres_dsn: str | None = None
    object_store_backend: Literal[
        "filesystem", "postgres", "minio"
    ] = "filesystem"
    minio_endpoint: str = "minio:9000"
    minio_access_key: str | None = None
    minio_secret_key: str | None = None
    minio_bucket: str = "ragbench"
    minio_secure: bool = False

    @model_validator(mode="after")
    def validate_ingestion_lease(self):
        if (
            self.ingestion_job_heartbeat_seconds
            >= self.ingestion_stale_after_seconds
        ):
            raise ValueError(
                "ingestion_job_heartbeat_seconds must be less than "
                "ingestion_stale_after_seconds"
            )
        return self

    @model_validator(mode="after")
    def validate_chunking(self):
        if self.text_chunk_overlap >= self.text_chunk_size:
            raise ValueError(
                "text_chunk_overlap must be less than text_chunk_size"
            )
        return self

    @model_validator(mode="after")
    def validate_media_segments(self):
        if self.media_overlap_seconds >= self.media_segment_seconds:
            raise ValueError("media_overlap_seconds must be less than media_segment_seconds")
        return self

    def embedding_targets(self) -> dict[str, str]:
        """Resolve the embedding gRPC target for each modality.

        每个模态没单独配就回退到 ``embedding_grpc_target``，所以拆分前只有总入口
        的部署继续照旧工作；拆分后只要把某几个模态指到各自的副本上。
        """
        configured = {
            "text": self.embedding_text_grpc_target,
            "image": self.embedding_image_grpc_target,
            "audio": self.embedding_audio_grpc_target,
            "video": self.embedding_video_grpc_target,
            "composite": self.embedding_composite_grpc_target,
        }
        return {
            modality: (target or "").strip() or self.embedding_grpc_target
            for modality, target in configured.items()
        }

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_")
