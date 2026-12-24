"""Runtime configuration validation tests."""

import pytest
from pydantic import ValidationError

from config.settings import Settings


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("grpc_port", 0),
        ("embedding_max_concurrency", 0),
        ("embedding_max_batch_size", 0),
        ("embedding_batch_wait_ms", -1),
        ("embedding_queue_size", 0),
        ("grpc_max_message_bytes", 1024),
        ("ingestion_rpc_batch_size", 0),
        ("ingestion_stale_after_seconds", 0),
        ("ingestion_recovery_interval_seconds", 0),
        ("ingestion_job_heartbeat_seconds", 0),
        ("ingestion_heartbeat_seconds", 0),
        ("max_upload_bytes", 1023),
        ("generation_timeout_seconds", 0),
        ("reranker_timeout_seconds", 0),
        ("reranker_max_concurrency", 0),
        ("reranker_batch_size", 0),
        ("reranker_max_candidates", 0),
        ("reranker_max_image_edge", 55),
    ],
)
def test_settings_reject_invalid_service_limits(name, value):
    with pytest.raises(ValidationError):
        Settings(**{name: value})


def test_settings_accept_documented_service_limits():
    settings = Settings(
        grpc_port=50051,
        embedding_max_concurrency=2,
        embedding_max_batch_size=16,
        embedding_batch_wait_ms=5,
        embedding_queue_size=128,
        grpc_max_message_bytes=32 * 1024 * 1024,
        ingestion_rpc_batch_size=8,
        max_upload_bytes=256 * 1024 * 1024,
        generation_timeout_seconds=30,
    )

    assert settings.grpc_max_message_bytes == 33_554_432
    assert settings.max_upload_bytes == 268_435_456


def test_settings_use_text_mvp_defaults():
    settings = Settings(_env_file=None)

    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.object_store_backend == "filesystem"


def test_settings_accept_postgres_object_store():
    settings = Settings(object_store_backend="postgres")

    assert settings.object_store_backend == "postgres"


def test_settings_reject_job_heartbeat_at_stale_threshold():
    with pytest.raises(ValidationError, match="heartbeat_seconds"):
        Settings(
            ingestion_job_heartbeat_seconds=60,
            ingestion_stale_after_seconds=60,
        )


def test_settings_accept_remote_milvus_and_reranker_options():
    settings = Settings(
        vector_store_uri="http://milvus:19530",
        vector_store_token="user:password",
        vector_store_secure=True,
        reranker_enabled=True,
        reranker_max_candidates=10,
    )

    assert settings.vector_store_uri == "http://milvus:19530"
    assert settings.vector_store_token == "user:password"
    assert settings.vector_store_secure is True
    assert settings.reranker_enabled is True
    assert settings.reranker_max_candidates == 10


@pytest.mark.parametrize("value", ["", "   ", "\n"])
def test_settings_treat_blank_multihop_thresholds_as_unset(value):
    settings = Settings(
        multihop_saturation_threshold=value,
        multihop_drift_threshold=value,
    )

    assert settings.multihop_saturation_threshold is None
    assert settings.multihop_drift_threshold is None


def test_settings_accept_numeric_multihop_thresholds():
    settings = Settings(
        multihop_saturation_threshold="0.85",
        multihop_drift_threshold=0.6,
    )

    assert settings.multihop_saturation_threshold == 0.85
    assert settings.multihop_drift_threshold == 0.6
