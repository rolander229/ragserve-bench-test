"""Tests for the FastAPI application."""

import io
import json
import httpx
from os import environ
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    ModelError,
    RequestCancelled,
    ResourceExhausted,
    StorageError,
)


@pytest.mark.parametrize("streaming", [False, True])
def test_gateway_sends_retrieved_image_to_visual_model(client, mock_services, tmp_path, monkeypatch, streaming):
    from src.serving import routes
    from src.serving.generation import OpenAICompatibleAdapter
    _, vectorstore, _ = mock_services
    picture = tmp_path / "evidence.png"
    Image.new("RGB", (12, 12), "red").save(picture)
    with picture.open("rb") as source:
        routes.object_store.put("evidence.png", source, picture.stat().st_size)
    vectorstore.search.return_value = [{"id": 1, "score": 0.9, "source": "evidence.png",
        "modality": "image", "metadata": {"caption": "A square"}}]
    payloads = []
    def handler(request):
        payloads.append(json.loads(request.content))
        if streaming:
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"red"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "red"}}]})
    monkeypatch.setattr(routes, "generation_enable_vision", True)
    monkeypatch.setattr(routes, "generation_adapter", OpenAICompatibleAdapter(
        "http://vision.test", "vision", transport=httpx.MockTransport(handler)))
    path = "/api/v1/queries/stream" if streaming else "/api/v1/queries"
    response = client.post(path, json={"query": "What colour is the square?", "top_k": 1})
    assert response.status_code == 200
    assert "red" in response.text
    content = payloads[0]["messages"][0]["content"]
    assert "candidate id=1" in content[0]["text"]
    from src.core.generation_media import image_url_bytes
    pixels = Image.open(io.BytesIO(image_url_bytes(content[1]["image_url"]["url"])))
    assert pixels.getpixel((0, 0)) == (255, 0, 0)


@pytest.fixture
def mock_services():
    """Create mock services for testing."""
    mock_embedding = MagicMock()
    mock_embedding.encode_queries.return_value = np.random.randn(1, 768).astype(np.float32)

    mock_vectorstore = MagicMock()
    mock_vectorstore.get_collection_stats.return_value = {"row_count": 10}
    mock_vectorstore.search.return_value = [
        {
            "id": 1,
            "score": 0.95,
            "metadata": {"source": "test.txt", "type": "text_chunk"},
            "modality": "text_chunk",
            "source": "test.txt",
        }
    ]

    mock_pipeline = MagicMock()
    mock_pipeline.ingest_file.return_value = 5

    return mock_embedding, mock_vectorstore, mock_pipeline


@pytest.fixture
def client(mock_services, tmp_path):
    """Create a test client with mocked services."""
    mock_embedding, mock_vectorstore, mock_pipeline = mock_services

    environment = {
        **environ,
        "RAG_DOCUMENT_ROOT": str(tmp_path / "documents"),
        "RAG_OBJECT_STORE_ROOT": str(tmp_path / "objects"),
        "RAG_METADATA_DB_PATH": str(tmp_path / "metadata" / "ragbench.db"),
    }
    with patch.dict(environ, environment, clear=True), \
         patch("src.serving.app.EmbeddingService") as mock_emb_cls, \
         patch("src.serving.app.MilvusVectorStore") as mock_vs_cls, \
         patch("src.serving.app.IngestPipeline") as mock_pipe_cls:
        
        mock_emb_cls.return_value = mock_embedding
        mock_vs_cls.return_value = mock_vectorstore
        mock_pipe_cls.return_value = mock_pipeline
        
        from src.serving import routes
        from src.serving.app import app
        from src.serving.generation import DisabledGenerationAdapter

        with TestClient(app) as c:
            routes.generation_adapter = DisabledGenerationAdapter()
            yield c


class TestHealthEndpoint:
    """Tests for /api/v1/health."""

    def test_health_check(self, client):
        """Test health check returns 200."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_liveness_check(self, client):
        response = client.get("/api/v1/health/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}

    def test_readiness_check(self, client, mock_services):
        _, mock_vectorstore, _ = mock_services
        mock_vectorstore.is_ready.return_value = True
        response = client.get("/api/v1/health/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready"}

    def test_readiness_fails_when_vector_store_is_unavailable(
        self, client, mock_services
    ):
        _, mock_vectorstore, _ = mock_services
        mock_vectorstore.is_ready.return_value = False
        response = client.get("/api/v1/health/ready")
        assert response.status_code == 503

    def test_health_reports_generation_probe_failure(self, client):
        from src.serving import routes

        failing = MagicMock()
        failing.health_status = AsyncMock(
            side_effect=RuntimeError("generation probe failed")
        )
        with patch.object(routes, "generation_adapter", failing):
            response = client.get("/api/v1/health")

        assert response.status_code == 200
        assert response.json()["dependencies"]["generation"] == {
            "status": "unavailable",
            "code": "backend_unavailable",
            "message": "generation probe failed",
        }

    def test_remote_readiness_checks_persistence(self, client):
        from src.serving import routes

        repository = MagicMock()
        repository.is_ready.return_value = False
        objects = MagicMock()
        objects.is_ready.return_value = True
        with patch.object(routes, "deployment_mode", "remote"), patch.object(
            routes, "job_repository", repository
        ), patch.object(routes, "object_store", objects), patch(
            "src.serving.routes.check_target", AsyncMock()
        ) as check_target:
            response = client.get("/api/v1/health/ready")

        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "backend_unavailable"
        assert response.json()["detail"]["retryable"] is True
        check_target.assert_not_awaited()


class TestWebConsole:
    """Tests for the bundled web console."""

    def test_console_is_served(self, client):
        response = client.get("/ui")

        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "RAGBench" in response.text
        assert "/api/v1/query/text" in response.text

    def test_console_exposes_the_multihop_controls(self, client):
        response = client.get("/ui")

        assert 'id="ragMaxRounds"' in response.text
        assert 'id="ragStopPolicy"' in response.text
        assert 'id="ragHopPanel"' in response.text
        assert "hop_trace" in response.text

    def test_root_redirects_to_console(self, client):
        response = client.get("/", follow_redirects=False)

        assert response.status_code == 307
        assert response.headers["location"] == "/ui"


class TestDocumentAndJobListings:
    """Tests for the document and job listing endpoints."""

    def test_lists_documents_newest_first(self, client):
        from src.serving import routes

        routes.job_repository.create_document("first.txt", "documents/1", "c1")
        routes.job_repository.create_document("second.txt", "documents/2", "c2")

        response = client.get("/api/v1/documents")

        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert [doc["filename"] for doc in body["documents"]] == [
            "second.txt",
            "first.txt",
        ]
        assert body["documents"][0]["created_at"] is not None

    def test_lists_documents_filtered_by_status(self, client):
        from src.serving import routes

        document = routes.job_repository.create_document(
            "first.txt", "documents/1", "c1"
        )
        routes.job_repository.update_document_status(document.id, "ready")

        response = client.get("/api/v1/documents", params={"status": "failed"})

        assert response.status_code == 200
        assert response.json() == {"documents": [], "total": 0}

    def test_lists_jobs_with_document_filename(self, client):
        from src.serving import routes

        document = routes.job_repository.create_document(
            "report.pdf", "documents/1", "c1"
        )
        job = routes.job_repository.create_job(document.id, "documents/1/report.pdf")

        response = client.get("/api/v1/jobs")

        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 1
        assert body["jobs"][0]["job_id"] == job.id
        assert body["jobs"][0]["document_filename"] == "report.pdf"
        assert body["jobs"][0]["stage"] == "preprocess"

    def test_lists_jobs_filtered_by_document(self, client):
        from src.serving import routes

        first = routes.job_repository.create_document("a.txt", "documents/1", "c1")
        second = routes.job_repository.create_document("b.txt", "documents/2", "c2")
        routes.job_repository.create_job(first.id, "documents/1/a.txt")
        routes.job_repository.create_job(second.id, "documents/2/b.txt")

        response = client.get("/api/v1/jobs", params={"document_id": second.id})

        assert response.status_code == 200
        assert [job["document_filename"] for job in response.json()["jobs"]] == [
            "b.txt"
        ]

    def test_listings_report_unavailable_without_repository(self, client):
        from src.serving import routes

        with patch.object(routes, "job_repository", None):
            documents = client.get("/api/v1/documents")
            jobs = client.get("/api/v1/jobs")

        assert documents.status_code == 503
        assert jobs.status_code == 503


class TestTextQueryEndpoint:
    """Tests for /api/v1/query/text."""

    def test_text_query(self, client):
        """Test text query returns results."""
        response = client.post(
            "/api/v1/query/text",
            json={"query": "What is machine learning?", "top_k": 5},
        )
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert data["query"] == "What is machine learning?"

    def test_text_query_missing_query(self, client):
        """Test that missing query field returns 422."""
        response = client.post("/api/v1/query/text", json={})
        assert response.status_code == 422

    def test_text_query_rejects_candidate_k_below_top_k(self, client):
        """A model-validator failure must render as 422, not 500."""
        response = client.post(
            "/api/v1/query/text",
            json={"query": "machine learning", "top_k": 10, "candidate_k": 1},
        )

        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["code"] == "invalid_argument"
        assert "candidate_k must be greater than or equal to top_k" in str(
            detail["errors"]
        )

    def test_remote_text_query_uses_grpc_adapters(self, client):
        from src.serving import routes

        embedder = MagicMock()
        embedder.encode_queries = AsyncMock(return_value=[[0.1, 0.2]])
        embedder.close = AsyncMock()
        retriever = MagicMock()
        retriever.search = AsyncMock(
            return_value=[
                {
                    "id": 1,
                    "score": 0.9,
                    "source": "remote.txt",
                    "modality": "text_chunk",
                    "metadata": {},
                }
            ]
        )
        retriever.close = AsyncMock()
        with patch.object(routes, "deployment_mode", "remote"), patch.object(
            routes, "GrpcEmbedder", return_value=embedder
        ), patch.object(routes, "GrpcRetriever", return_value=retriever):
            response = client.post(
                "/api/v1/query/text",
                json={
                    "query": "question",
                    "top_k": 3,
                    "modality_filter": "text_chunk",
                },
            )

        assert response.status_code == 200
        assert response.json()["results"][0]["source"] == "remote.txt"
        retriever.search.assert_awaited_once_with(
            [0.1, 0.2],
            top_k=3,
            filter_expr='modality == "text_chunk"',
        )
        embedder.close.assert_awaited_once()
        retriever.close.assert_awaited_once()


class TestUnifiedQueryEndpoint:
    """Tests for /api/v1/queries."""

    def test_query_returns_generation_contract(self, client):
        response = client.post(
            "/api/v1/queries",
            json={"query": "What is machine learning?", "top_k": 5},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["model"] == "disabled"
        assert data["answer"] == "Generation backend is not configured."
        assert len(data["candidates"]) == 1
        assert data["citations"] == data["candidates"]
        assert data["request_id"]
        assert data["trace_id"]
        assert data["run_id"] is None
        assert data["timings_ms"]["total"] >= 0

    def test_query_runs_multi_hop_loop_and_reports_hop_trace(self, client):
        from src.serving import routes
        from src.serving.generation import GenerationResult

        class FakeGenerator:
            def __init__(self):
                self.planner_calls = 0
                self.answer_calls = 0

            async def generate(self, *, query, context):
                if context == "":
                    self.planner_calls += 1
                    return GenerationResult(
                        '{"next_sub_query": "Orion-7 验收 负责人"}', "fake", {}
                    )
                self.answer_calls += 1
                return GenerationResult("multi-hop-answer", "fake", {})

            def is_ready(self):
                return True

        generator = FakeGenerator()
        routes.generation_adapter = generator

        response = client.post(
            "/api/v1/queries", json={"query": "question", "max_rounds": 2}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "multi-hop-answer"
        assert [record["new_unique_ids"] for record in data["hop_trace"]] == [1, 0]
        assert data["hop_trace"][1]["stop_reason"] == "converged"
        assert data["hop_trace"][0]["planner_degraded"] is False
        assert generator.planner_calls == 1
        assert generator.answer_calls == 1

    def test_stream_query_rejects_multi_hop(self, client):
        response = client.post(
            "/api/v1/queries/stream", json={"query": "question", "max_rounds": 2}
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_argument"

    def test_query_stops_early_when_the_judge_is_satisfied(self, client):
        from src.serving import routes
        from src.serving.generation import GenerationResult

        class JudgeGenerator:
            def __init__(self):
                self.answer_calls = 0

            async def generate(self, *, query, context):
                if context == "":
                    return GenerationResult(
                        '{"can_answer": true, "next_sub_query": ""}', "fake", {}
                    )
                self.answer_calls += 1
                return GenerationResult("judged-answer", "fake", {})

            def is_ready(self):
                return True

        generator = JudgeGenerator()
        routes.generation_adapter = generator

        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "max_rounds": 3, "stop_policy": "l3", "saturation_threshold": 1000},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "judged-answer"
        assert [row["stop_reason"] for row in data["hop_trace"]] == [
            "evidence_sufficient"
        ]
        assert generator.answer_calls == 1

    def test_l3_requires_a_generation_backend(self, client):
        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "max_rounds": 3, "stop_policy": "l3"},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_argument"

    def test_l1l3_judge_stops_without_the_threshold_layer(self, client, monkeypatch):
        from src.serving import routes
        from src.serving.generation import GenerationResult

        class JudgeGenerator:
            def __init__(self):
                self.answer_calls = 0

            async def generate(self, *, query, context):
                if context == "":
                    return GenerationResult(
                        '{"can_answer": true, "next_sub_query": ""}', "fake", {}
                    )
                self.answer_calls += 1
                return GenerationResult("judged-answer", "fake", {})

            def is_ready(self):
                return True

        generator = JudgeGenerator()
        monkeypatch.setattr(routes, "generation_adapter", generator)
        monkeypatch.setattr(routes, "multihop_saturation_threshold", None)
        monkeypatch.setattr(routes, "multihop_drift_threshold", None)

        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "max_rounds": 3, "stop_policy": "l1l3"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "judged-answer"
        assert [row["stop_reason"] for row in data["hop_trace"]] == [
            "evidence_sufficient"
        ]
        assert generator.answer_calls == 1

    def test_l1l3_requires_a_generation_backend(self, client):
        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "max_rounds": 3, "stop_policy": "l1l3"},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_argument"

    def test_l2_requires_calibrated_thresholds(self, client):
        from src.serving import routes

        routes.multihop_saturation_threshold = None
        routes.multihop_drift_threshold = None
        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "max_rounds": 2, "stop_policy": "l2"},
        )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_argument"

    def test_single_round_ignores_stop_policy(self, client):
        from src.serving import routes

        routes.multihop_saturation_threshold = None
        routes.multihop_drift_threshold = None
        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "max_rounds": 1, "stop_policy": "l2"},
        )

        assert response.status_code == 200
        assert response.json()["hop_trace"] == []

    def test_query_propagates_run_and_revision_scope(self, client):
        response = client.post(
            "/api/v1/queries",
            json={
                "query": "question",
                "run_id": "run-1",
                "pipeline_revision": "pipeline-v1",
                "model_revision": "model-v2",
                "project_id": "project-1",
                "dataset_id": "dataset-1",
            },
        )

        assert response.status_code == 200
        assert response.json()["run_id"] == "run-1"

    def test_query_rejects_empty_query(self, client):
        response = client.post("/api/v1/queries", json={"query": ""})

        assert response.status_code == 422

    def test_query_rejects_unknown_modality(self, client):
        response = client.post(
            "/api/v1/queries",
            json={"query": "question", "modality_filter": "unknown"},
        )

        assert response.status_code == 422

    def test_query_maps_remote_unavailable_to_503(self, client):
        with patch(
            "src.serving.routes._execute_rag",
            AsyncMock(side_effect=BackendUnavailable("retrieval unavailable")),
        ):
            response = client.post(
                "/api/v1/queries", json={"query": "question"}
            )

        assert response.status_code == 503
        assert response.json()["detail"] == {
            "code": "backend_unavailable",
            "message": "retrieval unavailable",
            "retryable": True,
        }

    def test_query_maps_deadline_to_504(self, client):
        with patch(
            "src.serving.routes._execute_rag",
            AsyncMock(side_effect=DeadlineExceeded("deadline exceeded")),
        ):
            response = client.post(
                "/api/v1/queries", json={"query": "question"}
            )

        assert response.status_code == 504
        assert response.json()["detail"] == {
            "code": "deadline_exceeded",
            "message": "deadline exceeded",
            "retryable": True,
        }

    @pytest.mark.parametrize(
        ("error", "status_code", "code", "retryable"),
        [
            (ResourceExhausted("queue full"), 429, "resource_exhausted", True),
            (ModelError("model failed"), 502, "model_error", False),
            (StorageError("storage failed"), 503, "storage_error", True),
            (RequestCancelled("request stopped"), 499, "cancelled", False),
        ],
    )
    def test_query_preserves_domain_error_category(
        self, client, error, status_code, code, retryable
    ):
        with patch(
            "src.serving.routes._execute_rag",
            AsyncMock(side_effect=error),
        ):
            response = client.post(
                "/api/v1/queries", json={"query": "question"}
            )

        assert response.status_code == status_code
        assert response.json()["detail"] == {
            "code": code,
            "message": str(error),
            "retryable": retryable,
        }

    def test_stream_query_returns_structured_error(self, client):
        from src.serving import routes

        with patch.object(
            routes.QueryOrchestrator,
            "retrieve",
            AsyncMock(side_effect=BackendUnavailable("retrieval unavailable")),
        ):
            response = client.post(
                "/api/v1/queries/stream", json={"query": "question"}
            )

        assert response.status_code == 200
        assert "event: error" in response.text
        assert '"code": "backend_unavailable"' in response.text
        assert '"retryable": true' in response.text

    def test_stream_query_returns_sse_events(self, client):
        response = client.post(
            "/api/v1/queries/stream",
            json={
                "query": "What is machine learning?",
                "top_k": 5,
                "run_id": "stream-run",
            },
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "event: status" in response.text
        assert "event: citations" in response.text
        assert "event: token" in response.text
        assert "event: done" in response.text
        assert '"run_id": "stream-run"' in response.text


class TestImageQueryEndpoint:
    """Tests for /api/v1/query/image."""

    def test_image_query(self, client, sample_image_file):
        """Test image query returns results."""
        with open(sample_image_file, "rb") as f:
            response = client.post(
                "/api/v1/query/image",
                files={"image": ("test.png", f, "image/png")},
            )
        assert response.status_code == 200
        data = response.json()
        assert "results" in data

    def test_remote_image_query_uses_grpc_adapters(
        self, client, sample_image_file
    ):
        from src.serving import routes

        embedder = MagicMock()
        embedder.encode_queries = AsyncMock(return_value=[[0.1, 0.2]])
        embedder.close = AsyncMock()
        retriever = MagicMock()
        retriever.search = AsyncMock(return_value=[])
        retriever.close = AsyncMock()
        with patch.object(routes, "deployment_mode", "remote"), patch.object(
            routes, "GrpcEmbedder", return_value=embedder
        ), patch.object(routes, "GrpcRetriever", return_value=retriever):
            with open(sample_image_file, "rb") as image:
                response = client.post(
                    "/api/v1/query/image",
                    files={"image": ("test.png", image, "image/png")},
                )

        assert response.status_code == 200
        assert response.json()["results"] == []
        assert isinstance(embedder.encode_queries.call_args.args[0][0], Image.Image)
        embedder.close.assert_awaited_once()
        retriever.close.assert_awaited_once()

    def test_remote_image_query_uses_reranker(
        self, client, sample_image_file
    ):
        from src.serving import routes

        embedder = MagicMock()
        embedder.encode_queries = AsyncMock(return_value=[[0.1, 0.2]])
        embedder.close = AsyncMock()
        retriever = MagicMock()
        retriever.search = AsyncMock(return_value=[])
        retriever.close = AsyncMock()
        reranker = MagicMock()
        reranker.rerank = AsyncMock(return_value=[])
        reranker.close = AsyncMock()
        with patch.object(routes, "deployment_mode", "remote"), patch.object(
            routes, "reranker_enabled", True
        ), patch.object(
            routes, "GrpcEmbedder", return_value=embedder
        ), patch.object(
            routes, "GrpcRetriever", return_value=retriever
        ), patch.object(routes, "GrpcReranker", return_value=reranker):
            with open(sample_image_file, "rb") as image:
                response = client.post(
                    "/api/v1/query/image",
                    files={"image": ("test.png", image, "image/png")},
                )

        assert response.status_code == 200
        retriever.search.assert_awaited_once_with(
            [0.1, 0.2], top_k=50, filter_expr=None
        )
        reranker.close.assert_awaited_once()


class TestIngestEndpoint:
    def test_rejects_path_outside_document_root(self, client, tmp_path):
        from src.serving import routes

        document_root = tmp_path / "documents"
        document_root.mkdir()
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("not allowed")
        routes.document_root = str(document_root)

        response = client.post(
            "/api/v1/ingest", json={"path": str(outside_file)}
        )
        assert response.status_code == 403

    def test_ingests_file_within_document_root(
        self, client, mock_services, tmp_path
    ):
        from src.serving import routes

        _, _, mock_pipeline = mock_services
        document_root = tmp_path / "documents"
        document_root.mkdir()
        input_file = document_root / "input.txt"
        input_file.write_text("allowed")
        routes.document_root = str(document_root)

        response = client.post(
            "/api/v1/ingest", json={"path": str(input_file)}
        )
        assert response.status_code == 200
        mock_pipeline.ingest_file.assert_called_once_with(str(input_file.resolve()))


class TestDocumentEndpoint:
    @pytest.mark.parametrize(
        ("filename", "content_type", "content"),
        [
            ("document.pdf", "application/pdf", b"%PDF-binary"),
            ("image.jpg", "image/jpeg", b"\xff\xd8\xff\x00"),
            ("image.png", "image/png", b"\x89PNG\r\n\x1a\n"),
        ],
    )
    def test_remote_upload_accepts_visual_documents(
        self, client, filename, content_type, content
    ):
        from src.serving import routes

        with patch.object(routes, "deployment_mode", "remote"):
            response = client.post(
                "/api/v1/documents",
                files={"document": (filename, content, content_type)},
            )

        assert response.status_code == 202
        assert response.json()["status"] == "pending"

    def test_remote_upload_rejects_unsupported_document(self, client):
        from src.serving import routes

        with patch.object(routes, "deployment_mode", "remote"):
            response = client.post(
                "/api/v1/documents",
                files={
                    "document": (
                        "archive.bin",
                        b"binary",
                        "application/octet-stream",
                    )
                },
            )

        assert response.status_code == 415
        assert response.json()["detail"]["code"] == "invalid_argument"

    def test_remote_upload_validates_utf8_only_for_text(self, client):
        from src.serving import routes

        with patch.object(routes, "deployment_mode", "remote"):
            response = client.post(
                "/api/v1/documents",
                files={"document": ("invalid.txt", b"\xff", "text/plain")},
            )

        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_argument"

    def test_declared_oversized_upload_is_rejected_before_parsing(
        self, client
    ):
        from src.serving import routes
        from src.serving.app import MULTIPART_OVERHEAD_BYTES

        declared_size = MULTIPART_OVERHEAD_BYTES + 5
        with patch.object(routes, "max_upload_bytes", 4), patch.object(
            routes.job_repository,
            "create_document",
            side_effect=AssertionError("metadata must not be written"),
        ) as create_document:
            response = client.post(
                "/api/v1/documents",
                content=b"",
                headers={
                    "Content-Length": str(declared_size),
                    "Content-Type": "multipart/form-data; boundary=test",
                },
            )

        assert response.status_code == 413
        assert response.json()["detail"]["code"] == "resource_exhausted"
        create_document.assert_not_called()

    def test_upload_rejects_oversized_body_before_persistence(self, client):
        from src.serving import routes

        with patch.object(routes, "max_upload_bytes", 4), patch.object(
            routes.job_repository,
            "create_document",
            side_effect=AssertionError("metadata must not be written"),
        ) as create_document, patch.object(
            routes.object_store,
            "put",
            side_effect=AssertionError("object must not be written"),
        ) as put_object:
            response = client.post(
                "/api/v1/documents",
                files={"document": ("large.txt", b"12345", "text/plain")},
            )

        assert response.status_code == 413
        assert response.json()["detail"] == {
            "code": "resource_exhausted",
            "message": "Upload exceeds 4 bytes",
            "retryable": False,
        }
        create_document.assert_not_called()
        put_object.assert_not_called()

    def test_duplicate_upload_reuses_completed_ingest_job(
        self, client, mock_services
    ):
        _, _, mock_pipeline = mock_services
        files = {"document": ("document.txt", b"same content", "text/plain")}

        first = client.post("/api/v1/documents", files=files)
        second = client.post("/api/v1/documents", files=files)

        assert first.status_code == 202
        assert second.status_code == 202
        assert second.json()["document_id"] == first.json()["document_id"]
        assert second.json()["job_id"] == first.json()["job_id"]
        assert second.json()["status"] == "completed"
        mock_pipeline.ingest_file.assert_called_once()

    def test_upload_maps_metadata_failure_to_storage_error(self, client):
        from src.serving import routes

        with patch.object(
            routes.job_repository,
            "create_document",
            side_effect=RuntimeError("postgres unavailable"),
        ):
            response = client.post(
                "/api/v1/documents",
                files={"document": ("failed.txt", b"content", "text/plain")},
            )

        assert response.status_code == 503
        assert response.json()["detail"] == {
            "code": "storage_error",
            "message": "postgres unavailable",
            "retryable": True,
        }

    def test_upload_maps_object_failure_to_storage_error(self, client):
        from src.serving import routes

        with patch.object(
            routes.object_store,
            "put",
            side_effect=RuntimeError("minio unavailable"),
        ):
            response = client.post(
                "/api/v1/documents",
                files={"document": ("failed.txt", b"content", "text/plain")},
            )

        assert response.status_code == 503
        assert response.json()["detail"] == {
            "code": "storage_error",
            "message": "minio unavailable",
            "retryable": True,
        }

    def test_cancelled_job_does_not_start_local_ingestion(
        self, client, mock_services
    ):
        from src.serving import routes

        _, _, mock_pipeline = mock_services
        repository = routes.job_repository
        document = repository.create_document(
            "document.txt", "documents/document.txt", "cancelled-checksum"
        )
        job = repository.create_job(document.id, document.object_key)
        repository.cancel_job(job.id)

        routes._run_local_job(job.id)

        assert repository.get_job(job.id).status == "cancelled"
        assert repository.get_document(document.id).status == "uploaded"
        mock_pipeline.ingest_file.assert_not_called()

    def test_cancelled_running_ingest_removes_inserted_vectors(
        self, client, mock_services
    ):
        from src.serving import routes

        _, mock_vectorstore, mock_pipeline = mock_services
        repository = routes.job_repository
        document = repository.create_document(
            "running.txt", "documents/running.txt", "running-checksum"
        )
        job = repository.create_job(document.id, document.object_key)

        def ingest_then_cancel(*args, **kwargs):
            repository.cancel_job(job.id)
            return 1

        mock_pipeline.ingest_file.side_effect = ingest_then_cancel

        routes._run_local_job(job.id)

        assert repository.get_job(job.id).status == "cancelled"
        assert repository.get_document(document.id).status == "uploaded"
        assert mock_vectorstore.delete_by_document_id.call_count == 2

    def test_failed_local_ingest_removes_partial_vectors(
        self, client, mock_services
    ):
        from src.serving import routes

        _, mock_vectorstore, mock_pipeline = mock_services
        repository = routes.job_repository
        document = repository.create_document(
            "failed.txt", "documents/failed.txt", "failed-checksum"
        )
        job = repository.create_job(document.id, document.object_key)
        mock_pipeline.ingest_file.side_effect = RuntimeError("insert failed")

        routes._run_local_job(job.id)

        failed = repository.get_job(job.id)
        assert failed.status == "failed"
        assert failed.error == "insert failed"
        assert repository.get_document(document.id).status == "failed"
        assert mock_vectorstore.delete_by_document_id.call_count == 2

    def test_cancelled_local_ingest_records_cleanup_failure(
        self, client, mock_services
    ):
        from src.serving import routes

        _, mock_vectorstore, mock_pipeline = mock_services
        repository = routes.job_repository
        document = repository.create_document(
            "cleanup.txt", "documents/cleanup.txt", "cleanup-checksum"
        )
        job = repository.create_job(document.id, document.object_key)

        def ingest_then_cancel(*args, **kwargs):
            repository.cancel_job(job.id)
            return 1

        mock_pipeline.ingest_file.side_effect = ingest_then_cancel
        cleanup_calls = 0

        def fail_cleanup_after_initial_delete(document_id):
            nonlocal cleanup_calls
            cleanup_calls += 1
            if cleanup_calls > 1:
                raise RuntimeError("cleanup failed")
            return 0

        mock_vectorstore.delete_by_document_id.side_effect = (
            fail_cleanup_after_initial_delete
        )

        routes._run_local_job(job.id)

        cancelled = repository.get_job(job.id)
        assert cancelled.status == "cancelled"
        assert "vector cleanup failed: cleanup failed" in cancelled.error
        assert repository.get_document(document.id).status == "failed"

    def test_failed_job_can_be_retried(self, client, mock_services):
        from src.serving import routes

        _, _, mock_pipeline = mock_services
        repository = routes.job_repository
        document = repository.create_document(
            "retry.txt", "documents/retry.txt", "retry-checksum"
        )
        failed = repository.create_job(document.id, document.object_key)
        repository.update_job(failed.id, "failed", error="temporary failure")
        repository.update_document_status(document.id, "failed")

        response = client.post(f"/api/v1/jobs/{failed.id}/retry")

        assert response.status_code == 202
        assert response.json()["job_id"] != failed.id
        assert response.json()["status"] == "pending"
        assert repository.get_job(response.json()["job_id"]).status == "completed"
        mock_pipeline.ingest_file.assert_called_once()

    def test_pending_job_cannot_be_retried(self, client):
        from src.serving import routes

        repository = routes.job_repository
        document = repository.create_document(
            "pending.txt", "documents/pending.txt", "pending-checksum"
        )
        job = repository.create_job(document.id, document.object_key)

        response = client.post(f"/api/v1/jobs/{job.id}/retry")

        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "job_not_retryable"

    def test_running_delete_cannot_be_cancelled(self, client):
        from src.serving import routes

        repository = routes.job_repository
        document = repository.create_document(
            "delete.txt", "documents/delete.txt", "running-delete"
        )
        job = repository.create_job(
            document.id, document.object_key, operation="delete"
        )
        repository.update_job(job.id, "running")

        response = client.post(f"/api/v1/jobs/{job.id}/cancel")

        assert response.status_code == 409
        assert response.json()["detail"] == {
            "code": "job_not_cancellable",
            "message": "Cannot cancel delete job after it entered running",
            "retryable": False,
        }
        assert repository.get_job(job.id).status == "running"

    def test_local_reindex_and_delete_execute_full_mutations(
        self, client, mock_services
    ):
        from src.serving import routes

        _, mock_vectorstore, mock_pipeline = mock_services
        uploaded = client.post(
            "/api/v1/documents",
            files={"document": ("mutation.txt", b"content", "text/plain")},
        )
        document_id = uploaded.json()["document_id"]
        document = routes.job_repository.get_document(document_id)
        object_path = routes.object_store._path(document.object_key)
        assert object_path.exists()

        reindex = client.post(f"/api/v1/documents/{document_id}/reindex")

        assert reindex.status_code == 202
        assert routes.job_repository.get_job(
            reindex.json()["job_id"]
        ).status == "completed"
        assert routes.job_repository.get_document(document_id).status == "ready"
        assert mock_vectorstore.delete_by_document_id.call_count == 2
        mock_vectorstore.delete_by_document_id.assert_called_with(document_id)
        assert mock_pipeline.ingest_file.call_count == 2

        deletion = client.delete(f"/api/v1/documents/{document_id}")

        assert deletion.status_code == 202
        assert routes.job_repository.get_job(
            deletion.json()["job_id"]
        ).status == "completed"
        assert routes.job_repository.get_document(document_id).status == "deleted"
        assert mock_vectorstore.delete_by_document_id.call_count == 3
        assert not object_path.exists()

    def test_delete_idempotency_key_reuses_completed_job(
        self, client, mock_services
    ):
        uploaded = client.post(
            "/api/v1/documents",
            files={"document": ("delete-once.txt", b"content", "text/plain")},
        )
        document_id = uploaded.json()["document_id"]
        headers = {"Idempotency-Key": "delete-once"}

        first = client.delete(
            f"/api/v1/documents/{document_id}", headers=headers
        )
        repeated = client.delete(
            f"/api/v1/documents/{document_id}", headers=headers
        )

        assert first.status_code == 202
        assert repeated.status_code == 202
        assert repeated.json()["job_id"] == first.json()["job_id"]
        assert repeated.json()["status"] == "completed"

    def test_idempotency_key_rejects_different_document(
        self, client, mock_services
    ):
        from src.serving import routes

        first = routes.job_repository.create_document(
            "first.txt", "documents/first.txt", "idempotency-first"
        )
        second = routes.job_repository.create_document(
            "second.txt", "documents/second.txt", "idempotency-second"
        )
        headers = {"Idempotency-Key": "shared-delete-key"}

        accepted = client.delete(
            f"/api/v1/documents/{first.id}", headers=headers
        )
        conflict = client.delete(
            f"/api/v1/documents/{second.id}", headers=headers
        )

        assert accepted.status_code == 202
        assert conflict.status_code == 409
        assert conflict.json()["detail"]["code"] == "idempotency_conflict"

    def test_mutation_rejects_oversized_idempotency_key(
        self, client, mock_services
    ):
        from src.serving import routes

        document = routes.job_repository.create_document(
            "document.txt", "documents/document.txt", "long-key"
        )

        response = client.delete(
            f"/api/v1/documents/{document.id}",
            headers={"Idempotency-Key": "x" * 129},
        )

        assert response.status_code == 422

    def test_remote_mutations_remain_pending_for_ingestion_worker(
        self, client, mock_services
    ):
        from unittest.mock import patch

        from src.serving import routes

        _, _, mock_pipeline = mock_services
        repository = routes.job_repository

        reindex_document = repository.create_document(
            "reindex.txt", "documents/reindex.txt", "remote-reindex"
        )
        repository.update_document_status(reindex_document.id, "ready")
        delete_document = repository.create_document(
            "delete.txt", "documents/delete.txt", "remote-delete"
        )
        repository.update_document_status(delete_document.id, "ready")
        retry_document = repository.create_document(
            "retry.txt", "documents/retry.txt", "remote-retry"
        )
        failed = repository.create_job(
            retry_document.id, retry_document.object_key
        )
        repository.update_job(failed.id, "failed", error="temporary")

        with patch.object(routes, "deployment_mode", "remote"):
            reindex = client.post(
                f"/api/v1/documents/{reindex_document.id}/reindex"
            )
            deletion = client.delete(
                f"/api/v1/documents/{delete_document.id}"
            )
            retry = client.post(f"/api/v1/jobs/{failed.id}/retry")

        assert reindex.status_code == 202
        assert deletion.status_code == 202
        assert retry.status_code == 202
        assert reindex.json()["status"] == "pending"
        assert deletion.json()["status"] == "pending"
        assert retry.json()["status"] == "pending"
        mock_pipeline.ingest_file.assert_not_called()


@pytest.mark.parametrize("streaming", [False, True])
def test_generation_overrides_are_sent_and_isolated(client, monkeypatch, streaming):
    from src.serving import routes
    from src.serving.generation import OpenAICompatibleAdapter
    payloads = []
    def handler(request):
        payloads.append(json.loads(request.content))
        if streaming:
            return httpx.Response(200, content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    adapter = OpenAICompatibleAdapter("http://model.test", "default", max_tokens=20,
        extra_body={"temperature": 0.8}, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(routes, "generation_adapter", adapter)
    response = client.post("/api/v1/queries" + ("/stream" if streaming else ""), json={
        "query": "hello", "generation": {"model": "selected", "max_tokens": 10,
            "temperature": 0.2, "top_p": 0.9, "seed": 3}})
    assert response.status_code == 200
    assert payloads[-1]["model"] == "selected"
    assert payloads[-1]["max_tokens"] == 10
    assert payloads[-1]["temperature"] == 0.2
    assert payloads[-1]["top_p"] == 0.9
    assert payloads[-1]["seed"] == 3
    assert adapter.model == "default"
    assert adapter.max_tokens == 20
    assert adapter.extra_body == {"temperature": 0.8}


def test_l3_requires_explicit_threshold_layer(client, monkeypatch):
    from src.serving import routes
    monkeypatch.setattr(routes, "multihop_saturation_threshold", None)
    monkeypatch.setattr(routes, "multihop_drift_threshold", None)
    response = client.post("/api/v1/queries", json={"query": "hello", "max_rounds": 2, "stop_policy": "l3"})
    assert response.status_code == 400
    assert "threshold" in response.json()["detail"]["message"]


@pytest.mark.parametrize("options", [{"temperature": 3}, {"max_tokens": 0}, {"base_url": "http://other"}])
def test_invalid_generation_options_rejected(client, options):
    assert client.post("/api/v1/queries", json={"query": "hello", "generation": options}).status_code == 422
