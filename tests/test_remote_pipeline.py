"""End-to-end Gateway pipeline tests over independent gRPC sockets."""

import asyncio
from contextlib import AsyncExitStack
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from src.fakes import FakeEmbeddingService, FakeGenerator, FakeVectorStore
from src.core.jobs import SQLiteJobRepository
from src.ingestion.remote_worker import RemoteIngestionWorker
from src.rpc.servers import create_server
from src.serving import routes
from src.serving.app import app
from src.storage.filesystem import FileSystemObjectStore


async def start_service(**implementation):
    server = await create_server(**implementation)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    return server, f"127.0.0.1:{port}"


def patch_gateway(
    stack,
    embedding_target,
    retrieval_target,
    *,
    repository=None,
    object_store=None,
):
    stack.enter_context(patch.object(routes, "deployment_mode", "remote"))
    stack.enter_context(
        patch.object(routes, "embedding_grpc_target", embedding_target)
    )
    stack.enter_context(
        patch.object(routes, "retrieval_grpc_target", retrieval_target)
    )
    stack.enter_context(
        patch.object(routes, "generation_adapter", FakeGenerator())
    )
    if repository is not None:
        stack.enter_context(
            patch.object(routes, "job_repository", repository)
        )
    if object_store is not None:
        stack.enter_context(patch.object(routes, "object_store", object_store))


async def process_next_job(worker, repository):
    job = await asyncio.to_thread(
        repository.claim_pending_job, worker.worker_id
    )
    assert job is not None
    await worker.process(job)
    return repository.get_job(job.id)


@pytest.mark.asyncio
async def test_gateway_executes_pipeline_over_independent_grpc_services():
    embedding = FakeEmbeddingService(dimension=8)
    retrieval = FakeVectorStore()
    query = "remote pipeline"
    vector = embedding.encode_queries([query])[0]
    retrieval.insert(
        np.asarray([vector]),
        [
            {
                "source": "remote.txt",
                "type": "text_chunk",
                "content": "remote context",
                "document_id": "document-1",
            }
        ],
    )
    embedding_server, embedding_target = await start_service(
        embedding=embedding
    )
    retrieval_server, retrieval_target = await start_service(
        retrieval=retrieval
    )
    try:
        async with AsyncExitStack() as stack:
            patch_gateway(
                stack,
                embedding_target,
                retrieval_target,
            )
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://gateway",
                )
            )

            response = await client.post(
                "/api/v1/queries",
                json={"query": query, "top_k": 1, "run_id": "run-remote"},
            )
            stream = await client.post(
                "/api/v1/queries/stream",
                json={"query": query, "top_k": 1, "run_id": "run-stream"},
            )
    finally:
        await embedding_server.stop(None)
        await retrieval_server.stop(None)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == f"fake-answer:{query}"
    assert body["run_id"] == "run-remote"
    assert body["candidates"][0]["source"] == "remote.txt"
    assert body["candidates"][0]["metadata"]["document_id"] == "document-1"
    assert stream.status_code == 200
    assert "event: citations" in stream.text
    assert "event: token" in stream.text
    assert '"run_id": "run-stream"' in stream.text


@pytest.mark.asyncio
async def test_remote_worker_completes_gateway_document_lifecycle(tmp_path):
    embedding = FakeEmbeddingService(dimension=8)
    retrieval = FakeVectorStore()
    repository = SQLiteJobRepository(str(tmp_path / "metadata.db"))
    object_store = FileSystemObjectStore(str(tmp_path / "objects"))
    embedding_server, embedding_target = await start_service(
        embedding=embedding
    )
    retrieval_server, retrieval_target = await start_service(
        retrieval=retrieval
    )
    worker = RemoteIngestionWorker(
        repository,
        object_store,
        embedding_target,
        retrieval_target,
        job_heartbeat_seconds=1,
        worker_id="integration-worker",
    )

    try:
        async with AsyncExitStack() as stack:
            patch_gateway(
                stack,
                embedding_target,
                retrieval_target,
                repository=repository,
                object_store=object_store,
            )
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://gateway",
                )
            )
            uploaded = await client.post(
                "/api/v1/documents",
                files={
                    "document": (
                        "remote.txt",
                        b"durable remote pipeline content",
                        "text/plain",
                    )
                },
            )
            document_id = uploaded.json()["document_id"]
            ingested = await process_next_job(worker, repository)
            queried = await client.post(
                "/api/v1/queries",
                json={"query": "durable remote pipeline", "top_k": 5},
            )

            reindex = await client.post(
                f"/api/v1/documents/{document_id}/reindex",
                headers={"Idempotency-Key": "remote-reindex"},
            )
            reindexed = await process_next_job(worker, repository)
            repeated_reindex = await client.post(
                f"/api/v1/documents/{document_id}/reindex",
                headers={"Idempotency-Key": "remote-reindex"},
            )

            deletion = await client.delete(
                f"/api/v1/documents/{document_id}",
                headers={"Idempotency-Key": "remote-delete"},
            )
            deleted_job = await process_next_job(worker, repository)
            document = await client.get(
                f"/api/v1/documents/{document_id}"
            )
            after_delete = await client.post(
                "/api/v1/queries",
                json={"query": "durable remote pipeline", "top_k": 5},
            )
    finally:
        await worker.close()
        await embedding_server.stop(None)
        await retrieval_server.stop(None)

    assert uploaded.status_code == 202
    assert ingested.status == "completed"
    assert ingested.chunks > 0
    assert queried.status_code == 200
    assert queried.json()["candidates"][0]["metadata"][
        "document_id"
    ] == document_id
    assert reindex.status_code == 202
    assert reindexed.status == "completed"
    assert repeated_reindex.json()["job_id"] == reindex.json()["job_id"]
    assert deletion.status_code == 202
    assert deleted_job.status == "completed"
    assert document.json()["status"] == "deleted"
    assert after_delete.json()["candidates"] == []
