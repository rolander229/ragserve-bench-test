"""Tests for staged multi-service document smoke checks."""

from unittest.mock import call, patch

import pytest

from scripts.smoke_multiservice import (
    prepare_document_lifecycle,
    verify_document_lifecycle,
)


def candidate(document_id):
    return {"metadata": {"document_id": document_id}}


def test_prepare_document_lifecycle_records_chunk_count(tmp_path):
    document = tmp_path / "smoke.txt"
    document.write_text("durable multi-service ingestion")
    responses = [
        {"status": "ready"},
        {
            "request_id": "query-1",
            "answer": "ok",
            "candidates": [candidate("document-1"), candidate("document-1")],
        },
    ]

    with patch(
        "scripts.smoke_multiservice.upload_document",
        return_value={"document_id": "document-1", "job_id": "job-1"},
    ), patch("scripts.smoke_multiservice.wait_for_job"), patch(
        "scripts.smoke_multiservice.request_json", side_effect=responses
    ):
        state = prepare_document_lifecycle(
            "http://gateway", document, 10, "durable"
        )

    assert state["matching_chunks"] == 2
    assert state["query"] == "durable"


def test_verify_document_lifecycle_reindexes_and_deletes():
    state = {
        "version": 1,
        "document_id": "document-1",
        "query": "durable",
        "matching_chunks": 2,
    }
    responses = [
        {"status": "ready"},
        {
            "request_id": "before",
            "answer": "ok",
            "candidates": [candidate("document-1"), candidate("document-1")],
        },
        {"job_id": "reindex-job"},
        {"job_id": "reindex-job", "status": "completed"},
        {
            "request_id": "after-reindex",
            "answer": "ok",
            "candidates": [candidate("document-1"), candidate("document-1")],
        },
        {"job_id": "delete-job"},
        {"job_id": "delete-job", "status": "completed"},
        {"status": "deleted"},
        {"request_id": "deleted", "answer": "ok", "candidates": []},
    ]

    with patch(
        "scripts.smoke_multiservice.request_json", side_effect=responses
    ) as request, patch("scripts.smoke_multiservice.wait_for_job") as wait:
        result = verify_document_lifecycle("http://gateway", state, 10)

    assert result == {"document_id": "document-1", "status": "deleted"}
    assert wait.call_args_list == [
        call("http://gateway", "reindex-job", 10),
        call("http://gateway", "delete-job", 10),
    ]
    assert request.call_count == 9
    assert request.call_args_list[2].kwargs["headers"] == {
        "Idempotency-Key": "ragbench-smoke-reindex-document-1"
    }
    assert request.call_args_list[3].kwargs["headers"] == {
        "Idempotency-Key": "ragbench-smoke-reindex-document-1"
    }
    assert request.call_args_list[5].kwargs["headers"] == {
        "Idempotency-Key": "ragbench-smoke-delete-document-1"
    }
    assert request.call_args_list[6].kwargs["headers"] == {
        "Idempotency-Key": "ragbench-smoke-delete-document-1"
    }


def test_verify_document_lifecycle_rejects_changed_chunks():
    state = {
        "version": 1,
        "document_id": "document-1",
        "query": "durable",
        "matching_chunks": 2,
    }
    responses = [
        {"status": "ready"},
        {
            "request_id": "query",
            "answer": "ok",
            "candidates": [candidate("document-1")],
        },
    ]

    with patch(
        "scripts.smoke_multiservice.request_json", side_effect=responses
    ), pytest.raises(RuntimeError, match="changed across restart"):
        verify_document_lifecycle("http://gateway", state, 10)
