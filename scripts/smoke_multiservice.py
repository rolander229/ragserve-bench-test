#!/usr/bin/env python3
"""Validate the Gateway query path and optional document lifecycle."""

from __future__ import annotations

import argparse
import json
import mimetypes
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler
from uuid import uuid4


# ``urllib`` picks up the system proxy configuration on macOS and Windows, so a
# request to a gateway tunnel or a private-network NodePort can be sent to an
# unrelated proxy that answers 503. Always talk to the gateway directly.
_OPENER = build_opener(ProxyHandler({}))


def request_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    body: bytes | None = None,
    content_type: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 120,
) -> dict:
    request_headers = dict(headers or {})
    if payload is not None:
        body = json.dumps(payload).encode()
        content_type = "application/json"
    if content_type:
        request_headers["Content-Type"] = content_type
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=body,
        headers=request_headers,
        method=method,
    )
    try:
        with _OPENER.open(request, timeout=timeout_seconds) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(
            f"{method} {path} returned HTTP {error.code}: {detail}"
        ) from error


def upload_document(base_url: str, document: Path) -> dict:
    boundary = f"ragbench-{uuid4().hex}"
    content_type = mimetypes.guess_type(document.name)[0]
    content_type = content_type or "application/octet-stream"
    body = b"".join(
        (
            f"--{boundary}\r\n".encode(),
            (
                'Content-Disposition: form-data; name="document"; '
                f'filename="{document.name}"\r\n'
            ).encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            document.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode(),
        )
    )
    return request_json(
        base_url,
        "/api/v1/documents",
        method="POST",
        body=body,
        content_type=f"multipart/form-data; boundary={boundary}",
    )


def wait_for_job(
    base_url: str, job_id: str, timeout_seconds: float
) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        job = request_json(base_url, f"/api/v1/jobs/{job_id}")
        if job["status"] in {"completed", "failed", "cancelled"}:
            if job["status"] != "completed":
                raise RuntimeError(f"Job {job_id} ended as {job}")
            return job
        time.sleep(0.5)
    raise TimeoutError(f"Job {job_id} did not finish in time")


def query(
    base_url: str,
    text: str,
    top_k: int = 5,
    timeout_seconds: float = 120,
) -> dict:
    request_timeout_seconds = min(timeout_seconds, 120)
    result = request_json(
        base_url,
        "/api/v1/queries",
        method="POST",
        payload={
            "query": text,
            "top_k": top_k,
            "timeout_ms": int(request_timeout_seconds * 1000),
        },
        timeout_seconds=request_timeout_seconds + 5,
    )
    if not result.get("request_id") or "answer" not in result:
        raise RuntimeError(f"Invalid query response: {result}")
    return result


def _matching_chunks(result: dict, document_id: str) -> int:
    return sum(
        item.get("metadata", {}).get("document_id") == document_id
        for item in result["candidates"]
    )


def prepare_document_lifecycle(
    base_url: str,
    document_path: Path,
    timeout_seconds: float,
    query_text: str,
) -> dict:
    accepted = upload_document(base_url, document_path)
    document_id = accepted["document_id"]
    wait_for_job(base_url, accepted["job_id"], timeout_seconds)
    document = request_json(
        base_url, f"/api/v1/documents/{document_id}"
    )
    if document["status"] != "ready":
        raise RuntimeError(f"Document did not become ready: {document}")

    result = query(
        base_url,
        query_text,
        top_k=10,
        timeout_seconds=timeout_seconds,
    )
    matching_chunks = _matching_chunks(result, document_id)
    if not matching_chunks:
        raise RuntimeError("Uploaded document was not retrieved")
    return {
        "version": 1,
        "document_id": document_id,
        "query": query_text,
        "matching_chunks": matching_chunks,
    }


def verify_document_lifecycle(
    base_url: str, state: dict, timeout_seconds: float
) -> dict:
    if state.get("version") != 1 or not state.get("document_id"):
        raise ValueError("Unsupported or incomplete smoke state")
    document_id = state["document_id"]
    query_text = state["query"]
    expected_chunks = state["matching_chunks"]
    document = request_json(base_url, f"/api/v1/documents/{document_id}")
    if document["status"] != "ready":
        raise RuntimeError(f"Document was not durable across restart: {document}")
    before_reindex = query(
        base_url,
        query_text,
        top_k=10,
        timeout_seconds=timeout_seconds,
    )
    if _matching_chunks(before_reindex, document_id) != expected_chunks:
        raise RuntimeError("Retrieved chunks changed across restart")

    reindex = request_json(
        base_url,
        f"/api/v1/documents/{document_id}/reindex",
        method="POST",
        headers={
            "Idempotency-Key": f"ragbench-smoke-reindex-{document_id}"
        },
    )
    wait_for_job(base_url, reindex["job_id"], timeout_seconds)
    repeated_reindex = request_json(
        base_url,
        f"/api/v1/documents/{document_id}/reindex",
        method="POST",
        headers={
            "Idempotency-Key": f"ragbench-smoke-reindex-{document_id}"
        },
    )
    if repeated_reindex["job_id"] != reindex["job_id"]:
        raise RuntimeError("Reindex idempotency key created a duplicate job")
    reindexed = query(
        base_url,
        query_text,
        top_k=10,
        timeout_seconds=timeout_seconds,
    )
    matching_chunks = _matching_chunks(reindexed, document_id)
    if matching_chunks != expected_chunks:
        raise RuntimeError(
            f"Reindex produced {matching_chunks} matching chunks; "
            f"expected {expected_chunks}"
        )

    deletion = request_json(
        base_url,
        f"/api/v1/documents/{document_id}",
        method="DELETE",
        headers={
            "Idempotency-Key": f"ragbench-smoke-delete-{document_id}"
        },
    )
    wait_for_job(base_url, deletion["job_id"], timeout_seconds)
    repeated_deletion = request_json(
        base_url,
        f"/api/v1/documents/{document_id}",
        method="DELETE",
        headers={
            "Idempotency-Key": f"ragbench-smoke-delete-{document_id}"
        },
    )
    if repeated_deletion["job_id"] != deletion["job_id"]:
        raise RuntimeError("Delete idempotency key created a duplicate job")
    deleted = request_json(
        base_url, f"/api/v1/documents/{document_id}"
    )
    if deleted["status"] != "deleted":
        raise RuntimeError(f"Document was not deleted: {deleted}")
    after_delete = query(
        base_url,
        query_text,
        top_k=10,
        timeout_seconds=timeout_seconds,
    )
    if _matching_chunks(after_delete, document_id):
        raise RuntimeError("Deleted document is still retrievable")
    return {"document_id": document_id, "status": "deleted"}


def run_document_lifecycle(
    base_url: str,
    document_path: Path,
    timeout_seconds: float,
    query_text: str = "durable multi-service ingestion",
) -> dict:
    state = prepare_document_lifecycle(
        base_url, document_path, timeout_seconds, query_text
    )
    return verify_document_lifecycle(base_url, state, timeout_seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--document", type=Path)
    parser.add_argument(
        "--phase", choices=("full", "prepare", "verify"), default="full"
    )
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--query", default="durable multi-service ingestion")
    parser.add_argument("--timeout-seconds", type=float, default=120)
    args = parser.parse_args()

    ready = request_json(args.base_url, "/api/v1/health/ready")
    result = query(
        args.base_url,
        "multi-service smoke",
        timeout_seconds=args.timeout_seconds,
    )
    summary = {
        "readiness": ready,
        "query_request_id": result["request_id"],
    }
    if args.phase == "prepare":
        if args.document is None or args.state_file is None:
            parser.error("--phase prepare requires --document and --state-file")
        state = prepare_document_lifecycle(
            args.base_url,
            args.document.expanduser().resolve(),
            args.timeout_seconds,
            args.query,
        )
        args.state_file.write_text(json.dumps(state, indent=2) + "\n")
        summary["document"] = state
    elif args.phase == "verify":
        if args.state_file is None:
            parser.error("--phase verify requires --state-file")
        state = json.loads(args.state_file.read_text())
        summary["document"] = verify_document_lifecycle(
            args.base_url, state, args.timeout_seconds
        )
    elif args.document:
        summary["document"] = run_document_lifecycle(
            args.base_url,
            args.document.expanduser().resolve(),
            args.timeout_seconds,
            args.query,
        )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
