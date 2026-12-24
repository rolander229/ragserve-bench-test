#!/usr/bin/env python3
"""Serve the RAGBench web console against a remote gateway.

The console is a static page that talks to the gateway through its own
origin, so this launcher serves ``src/serving/static/index.html`` and proxies
every other path (``/api``, ``/docs``, ``/openapi.json``, ...) to the gateway.
Point ``--target`` at a ``kubectl port-forward`` tunnel to use the console
without rebuilding or redeploying the gateway image.

Usage:
    python scripts/serve_webui.py
    python scripts/serve_webui.py --target http://127.0.0.1:18001 --port 8090
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_FILE = PROJECT_ROOT / "src" / "serving" / "static" / "index.html"
HOP_BY_HOP_HEADERS = {
    "connection",
    "content-encoding",
    "content-length",
    "keep-alive",
    "proxy-connection",
    "transfer-encoding",
    "upgrade",
}

# ``urllib`` picks up the system proxy configuration on macOS and Windows, so a
# request to a local tunnel (for example 127.0.0.1:18001) can be sent to a
# corporate/personal proxy instead, which answers 503. Always talk to the
# gateway directly.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Endpoints added together with the console. Older gateway images do not have
# them yet, so when enabled the launcher reads the same data straight from
# PostgreSQL (through a ``kubectl port-forward``) instead of proxying.
DATABASE_FALLBACK_PATHS = {
    "/api/v1/documents",
    "/api/v1/jobs",
}
FALLBACK_STATUS_CODES = {404, 405}


class ConsoleHandler(BaseHTTPRequestHandler):
    server_version = "ragbench-webui"
    protocol_version = "HTTP/1.1"
    target = "http://127.0.0.1:18001"
    timeout_seconds = 120.0
    repository = None

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def log_message(self, message: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), message % args))

    def _dispatch(self, method: str) -> None:
        path = self.path.split("?", 1)[0]
        if path in {"/", "/ui", "/ui/", "/index.html"}:
            self._serve_index(method)
            return
        self._proxy(method)

    def _serve_index(self, method: str) -> None:
        try:
            payload = INDEX_FILE.read_bytes()
        except OSError as exc:  # pragma: no cover - only on broken checkouts
            self.send_error(500, "cannot read console asset: %s" % exc)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if method != "HEAD":
            self.wfile.write(payload)

    def _proxy(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in HOP_BY_HOP_HEADERS
            and key.lower() not in {"host", "accept-encoding"}
        }
        url = self.target.rstrip("/") + self.path
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with _OPENER.open(request, timeout=self.timeout_seconds) as response:
                self._relay(response.status, response.headers.items(), response.read(), method)
        except urllib.error.HTTPError as exc:
            if exc.code in FALLBACK_STATUS_CODES and self._serve_from_database(method):
                return
            self._relay(exc.code, exc.headers.items(), exc.read(), method)
        except Exception as exc:  # connection refused, DNS failure, timeout...
            self.send_error(502, "gateway unreachable (%s): %s" % (self.target, exc))

    def _serve_from_database(self, method: str) -> bool:
        """Answer listing requests from PostgreSQL when the gateway cannot."""
        if self.repository is None or method != "GET":
            return False
        path, _, raw_query = self.path.partition("?")
        if path not in DATABASE_FALLBACK_PATHS:
            return False
        query = parse_qs(raw_query)
        limit = min(int(query.get("limit", ["50"])[0]), 200)
        status = (query.get("status", [None])[0]) or None
        try:
            if path == "/api/v1/documents":
                documents = self.repository.list_documents(limit=limit, status=status)
                payload = {
                    "documents": [_document_payload(item) for item in documents],
                    "total": len(documents),
                }
            else:
                jobs = self.repository.list_jobs(
                    limit=limit,
                    status=status,
                    document_id=(query.get("document_id", [None])[0]) or None,
                )
                payload = {"jobs": [_job_payload(item) for item in jobs], "total": len(jobs)}
        except Exception as exc:
            self.send_error(500, "database fallback failed: %s" % exc)
            return True
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-RAGBench-Source", "postgres-fallback")
        self.end_headers()
        self.wfile.write(body)
        return True

    def _relay(self, status: int, header_items, payload: bytes, method: str) -> None:
        self.send_response(status)
        for key, value in header_items:
            if key.lower() in HOP_BY_HOP_HEADERS:
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if method != "HEAD":
            self.wfile.write(payload)


def _document_payload(document) -> dict:
    return {
        "document_id": document.id,
        "filename": document.filename,
        "object_key": document.object_key,
        "checksum": document.checksum,
        "status": document.status,
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


def _job_payload(job) -> dict:
    return {
        "job_id": job.id,
        "document_id": job.document_id,
        "status": job.status,
        "chunks": job.chunks,
        "error": job.error,
        "stage": job.stage,
        "attempt": job.attempt,
        "error_code": job.error_code,
        "document_filename": job.document_filename,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def _read_dsn_from_secret(reference: str, host: str, port: int) -> str:
    """Read the ``dsn`` key of a Kubernetes secret and retarget host/port."""
    namespace, _, name = reference.partition("/")
    if not namespace or not name:
        raise SystemExit("--dsn-secret must look like <namespace>/<secret-name>")
    result = subprocess.run(
        ["kubectl", "get", "secret", "-n", namespace, name, "-o", "jsonpath={.data.dsn}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit("cannot read secret %s: %s" % (reference, result.stderr.strip()))
    dsn = base64.b64decode(result.stdout.strip()).decode("utf-8")
    parts = urlsplit(dsn)
    credentials = parts.netloc.rpartition("@")[0]
    host_port = "%s:%d" % (host, port)
    netloc = "%s@%s" % (credentials, host_port) if credentials else host_port
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the RAGBench web console")
    parser.add_argument(
        "--target",
        default="http://127.0.0.1:18001",
        help="Gateway base URL (default: %(default)s)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8090, help="Bind port")
    parser.add_argument("--open", action="store_true", help="Open a browser tab")
    parser.add_argument(
        "--dsn",
        default=None,
        help="PostgreSQL DSN used to answer listings when the gateway image "
        "predates the document/job list endpoints",
    )
    parser.add_argument(
        "--dsn-secret",
        default=None,
        help="Read the DSN from this Kubernetes secret instead of --dsn "
        "(<namespace>/<secret-name>)",
    )
    parser.add_argument(
        "--dsn-host", default="127.0.0.1", help="Host for --dsn-secret (default: %(default)s)"
    )
    parser.add_argument(
        "--dsn-port", type=int, default=15432, help="Port for --dsn-secret (default: %(default)s)"
    )
    args = parser.parse_args()

    if not INDEX_FILE.is_file():
        raise SystemExit("console asset not found: %s" % INDEX_FILE)

    dsn = args.dsn
    if args.dsn_secret:
        dsn = _read_dsn_from_secret(args.dsn_secret, args.dsn_host, args.dsn_port)
    if dsn:
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.storage.postgres import PostgresMetadataRepository

        repository = PostgresMetadataRepository(dsn)
        if not repository.is_ready():
            raise SystemExit("postgres fallback is not reachable; check the port-forward")
        ConsoleHandler.repository = repository

    ConsoleHandler.target = args.target.rstrip("/")
    server = ThreadingHTTPServer((args.host, args.port), ConsoleHandler)
    url = "http://%s:%d/ui" % ("127.0.0.1" if args.host == "0.0.0.0" else args.host, args.port)
    print("RAGBench console  ->  %s" % url)
    print("proxying /api  ->  %s" % ConsoleHandler.target)
    proxies = urllib.request.getproxies()
    if proxies:
        print("system proxy %s detected; the gateway link bypasses it" % proxies)
    if ConsoleHandler.repository is not None:
        print("database fallback on: %s" % dsn.split("@")[-1])
    print("Ctrl-C to stop")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
