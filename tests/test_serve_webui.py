"""Regression tests for the standalone web console launcher."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request

from scripts import serve_webui


class _Upstream(BaseHTTPRequestHandler):
    """Stub gateway that echoes the path and body it received."""

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        payload = json.dumps(
            {"path": self.path, "echo": body.decode("utf-8")}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # keep test output quiet
        pass


def test_relay_is_a_console_handler_method():
    """``_relay`` must live on ConsoleHandler, not nested inside a helper."""
    assert callable(getattr(serve_webui.ConsoleHandler, "_relay", None))


def test_console_proxies_post_body_to_the_gateway():
    """A POST body must survive the console's proxy hop to the gateway."""
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    previous_target = serve_webui.ConsoleHandler.target
    serve_webui.ConsoleHandler.target = "http://127.0.0.1:%d" % upstream.server_address[1]
    console = ThreadingHTTPServer(("127.0.0.1", 0), serve_webui.ConsoleHandler)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    threading.Thread(target=console.serve_forever, daemon=True).start()
    try:
        request = Request(
            "http://127.0.0.1:%d/api/v1/queries" % console.server_address[1],
            data=b'{"query":"hi"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with serve_webui._OPENER.open(request, timeout=5) as response:
            assert response.status == 200
            body = json.loads(response.read())
        assert body["path"] == "/api/v1/queries"
        assert body["echo"] == '{"query":"hi"}'
    finally:
        console.shutdown()
        upstream.shutdown()
        serve_webui.ConsoleHandler.target = previous_target
