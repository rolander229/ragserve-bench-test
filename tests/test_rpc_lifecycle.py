"""Tests for gRPC process lifecycle helpers."""

import asyncio
from unittest.mock import MagicMock

import pytest

from src.rpc.lifecycle import bind_insecure_port, maintain_heartbeat


def test_bind_insecure_port_returns_bound_port():
    server = MagicMock()
    server.add_insecure_port.return_value = 50051

    assert bind_insecure_port(server, "127.0.0.1:50051") == 50051
    server.add_insecure_port.assert_called_once_with("127.0.0.1:50051")


def test_bind_insecure_port_rejects_failed_binding():
    server = MagicMock()
    server.add_insecure_port.return_value = 0

    with pytest.raises(RuntimeError, match="127.0.0.1:50051"):
        bind_insecure_port(server, "127.0.0.1:50051")


@pytest.mark.asyncio
async def test_maintain_heartbeat_creates_and_removes_file(tmp_path):
    path = tmp_path / "worker.heartbeat"
    stop_requested = asyncio.Event()
    task = asyncio.create_task(
        maintain_heartbeat(str(path), stop_requested, interval_seconds=0.01)
    )

    await asyncio.sleep(0)
    assert path.is_file()
    stop_requested.set()
    await task

    assert not path.exists()
