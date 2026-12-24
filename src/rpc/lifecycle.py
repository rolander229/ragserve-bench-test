"""Signal-aware lifecycle helpers for gRPC services."""

from __future__ import annotations

import asyncio
import signal
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import grpc


def bind_insecure_port(server: grpc.aio.Server, address: str) -> int:
    """Bind a gRPC server or fail before entering its run loop."""
    port = server.add_insecure_port(address)
    if port == 0:
        raise RuntimeError(f"Failed to bind gRPC server to {address}")
    return port


async def maintain_heartbeat(
    path: str, stop_requested: asyncio.Event, *, interval_seconds: float = 5
) -> None:
    """Refresh a process heartbeat until shutdown is requested."""
    heartbeat = Path(path)
    heartbeat.parent.mkdir(parents=True, exist_ok=True)
    try:
        while not stop_requested.is_set():
            heartbeat.touch()
            try:
                await asyncio.wait_for(
                    stop_requested.wait(), timeout=interval_seconds
                )
            except asyncio.TimeoutError:
                pass
    finally:
        heartbeat.unlink(missing_ok=True)


@asynccontextmanager
async def shutdown_event() -> AsyncIterator[asyncio.Event]:
    """Yield an event set by SIGINT or SIGTERM on supported event loops."""
    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    installed_signals: list[signal.Signals] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, event.set)
        except (NotImplementedError, RuntimeError):
            continue
        installed_signals.append(signum)
    try:
        yield event
    finally:
        for signum in installed_signals:
            loop.remove_signal_handler(signum)


async def serve_until_stopped(
    server: grpc.aio.Server, *, grace_seconds: float = 10
) -> None:
    """Start a server and stop it cleanly on SIGINT or SIGTERM."""
    await server.start()
    async with shutdown_event() as stop_requested:
        try:
            await stop_requested.wait()
        finally:
            try:
                await server.stop(grace_seconds)
            finally:
                for servicer in getattr(
                    server, "ragbench_managed_servicers", []
                ):
                    await servicer.close()
