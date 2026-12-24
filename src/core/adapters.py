"""Local adapters implementing asynchronous core service protocols."""

from __future__ import annotations

import asyncio
import inspect
from time import perf_counter
from typing import Any

from .contracts import ExecutionContext


def _invoke_with_context(method, execution: ExecutionContext | None, *args, **kwargs):
    """Pass execution metadata only to adapters that explicitly advertise it."""
    if execution is not None:
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "execution_context" in parameters:
            kwargs["execution_context"] = execution
        elif "context" in parameters:
            kwargs["context"] = execution
    return method(*args, **kwargs)


class LocalEmbedderAdapter:
    def __init__(self, service: Any, context: ExecutionContext | None = None):
        self.service = service
        self.context = context

    async def encode_queries(
        self,
        inputs: list[Any],
        *,
        execution_context: ExecutionContext | None = None,
    ) -> Any:
        execution = execution_context or self.context
        started = perf_counter()
        try:
            if execution is not None:
                execution.ensure_active()
            result = await asyncio.to_thread(
                _invoke_with_context,
                self.service.encode_queries,
                execution,
                inputs,
            )
            if execution is not None:
                execution.record_backend(
                    "embedding.local",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            return result
        except asyncio.CancelledError:
            if execution is not None:
                execution.cancel()
                execution.record_backend(
                    "embedding.local",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            raise
        except Exception as exc:
            if execution is not None:
                execution.record_backend(
                    "embedding.local",
                    elapsed_ms=(perf_counter() - started) * 1000,
                    error=exc,
                )
            raise


class LocalRetrieverAdapter:
    def __init__(self, store: Any, context: ExecutionContext | None = None):
        self.store = store
        self.context = context

    async def search(
        self,
        query_embedding: Any,
        top_k: int = 10,
        filter_expr: str | None = None,
        *,
        execution_context: ExecutionContext | None = None,
    ) -> list[dict[str, Any]]:
        execution = execution_context or self.context
        started = perf_counter()
        try:
            if execution is not None:
                execution.ensure_active()
            result = await asyncio.to_thread(
                _invoke_with_context,
                self.store.search,
                execution,
                query_embedding,
                top_k,
                filter_expr,
            )
            if execution is not None:
                execution.record_backend(
                    "retrieval.local",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            return result
        except asyncio.CancelledError:
            if execution is not None:
                execution.cancel()
                execution.record_backend(
                    "retrieval.local",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            raise
        except Exception as exc:
            if execution is not None:
                execution.record_backend(
                    "retrieval.local",
                    elapsed_ms=(perf_counter() - started) * 1000,
                    error=exc,
                )
            raise
