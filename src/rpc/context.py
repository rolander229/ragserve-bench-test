"""Execution context conversion at the gRPC boundary."""

from __future__ import annotations

import inspect
from time import monotonic, time

from src.core.contracts import ExecutionContext

from .generated.ragbench.v1 import services_pb2


def to_proto(context: ExecutionContext) -> services_pb2.ExecutionContext:
    deadline_unix_ms = 0
    if context.deadline_at is not None:
        remaining = max(0.0, context.deadline_at - monotonic())
        deadline_unix_ms = int((time() + remaining) * 1000)
    return services_pb2.ExecutionContext(
        request_id=context.request_id,
        trace_id=context.trace_id,
        run_id=context.run_id,
        deadline_unix_ms=deadline_unix_ms,
        pipeline_revision=context.pipeline_revision,
        model_revision=context.model_revision,
        project_id=context.project_id,
        dataset_id=context.dataset_id,
    )


def rpc_timeout(context: ExecutionContext) -> float | None:
    if context.deadline_at is None:
        return None
    return max(0.001, context.deadline_at - monotonic())


def from_proto(message, grpc_context=None) -> ExecutionContext:
    """Restore an execution context at a gRPC server boundary.

    The protobuf deadline is an absolute wall-clock value.  It is converted
    to the local monotonic clock and intersected with the transport deadline,
    so a client cannot accidentally extend the server's remaining budget.
    """

    deadline_at = None
    deadline_unix_ms = int(getattr(message, "deadline_unix_ms", 0) or 0)
    if deadline_unix_ms > 0:
        deadline_at = monotonic() + max(
            0.0, deadline_unix_ms / 1000 - time()
        )
    if grpc_context is not None:
        try:
            time_remaining_method = getattr(grpc_context, "time_remaining")
            if inspect.iscoroutinefunction(time_remaining_method):
                transport_remaining = None
            else:
                transport_remaining = time_remaining_method()
                if inspect.isawaitable(transport_remaining):
                    transport_remaining.close()
                    transport_remaining = None
        except (AttributeError, TypeError):
            transport_remaining = None
        if isinstance(transport_remaining, (int, float)):
            transport_deadline = monotonic() + max(0.0, transport_remaining)
            deadline_at = (
                transport_deadline
                if deadline_at is None
                else min(deadline_at, transport_deadline)
            )
    defaults = ExecutionContext()
    return ExecutionContext(
        request_id=getattr(message, "request_id", "") or defaults.request_id,
        trace_id=getattr(message, "trace_id", "") or defaults.trace_id,
        run_id=getattr(message, "run_id", "") or "",
        pipeline_revision=getattr(message, "pipeline_revision", "") or "",
        model_revision=getattr(message, "model_revision", "") or "",
        project_id=getattr(message, "project_id", "") or "",
        dataset_id=getattr(message, "dataset_id", "") or "",
        deadline_at=deadline_at,
    )
