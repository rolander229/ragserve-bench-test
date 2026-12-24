"""Execution context transport tests."""

from time import time

from src.core import ExecutionContext
from src.rpc.context import rpc_timeout, to_proto


def test_to_proto_preserves_context_identifiers_and_deadline():
    context = ExecutionContext.with_timeout(5_000)
    context.request_id = "request"
    context.trace_id = "trace"
    context.run_id = "run"
    context.pipeline_revision = "pipeline-v1"
    context.model_revision = "model-v2"
    context.project_id = "project"
    context.dataset_id = "dataset"

    message = to_proto(context)

    assert message.request_id == "request"
    assert message.trace_id == "trace"
    assert message.run_id == "run"
    assert message.pipeline_revision == "pipeline-v1"
    assert message.model_revision == "model-v2"
    assert message.project_id == "project"
    assert message.dataset_id == "dataset"
    assert int(time() * 1000) < message.deadline_unix_ms
    assert 0 < rpc_timeout(context) <= 5


def test_context_without_deadline_maps_to_unbounded_rpc():
    context = ExecutionContext()

    assert to_proto(context).deadline_unix_ms == 0
    assert rpc_timeout(context) is None
