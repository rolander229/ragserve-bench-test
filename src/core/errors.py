"""Stable domain errors shared across transport adapters."""


class RagbenchError(Exception):
    code = "internal_error"
    retryable = False


class DeadlineExceeded(RagbenchError):
    code = "deadline_exceeded"
    retryable = True


class StageTimeout(DeadlineExceeded):
    """Deadline exhaustion attributed to a concrete pipeline stage."""

    stage = "unknown"

    def __init__(self, message: str | None = None):
        if message is None:
            message = f"{self.stage} stage timed out"
        super().__init__(message)


class EmbeddingTimeout(StageTimeout):
    stage = "embedding"
    code = "embedding_timeout"


class RetrievalTimeout(StageTimeout):
    stage = "retrieval"
    code = "retrieval_timeout"


class GenerationTimeout(StageTimeout):
    stage = "generation"
    code = "generation_timeout"


class BackendUnavailable(RagbenchError):
    code = "backend_unavailable"
    retryable = True


class ResourceExhausted(RagbenchError):
    code = "resource_exhausted"
    retryable = True


class ModelError(RagbenchError):
    code = "model_error"


class StorageError(RagbenchError):
    code = "storage_error"
    retryable = True


class RequestCancelled(RagbenchError):
    code = "cancelled"


class JobLeaseLost(RagbenchError):
    code = "job_lease_lost"
    retryable = True

    def __init__(self, job_id: str):
        self.job_id = job_id
        super().__init__(f"Job lease was lost: {job_id}")


class InvalidArgument(RagbenchError):
    code = "invalid_argument"


class RerankInvalidArgument(InvalidArgument):
    code = "RERANK_INVALID_ARGUMENT"


class RerankModelUnavailable(BackendUnavailable):
    code = "RERANK_MODEL_UNAVAILABLE"


class RerankObjectNotFound(StorageError):
    code = "RERANK_OBJECT_NOT_FOUND"


class RerankTimeout(StageTimeout):
    stage = "rerank"
    code = "RERANK_TIMEOUT"


class RerankInternal(ModelError):
    code = "RERANK_INTERNAL"


class JobNotRetryable(RagbenchError):
    code = "job_not_retryable"

    def __init__(self, status: str):
        self.status = status
        super().__init__(f"Only failed or cancelled jobs can be retried; got {status}")


class JobNotCancellable(RagbenchError):
    code = "job_not_cancellable"

    def __init__(self, operation: str, status: str):
        self.operation = operation
        self.status = status
        super().__init__(
            f"Cannot cancel {operation} job after it entered {status}"
        )


class RemoteServiceError(RagbenchError):
    def __init__(self, code: str, message: str, retryable: bool = False):
        self.code = code
        self.retryable = retryable
        super().__init__(message)


class ActiveJobConflict(RagbenchError):
    code = "active_job_conflict"

    def __init__(self, current_operation: str, requested_operation: str):
        self.current_operation = current_operation
        self.requested_operation = requested_operation
        super().__init__(
            f"Document already has an active {current_operation} job; "
            f"cannot start {requested_operation}"
        )


class IdempotencyConflict(RagbenchError):
    code = "idempotency_conflict"

    def __init__(self, key: str):
        self.key = key
        super().__init__(
            "Idempotency key is already associated with another mutation"
        )
