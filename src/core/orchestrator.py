"""Protocol-neutral single-round query orchestration."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from time import perf_counter
from typing import Any

from .contracts import (
    Embedder,
    ExecutionContext,
    Generator,
    QueryInput,
    QueryResult,
    QueryStreamEvent,
    RetrievalPolicy,
    RetrievalResult,
    Retriever,
    Reranker,
    candidate_from_hit,
    weighted_rrf,
)
from .errors import (
    DeadlineExceeded,
    EmbeddingTimeout,
    GenerationTimeout,
    InvalidArgument,
    RequestCancelled,
    RetrievalTimeout,
    RerankTimeout,
)
from ..embedding.modality import VideoFrames
from .generation_media import build_generation_evidence


_STAGE_TIMEOUTS = {
    "embedding": EmbeddingTimeout,
    "retrieval": RetrievalTimeout,
    "reranking": RerankTimeout,
    "generation": GenerationTimeout,
}


def _candidate_content(candidate) -> str:
    value = candidate.metadata.get("content")
    if value is None:
        value = candidate.metadata.get("derived_text") or candidate.metadata.get("transcript") or candidate.metadata.get("caption")
    if value is None or not str(value).strip():
        return str(candidate.source or "")
    return str(value)


def _render_candidate_content(candidate) -> str:
    metadata = getattr(candidate, "metadata", {}) or {}
    sections: list[str] = []
    if metadata.get("caption"):
        sections.append(f"[caption] {metadata['caption']}")
    if metadata.get("transcript") or metadata.get("asr"):
        sections.append(
            f"[transcript] {metadata.get('transcript') or metadata.get('asr')}"
        )
    if metadata.get("ocr"):
        sections.append(f"[ocr] {metadata['ocr']}")
    derived = metadata.get("derived_text")
    if derived and not sections:
        sections.append(str(derived))
    content = metadata.get("content")
    if content and not sections:
        sections.append(str(content))
    return "\n".join(sections) or _candidate_content(candidate)


def _generation_query(query: Any, normalized: Any) -> str:
    """Text-only generation representation for multimodal queries."""
    if not isinstance(query, QueryInput) or not query.parts:
        return str(normalized)
    rendered: list[str] = []
    for part in query.parts:
        if part.kind == "text":
            rendered.append(str(part.value))
        else:
            label = part.filename or part.mime_type or part.kind
            rendered.append(f"[{part.kind} part: {label}]")
    return "\n".join(rendered)


def _embed_value_for_part(part: Any) -> Any:
    """Translate one query part into the value the embedder expects.

    Video parts already carry decoded frames here, and either shape — one frame
    or a sequence of them — would be classified as an image by every embedder.
    Wrapping in :class:`VideoFrames` is what keeps the query on the video
    replica, and it also preserves the frame sequence the model needs
    (``T > temporal_factor``).
    """
    if getattr(part, "kind", None) == "video":
        value = part.value
        if isinstance(value, VideoFrames):
            return value
        if isinstance(value, (tuple, list)):
            return VideoFrames(value)
        return VideoFrames((value,))
    return part.value


def _supports_execution_context(method: Any) -> bool:
    """Return whether an adapter method accepts the optional context kwarg."""
    try:
        parameters = inspect.signature(method).parameters
        return "execution_context" in parameters or "context" in parameters
    except (TypeError, ValueError):
        return False


def _invoke_generator(method: Any, execution: ExecutionContext, **kwargs):
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    images = kwargs.get("image_urls")
    if images and "image_urls" not in parameters and not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    ):
        raise InvalidArgument("Generation backend does not support image inputs")
    if not images:
        kwargs.pop("image_urls", None)
    if "execution_context" in parameters:
        kwargs["execution_context"] = execution
    return method(**kwargs)


def _invoke_stage(method: Any, execution: ExecutionContext, *args, **kwargs):
    """Invoke an adapter while opting into the context-aware contract.

    Existing third-party adapters commonly implement the original positional
    protocol.  Passing the context only when the method advertises it keeps
    those adapters compatible while allowing newer implementations to observe
    cancellation and the shared deadline directly.
    """
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "execution_context" in parameters:
        kwargs["execution_context"] = execution
    elif "context" in parameters:
        kwargs["context"] = execution
    return method(*args, **kwargs)


def candidate_marker(candidate: Any) -> str:
    """Bracketed provenance marker for one candidate in a joined prompt.

    Shared by the single-round context and the multi-hop context so both render
    the same ``id``/``source``/media positions for a given candidate.
    """
    metadata = getattr(candidate, "metadata", None) or {}
    marker = (
        f"[candidate id={candidate.id} source={candidate.source} "
        f"modality={candidate.modality}"
    )
    if metadata.get("page") is not None:
        marker += f" page={metadata['page']}"
    if metadata.get("segment_id") is not None:
        marker += f" segment_id={metadata['segment_id']}"
    if metadata.get("start_seconds") is not None:
        marker += (
            f" start={metadata['start_seconds']}"
            f" end={metadata.get('end_seconds')}"
        )
    return f"{marker}]"


def assemble_context(
    candidates: Iterable[Any],
    *,
    max_chars: int = 12_000,
) -> str:
    """Build deterministic, bounded context from candidate records."""
    if max_chars < 0:
        raise InvalidArgument("context_max_chars must not be negative")
    seen_ids: set[Any] = set()
    seen_content: set[str] = set()
    records: list[tuple[Any, str]] = []
    for candidate in candidates:
        identifier = getattr(candidate, "id", None)
        if identifier in seen_ids:
            continue
        if identifier is not None:
            seen_ids.add(identifier)
        content = _render_candidate_content(candidate)
        normalized = " ".join(content.split())
        if not normalized or normalized in seen_content:
            continue
        seen_content.add(normalized)
        records.append((candidate, content))

    # A single source is already unambiguous and keeps the compact legacy
    # prompt shape.  Markers become useful once multiple sources are joined.
    parts = []
    for candidate, content in records:
        if len(records) == 1:
            parts.append(content)
            continue
        parts.append(f"{candidate_marker(candidate)}\n{content}")

    if not parts or max_chars == 0:
        return ""
    result_parts: list[str] = []
    remaining = max_chars
    for part in parts:
        separator = "\n\n" if result_parts else ""
        available = remaining - len(separator)
        if available <= 0:
            break
        if len(part) > available:
            result_parts.append(separator + part[:available])
            break
        result_parts.append(separator + part)
        remaining -= len(separator) + len(part)
    return "".join(result_parts)


class PromptBuilder:
    """Build bounded text-only generation context from multimodal candidates."""

    def __init__(self, context_max_chars: int = 12_000):
        if isinstance(context_max_chars, bool) or not isinstance(context_max_chars, int):
            raise InvalidArgument("context_max_chars must be an integer")
        if context_max_chars < 0:
            raise InvalidArgument("context_max_chars must not be negative")
        self.context_max_chars = context_max_chars

    def build(self, candidates: Iterable[Any], *, max_chars: int | None = None) -> str:
        return assemble_context(
            candidates,
            max_chars=self.context_max_chars if max_chars is None else max_chars,
        )

    __call__ = build


class QueryOrchestrator:
    """Execute normalize, embedding, retrieval, rerank and generation stages."""

    def __init__(
        self,
        embedder: Embedder,
        retriever: Retriever,
        generator: Generator,
        reranker: Reranker | None = None,
        reranker_candidate_k: int = 10,
        *,
        context_max_chars: int = 12_000,
        policy: RetrievalPolicy | None = None,
        rrf_k0: int = 60,
        rrf_fusion_weight: float = 2.0,
        generation_enable_vision: bool = False,
        visual_loader: Any = None,
    ):
        if reranker_candidate_k < 1:
            raise ValueError("reranker_candidate_k must be positive")
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.generation_enable_vision = generation_enable_vision
        self.visual_loader = visual_loader
        self.reranker = reranker
        self.reranker_candidate_k = reranker_candidate_k
        self.context_max_chars = context_max_chars
        self.policy = policy
        self.rrf_k0 = rrf_k0
        self.rrf_fusion_weight = rrf_fusion_weight
        self.prompt_builder = PromptBuilder(context_max_chars)

    @staticmethod
    def _normalize_query(query: Any) -> Any:
        if isinstance(query, QueryInput):
            if query.parts:
                return tuple(part.value for part in query.parts)
            return query.value
        return QueryInput.normalize(query).value

    def _policy(
        self,
        *,
        top_k: int,
        modality_filter: str | None,
        policy: RetrievalPolicy | None = None,
    ) -> RetrievalPolicy:
        selected = policy or self.policy
        if selected is not None:
            if top_k == 10 and selected.top_k != 10:
                top_k = selected.top_k
            if top_k != 10 and top_k != selected.top_k:
                selected = RetrievalPolicy(
                    top_k=top_k,
                    candidate_k=selected.candidate_k,
                    modality_filter=(
                        modality_filter
                        if modality_filter is not None
                        else selected.modality_filter
                    ),
                    context_max_chars=selected.context_max_chars,
                )
            elif modality_filter is not None and modality_filter != selected.modality_filter:
                selected = RetrievalPolicy(
                    top_k=selected.top_k,
                    candidate_k=selected.candidate_k,
                    modality_filter=modality_filter,
                    context_max_chars=selected.context_max_chars,
                )
            return selected
        candidate_k = self.reranker_candidate_k if self.reranker else top_k
        if self.reranker is not None and top_k > candidate_k:
            raise InvalidArgument(
                f"top_k must not exceed candidate_k ({candidate_k})"
            )
        return RetrievalPolicy(
            top_k=top_k,
            candidate_k=candidate_k,
            modality_filter=modality_filter,
            context_max_chars=self.context_max_chars,
        )

    async def _run_stage(
        self,
        execution: ExecutionContext,
        stage: str,
        operation: Callable[[], Awaitable[Any]],
    ) -> Any:
        started = perf_counter()
        try:
            execution.ensure_active()
            remaining = execution.remaining_seconds()
            awaitable = operation()
            if remaining is None:
                value = await awaitable
            else:
                value = await asyncio.wait_for(awaitable, timeout=remaining)
        except asyncio.TimeoutError as exc:
            timeout_type = _STAGE_TIMEOUTS.get(stage, GenerationTimeout)
            error = timeout_type()
            execution.record_stage(
                stage,
                elapsed_ms=(perf_counter() - started) * 1000,
                error=error,
            )
            raise error from exc
        except DeadlineExceeded as exc:
            # A shared deadline can expire immediately before an adapter is
            # invoked or immediately after it returns.  Preserve the concrete
            # stage code so callers can distinguish where the budget ended.
            timeout_type = _STAGE_TIMEOUTS.get(stage, GenerationTimeout)
            error = exc if isinstance(exc, timeout_type) else timeout_type(str(exc))
            execution.record_stage(
                stage,
                elapsed_ms=(perf_counter() - started) * 1000,
                error=error,
            )
            raise error from exc
        except asyncio.CancelledError:
            execution.cancel()
            error = RequestCancelled("Query was cancelled")
            execution.record_stage(
                stage,
                elapsed_ms=(perf_counter() - started) * 1000,
                error=error,
            )
            raise
        except Exception as exc:
            execution.record_stage(
                stage,
                elapsed_ms=(perf_counter() - started) * 1000,
                error=exc,
            )
            raise
        try:
            execution.ensure_active()
        except DeadlineExceeded as exc:
            timeout_type = _STAGE_TIMEOUTS.get(stage, GenerationTimeout)
            error = exc if isinstance(exc, timeout_type) else timeout_type(str(exc))
            execution.record_stage(
                stage,
                elapsed_ms=(perf_counter() - started) * 1000,
                error=error,
            )
            raise error from exc
        execution.record_stage(
            stage,
            value=value,
            elapsed_ms=(perf_counter() - started) * 1000,
        )
        return value

    async def execute(
        self,
        query: Any,
        *,
        top_k: int = 10,
        modality_filter: str | None = None,
        context: ExecutionContext | None = None,
        policy: RetrievalPolicy | None = None,
    ) -> QueryResult:
        total_started = perf_counter()
        normalized = self._normalize_query(query)
        generation_query = _generation_query(query, normalized)
        retrieval = await self.retrieve(
            query,
            top_k=top_k,
            modality_filter=modality_filter,
            context=context,
            policy=policy,
        )
        execution = retrieval.context
        generated = await self._run_stage(
            execution,
            "generation",
            lambda: self._generate_with_evidence(
                execution, query, retrieval.citations, generation_query,
                retrieval.assembled_context,
            ),
        )
        execution.timings_ms["total"] = (perf_counter() - total_started) * 1000
        return QueryResult(
            context=execution,
            answer=generated.answer,
            model=generated.model,
            candidates=retrieval.candidates,
            citations=retrieval.citations,
            usage=generated.usage,
        )

    async def _generation_inputs(self, execution, query, candidates, context):
        if not self.generation_enable_vision:
            return {"context": context}
        execution.ensure_active()
        started = perf_counter()
        try:
            preparation = asyncio.to_thread(
                build_generation_evidence, query, candidates, context, self.visual_loader
            )
            remaining = execution.remaining_seconds()
            if remaining is None:
                evidence = await preparation
            else:
                evidence = await asyncio.wait_for(preparation, timeout=remaining)
            execution.ensure_active()
        except asyncio.TimeoutError as exc:
            error = GenerationTimeout("Generation image preparation timed out")
            execution.record_backend("generation.media", elapsed_ms=(perf_counter() - started) * 1000, error=error)
            raise error from exc
        except asyncio.CancelledError:
            execution.record_backend("generation.media", elapsed_ms=(perf_counter() - started) * 1000,
                                     error=RequestCancelled("Generation image preparation was cancelled"))
            raise
        except Exception as exc:
            execution.record_backend("generation.media", elapsed_ms=(perf_counter() - started) * 1000, error=exc)
            raise
        execution.record_backend("generation.media", elapsed_ms=(perf_counter() - started) * 1000)
        return {"context": evidence.context, "image_urls": evidence.image_urls}

    async def _generate_with_evidence(self, execution, query, candidates, generation_query, context):
        inputs = await self._generation_inputs(execution, query, candidates, context)
        return await _invoke_generator(self.generator.generate, execution,
                                       query=generation_query, **inputs)

    async def retrieve(
        self,
        query: Any,
        *,
        top_k: int = 10,
        modality_filter: str | None = None,
        context: ExecutionContext | None = None,
        policy: RetrievalPolicy | None = None,
    ) -> RetrievalResult:
        execution = context or ExecutionContext()
        input_contract = query if isinstance(query, QueryInput) else None
        normalized = self._normalize_query(query)
        selected_policy = self._policy(
            top_k=top_k, modality_filter=modality_filter, policy=policy
        )
        # 视频 part 已经被这一层解码成一张代表帧，但一张裸的 PIL 帧会被当成图片
        # 落到 image 副本上；显式包成 VideoFrames 才会走 video 副本并按
        # ``(T,H,W,3)`` 编码。融合项里不能混视频，所以两者分开成不同的路由输入。
        part_values = (
            [_embed_value_for_part(part) for part in input_contract.parts]
            if input_contract and input_contract.parts
            else None
        )
        primary_inputs: list[Any] = [normalized]
        if part_values is not None:
            fused_values = [
                value for value in part_values
                if not isinstance(value, VideoFrames)
            ]
            primary_inputs = (
                [tuple(fused_values)] if fused_values else []
            ) + [
                value for value in part_values if isinstance(value, VideoFrames)
            ]
        vectors = await self._run_stage(
            execution,
            "embedding",
            lambda: _invoke_stage(
                self.embedder.encode_queries, execution,
                primary_inputs,
            ),
        )
        if vectors is None or len(vectors) == 0:
            raise InvalidArgument("Embedding service returned no vectors")
        query_embedding = vectors[0]
        filter_expr = (
            f'modality == "{selected_policy.modality_filter}"'
            if selected_policy.modality_filter
            else None
        )
        # Every route retrieves the configured candidate pool.  Reranking is
        # optional; candidate_k must not silently collapse to top_k when it is
        # used for recall-only queries.
        retrieval_k = selected_policy.candidate_k
        rankings = {"fusion": await self._run_stage(
            execution, "retrieval", lambda: _invoke_stage(
                self.retriever.search, execution, query_embedding,
                top_k=retrieval_k, filter_expr=filter_expr))}
        if input_contract and input_contract.parts and len(input_contract.parts) > 1:
            try:
                part_vectors = await self._run_stage(
                    execution, "embedding", lambda: _invoke_stage(
                        self.embedder.encode_queries, execution, part_values))
                for index, vector in enumerate(part_vectors or []):
                    try:
                        rankings[f"part_{index}"] = await self._run_stage(
                            execution, "retrieval", lambda v=vector: _invoke_stage(
                                self.retriever.search, execution, v,
                                top_k=retrieval_k, filter_expr=filter_expr))
                    except Exception as exc:
                        execution.backend_errors.append({"operation": f"retrieval.part_{index}", "code": getattr(exc, "code", "internal_error"), "retryable": bool(getattr(exc, "retryable", False))})
            except Exception as exc:
                execution.backend_errors.append({"operation": "embedding.parts", "code": getattr(exc, "code", "internal_error"), "retryable": bool(getattr(exc, "retryable", False))})
        hits = weighted_rrf(
            {route: [candidate_from_hit(hit) for hit in route_hits] for route, route_hits in rankings.items()},
            {"fusion": self.rrf_fusion_weight}, k0=self.rrf_k0, limit=retrieval_k,
        )
        # Keep the vector-retrieved pool separate from the final citations.
        # Rerankers commonly return only ``top_k`` items; replacing the pool
        # here made the public ``candidates`` field silently lose the
        # candidate_k records that were actually retrieved.
        candidates = list(hits or [])
        citations = candidates[: selected_policy.top_k]
        if self.reranker is not None and candidates:
            multimodal_method = getattr(self.reranker, "rerank_multimodal", None)
            # Some test doubles expose arbitrary attributes as MagicMocks;
            # only select the optional multimodal entry point when it is an
            # actual async method. Legacy rerankers continue through rerank.
            rerank_method = (
                multimodal_method
                if callable(multimodal_method)
                and inspect.iscoroutinefunction(multimodal_method)
                else self.reranker.rerank
            )
            rerank_query = input_contract if input_contract is not None else normalized
            rerank_candidates = candidates
            skipped_candidates = []
            if input_contract is not None and not hasattr(self.reranker, "rerank_multimodal"):
                from src.reranker.projector import RerankInputProjector
                projected = RerankInputProjector().project(input_contract, candidates)
                rerank_query = projected.query
                rerank_candidates = projected.candidates
                skipped_candidates = [c for c in candidates if c not in rerank_candidates]
            if rerank_candidates:
                ranked = await self._run_stage(
                    execution,
                    "reranking",
                    lambda: _invoke_stage(
                        rerank_method,
                        execution,
                        rerank_query,
                        rerank_candidates,
                        min(selected_policy.top_k, len(rerank_candidates)),
                    ),
                )
            else:
                ranked = []
            citations = list(ranked or []) + skipped_candidates
            citations = citations[: selected_policy.top_k]
        assembled_context = self.prompt_builder.build(
            citations, max_chars=selected_policy.context_max_chars
        )
        return RetrievalResult(
            context=execution,
            candidates=candidates,
            citations=citations,
            assembled_context=assembled_context,
        )

    async def stream(
        self,
        query: Any,
        *,
        top_k: int = 10,
        modality_filter: str | None = None,
        context: ExecutionContext | None = None,
        policy: RetrievalPolicy | None = None,
    ) -> AsyncIterator[QueryStreamEvent]:
        """Execute retrieval and generation as protocol-neutral events."""
        total_started = perf_counter()
        normalized = self._normalize_query(query)
        retrieval = await self.retrieve(
            query,
            top_k=top_k,
            modality_filter=modality_filter,
            context=context,
            policy=policy,
        )
        execution = retrieval.context
        yield QueryStreamEvent(
            kind="citations", context=execution, candidates=retrieval.citations
        )

        stage_started = perf_counter()
        iterator = None
        try:
            execution.ensure_active()
            inputs = await self._generation_inputs(
                execution, query, retrieval.citations, retrieval.assembled_context
            )
            stream_method = getattr(self.generator, "stream", None)
            if callable(stream_method):
                stream = _invoke_generator(
                    stream_method,
                    execution,
                    query=_generation_query(query, normalized),
                    **inputs,
                )
                iterator = stream.__aiter__()
                while True:
                    execution.ensure_active()
                    try:
                        remaining = execution.remaining_seconds()
                        if remaining is None:
                            token = await iterator.__anext__()
                        else:
                            token = await asyncio.wait_for(
                                iterator.__anext__(), timeout=remaining
                            )
                    except StopAsyncIteration:
                        break
                    yield QueryStreamEvent(
                        kind="token", context=execution, text=token
                    )
            else:
                generated = await self._run_stage(
                    execution,
                    "generation",
                    lambda: _invoke_generator(
                        self.generator.generate,
                        execution,
                        query=_generation_query(query, normalized),
                        **inputs,
                    ),
                )
                yield QueryStreamEvent(
                    kind="token", context=execution, text=generated.answer
                )
        except asyncio.TimeoutError as exc:
            error = GenerationTimeout()
            execution.record_stage(
                "generation",
                elapsed_ms=(perf_counter() - stage_started) * 1000,
                error=error,
            )
            raise error from exc
        except Exception as exc:
            # Deadline exhaustion can be raised by ``ensure_active`` between
            # streamed tokens.  Attribute it to generation just as an
            # ``asyncio.wait_for`` timeout is attributed.
            from .errors import DeadlineExceeded

            if isinstance(exc, DeadlineExceeded) and not isinstance(
                exc, GenerationTimeout
            ):
                error = GenerationTimeout(str(exc))
                execution.record_stage(
                    "generation",
                    elapsed_ms=(perf_counter() - stage_started) * 1000,
                    error=error,
                )
                raise error from exc
            execution.record_stage(
                "generation",
                elapsed_ms=(perf_counter() - stage_started) * 1000,
                error=exc,
            )
            raise
        except asyncio.CancelledError:
            # Let request owners propagate cancellation to their downstream
            # adapters while still allowing the generator to be closed below.
            execution.cancel()
            execution.record_stage(
                "generation",
                elapsed_ms=(perf_counter() - stage_started) * 1000,
                error=RequestCancelled("Query was cancelled"),
            )
            raise
        finally:
            # A disconnect can interrupt ``__anext__`` before the normal loop
            # reaches its close call.  Always close the iterator so an HTTP
            # response or gRPC stream is not left alive.
            if iterator is not None:
                close_stream = getattr(iterator, "aclose", None)
                if close_stream is not None:
                    try:
                        await close_stream()
                    except Exception:
                        # Preserve the original query/cancellation outcome;
                        # cleanup errors are reflected by the adapter logs.
                        pass
        execution.record_stage(
            "generation", elapsed_ms=(perf_counter() - stage_started) * 1000
        )
        execution.timings_ms["total"] = (perf_counter() - total_started) * 1000
        yield QueryStreamEvent(kind="done", context=execution)
