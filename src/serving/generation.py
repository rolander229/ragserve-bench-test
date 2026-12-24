"""Generation adapters used by the query orchestrator."""

from __future__ import annotations

import json
import asyncio
import hashlib
from collections.abc import AsyncIterator
from time import perf_counter

import httpx

from src.core.contracts import GenerationResult, Generator
from src.core.errors import (
    BackendUnavailable,
    DeadlineExceeded,
    InvalidArgument,
    ModelError,
    ResourceExhausted,
)

GenerationAdapter = Generator


class DeterministicGenerationAdapter:
    """Small, offline generation backend for reproducible benchmark runs.

    This adapter deliberately does not attempt to answer a question.  It
    provides a stable response envelope and a bounded fingerprint of the
    request, which lets benchmark runs measure the generation stage without
    network, credentials, model downloads, or provider-side variability.
    """

    def __init__(self, model: str = "deterministic-test-v1") -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("deterministic generation model must not be empty")
        self.model = model.strip()

    @staticmethod
    def _validate(query: str, context: str) -> tuple[str, str]:
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgument("Generation query must not be empty")
        if not isinstance(context, str):
            raise InvalidArgument("Generation context must be a string")
        if len(query) > 32_000:
            raise ResourceExhausted("Generation query exceeds size limit")
        if len(context) > 1_000_000:
            raise ResourceExhausted("Generation context exceeds size limit")
        return query.strip(), context

    async def generate(
        self,
        *,
        query: str,
        context: str,
        execution_context=None,
    ) -> GenerationResult:
        query, context = self._validate(query, context)
        if execution_context is not None:
            execution_context.ensure_active()
        fingerprint = hashlib.sha256(
            f"{query}\n{context}".encode("utf-8")
        ).hexdigest()[:16]
        answer = f"Deterministic generation [{fingerprint}]"
        return GenerationResult(
            answer=answer,
            model=self.model,
            usage={
                "prompt_characters": len(query) + len(context),
                "completion_characters": len(answer),
            },
        )

    async def stream(
        self,
        *,
        query: str,
        context: str,
        execution_context=None,
    ) -> AsyncIterator[str]:
        result = await self.generate(
            query=query,
            context=context,
            execution_context=execution_context,
        )
        yield result.answer

    def is_ready(self) -> bool:
        return True

    async def health_status(
        self,
        *,
        active_probe: bool = False,
        timeout: float = 2.0,
    ) -> dict[str, str]:
        return {
            "status": "ready",
            "model": self.model,
            "message": "Deterministic generation backend is ready",
        }


class DisabledGenerationAdapter:
    """Deterministic fallback for deployments without a generation backend."""

    async def generate(self, *, query: str, context: str) -> GenerationResult:
        return GenerationResult(
            answer="Generation backend is not configured.",
            model="disabled",
            usage={},
        )

    async def stream(self, *, query: str, context: str) -> AsyncIterator[str]:
        result = await self.generate(query=query, context=context)
        yield result.answer

    def is_ready(self) -> bool:
        return False

    async def health_status(self, *, active_probe: bool = False, timeout: float = 2.0):
        return {
            "status": "unavailable",
            "message": "Generation backend is not configured",
        }


class OpenAICompatibleAdapter:
    """Minimal adapter for chat-completions compatible backends."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_tokens: int | None = None,
        extra_body: dict | None = None,
    ):
        if extra_body and set(extra_body) & {"model", "messages", "stream", "max_tokens"}:
            raise ValueError("extra_body cannot override request routing or token budget")
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body or {})
        self.base_url = base_url.rstrip("/")
        self.chat_completions_url = (
            f"{self.base_url}/chat/completions"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/chat/completions"
        )
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.transport = transport
        self.active_probe = False
        self.probe_timeout = min(timeout, 2.0)

    def is_ready(self) -> bool:
        return bool(self.base_url and self.model)

    async def health_status(
        self,
        *,
        active_probe: bool | None = None,
        timeout: float | None = None,
    ) -> dict[str, str]:
        """Report configured/ready state, optionally probing the backend."""
        if not self.base_url or not self.model:
            return {"status": "unavailable", "message": "Generation is not configured"}
        should_probe = self.active_probe if active_probe is None else active_probe
        if not should_probe:
            return {
                "status": "configured",
                "message": "Generation backend is configured; active probe disabled",
            }
        probe_timeout = timeout or self.probe_timeout
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            async with httpx.AsyncClient(
                timeout=probe_timeout, transport=self.transport
            ) as client:
                response = await client.post(
                    self.chat_completions_url, json=payload, headers=headers
                )
                response.raise_for_status()
        except Exception as exc:
            mapped = self._map_http_error(exc)
            return {
                "status": "unavailable",
                "code": getattr(mapped, "code", "backend_unavailable"),
                "message": str(mapped),
            }
        return {"status": "ready", "message": "Generation backend responded"}

    @staticmethod
    def _map_http_error(exc: httpx.HTTPError) -> Exception:
        if isinstance(exc, httpx.TimeoutException):
            return DeadlineExceeded("Generation backend timed out")
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            message = f"Generation backend returned HTTP {status}"
            if status == 429:
                return ResourceExhausted(message)
            if status >= 500:
                return BackendUnavailable(message)
            return ModelError(message)
        return BackendUnavailable(f"Generation backend unavailable: {exc}")

    async def generate(
        self,
        *,
        query: str,
        context: str,
        execution_context=None,
        image_urls: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgument("Generation query must not be empty")
        if not isinstance(context, str):
            raise InvalidArgument("Generation context must be a string")
        if len(query) > 32_000:
            raise ResourceExhausted("Generation query exceeds size limit")
        if len(context) > 1_000_000:
            raise ResourceExhausted("Generation context exceeds size limit")
        if execution_context is not None:
            execution_context.ensure_active()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = self.build_payload(query=query, context=context,
                                     image_urls=image_urls, max_tokens=max_tokens)
        request_timeout = self.timeout
        if execution_context is not None:
            remaining = execution_context.remaining_seconds()
            if remaining is not None:
                request_timeout = min(request_timeout, remaining)
        started = perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=request_timeout, transport=self.transport
            ) as client:
                response = await client.post(
                    self.chat_completions_url,
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                try:
                    body = response.json()
                    answer = body["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError, ValueError) as exc:
                    raise ModelError(
                        "Generation backend returned an invalid response"
                    ) from exc
        except httpx.HTTPError as exc:
            mapped = self._map_http_error(exc)
            if execution_context is not None:
                execution_context.record_backend(
                    "generation.http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                    error=mapped,
                )
            raise mapped from exc
        except asyncio.CancelledError:
            if execution_context is not None:
                execution_context.record_backend(
                    "generation.http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            raise
        except Exception as exc:
            if execution_context is not None:
                execution_context.record_backend(
                    "generation.http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                    error=exc,
                )
            raise
        if execution_context is not None:
            execution_context.record_backend(
                "generation.http",
                elapsed_ms=(perf_counter() - started) * 1000,
            )
        if not isinstance(answer, str) or not isinstance(body.get("model", self.model), str):
            raise ModelError("Generation backend returned an invalid response")
        usage = body.get("usage", {})
        if not isinstance(usage, dict):
            raise ModelError("Generation backend returned invalid usage metadata")
        return GenerationResult(
            answer=answer,
            model=body.get("model", self.model),
            usage=usage,
        )

    def build_payload(
        self, *, query: str, context: str, image_urls: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """Build a nonstreaming request, including inline original image data."""
        content = f"Context:\n{context}\n\nQuestion: {query}"
        if image_urls:
            if len(image_urls) > 16 or sum(len(url) for url in image_urls) > 32_000_000:
                raise ResourceExhausted("Generation images exceed size/count limit")
            if any(not url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,",
                                       "data:image/webp;base64,")) for url in image_urls):
                raise InvalidArgument("Generation images must be inline JPEG/PNG/WebP data URLs")
            content = [{"type": "text", "text": content}] + [
                {"type": "image_url", "image_url": {"url": url}} for url in image_urls
            ]
        payload = {"model": self.model, "messages": [{"role": "user", "content": content}],
                   "stream": False}
        payload.update(self.extra_body)
        max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if max_tokens is not None:
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
                raise InvalidArgument("max_tokens must be a positive integer")
            payload["max_tokens"] = max_tokens
        return payload

    async def stream(
        self,
        *,
        query: str,
        context: str,
        execution_context=None,
        image_urls: list[str] | None = None,
    ) -> AsyncIterator[str]:
        if execution_context is not None:
            execution_context.ensure_active()
        payload = self.build_payload(query=query, context=context, image_urls=image_urls)
        payload["stream"] = True
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request_timeout = self.timeout
        if execution_context is not None:
            remaining = execution_context.remaining_seconds()
            if remaining is not None:
                request_timeout = min(request_timeout, remaining)
        started = perf_counter()
        try:
            if not isinstance(query, str) or not query.strip():
                raise InvalidArgument("Generation query must not be empty")
            if not isinstance(context, str):
                raise InvalidArgument("Generation context must be a string")
            if len(query) > 32_000:
                raise ResourceExhausted("Generation query exceeds size limit")
            if len(context) > 1_000_000:
                raise ResourceExhausted("Generation context exceeds size limit")
            async with httpx.AsyncClient(
                timeout=request_timeout, transport=self.transport
            ) as client, client.stream(
                    "POST",
                    self.chat_completions_url,
                    json=payload,
                    headers=headers,
                ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if execution_context is not None:
                        execution_context.ensure_active()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        body = json.loads(data)
                        if not isinstance(body, dict) or body.get("error"):
                            raise ValueError("invalid stream body")
                        choices = body.get("choices")
                        # OpenAI-compatible providers may emit a separate usage event
                        # after the final answer token (Qwen emits choices=[] here).
                        if choices in (None, []) and isinstance(body.get("usage"), dict):
                            continue
                        if not isinstance(choices, list) or not choices:
                            raise ValueError("invalid stream choices")
                        if not isinstance(choices[0], dict):
                            raise ValueError("invalid stream choice")
                        delta = choices[0].get("delta", {})
                        if not isinstance(delta, dict):
                            raise ValueError("invalid stream delta")
                        token = delta.get("content")
                        if token is not None and not isinstance(token, str):
                            raise ValueError("invalid stream token")
                    except (KeyError, IndexError, TypeError, ValueError) as exc:
                        raise ModelError(
                            "Generation backend returned an invalid stream event"
                        ) from exc
                    if token:
                        yield token
        except httpx.HTTPError as exc:
            mapped = self._map_http_error(exc)
            if execution_context is not None:
                execution_context.record_backend(
                    "generation.stream_http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                    error=mapped,
                )
            raise mapped from exc
        except asyncio.CancelledError:
            if execution_context is not None:
                execution_context.record_backend(
                    "generation.stream_http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            raise
        except Exception as exc:
            if execution_context is not None:
                execution_context.record_backend(
                    "generation.stream_http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                    error=exc,
                )
            raise
        finally:
            if execution_context is not None and "generation.stream_http" not in execution_context.backend_timings_ms:
                execution_context.record_backend(
                    "generation.stream_http",
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
