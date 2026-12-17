"""Async Ollama /api/chat client with Pydantic JSON schema enforcement and role routing."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from typing import Any

import aiohttp

from monkey_core.ports import RoleName, SchemaT
from monkey_core.provenance import current_recorder, estimate_tokens, utc_now

FAST_ROLES: frozenset[str] = frozenset({"structure", "enrich"})

RETRY_STATUSES: frozenset[int] = frozenset({502, 503, 504})


class OllamaClient:
    """Async aiohttp client for Ollama /api/chat with constrained Pydantic JSON schemas and role routing."""

    base_url: str
    synthesis_model: str
    fast_chunk_model: str
    num_ctx: int
    request_timeout_s: float
    max_retries: int
    retry_backoff_s: float
    headers: dict[str, str]

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        synthesis_model: str = "gemma4:31b-it-qat",
        fast_chunk_model: str = "gemma4:31b-it-qat",
        num_ctx: int = 24576,
        request_timeout_s: float = 300.0,
        max_retries: int = 2,
        retry_backoff_s: float = 2.0,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.synthesis_model = synthesis_model
        self.fast_chunk_model = fast_chunk_model
        self.num_ctx = num_ctx
        self.request_timeout_s = request_timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.headers = dict(headers or {})
        self._session: aiohttp.ClientSession | None = None

    def model_for_role(self, role: RoleName = "default") -> str:
        """Return fast_chunk_model for 'structure'/'enrich' and synthesis_model for all other roles."""
        if role in FAST_ROLES:
            return self.fast_chunk_model
        return self.synthesis_model

    async def aclose(self) -> None:
        """Close the reusable aiohttp session if one was opened (idempotent)."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    @staticmethod
    def _build_messages(prompt: str, system_prompt: str) -> list[dict[str, str]]:
        """Build the chat message list, prepending a system message when provided."""
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _session_or_new(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.request_timeout_s),
                headers=self.headers,
            )
        return self._session

    async def model_digests(self) -> dict[str, str]:
        """Return {model name: digest} from GET /api/tags; "x:latest" is also listed as "x"."""
        async with self._session_or_new().get(f"{self.base_url}/api/tags") as response:
            response.raise_for_status()
            body = await response.json()
        digests: dict[str, str] = {}
        for item in body.get("models") or []:
            name, digest = str(item.get("name", "")), str(item.get("digest", ""))
            if not name or not digest:
                continue
            digests[name] = digest
            if name.endswith(":latest"):
                digests.setdefault(name.removesuffix(":latest"), digest)
        return digests

    async def server_version(self) -> str:
        """Return Ollama's version, or "unknown"; a report must not fail over it."""
        try:
            async with self._session_or_new().get(f"{self.base_url}/api/version") as response:
                response.raise_for_status()
                return str((await response.json()).get("version") or "unknown")
        except (aiohttp.ClientError, TimeoutError, ValueError, AttributeError):
            return "unknown"

    def _record_call(
        self,
        payload: dict[str, Any],
        role: str,
        body: dict[str, Any],
        content: str,
        *,
        started_at: str,
        duration_s: float,
        attempts: int,
        retry_reasons: list[str],
    ) -> None:
        """Report a completed request to the current provenance recorder, if there is one."""
        recorder = current_recorder()
        if recorder is None:
            return
        messages = payload["messages"]
        system_prompt = ""
        for message in messages:
            if message["role"] == "system":
                system_prompt = message["content"]
                break
        prompt = messages[-1]["content"]
        prompt_tokens = body.get("prompt_eval_count")
        done_reason = body.get("done_reason")
        recorder.record_llm_call(
            model=str(payload["model"]),
            role=role,
            system_prompt=system_prompt,
            prompt=prompt,
            response=content,
            structured="format" in payload,
            options=dict(payload.get("options") or {}),
            prompt_tokens=prompt_tokens,
            output_tokens=body.get("eval_count"),
            started_at=started_at,
            duration_s=round(duration_s, 3),
            attempts=attempts,
            retry_reasons=retry_reasons,
            done_reason=done_reason,
            input_cut_off=(
                estimate_tokens(system_prompt + prompt) > self.num_ctx
                or (prompt_tokens is not None and prompt_tokens >= self.num_ctx)
            ),
            output_cut_off=done_reason == "length",
        )

    async def _post_chat(self, payload: dict[str, Any], *, role: str = "default") -> str:
        """POST to /api/chat, retrying connection errors and 502/503/504 but never timeouts."""
        session = self._session_or_new()
        started_at = utc_now()
        t0 = time.monotonic()
        retry_reasons: list[str] = []
        for attempt in range(self.max_retries + 1):
            last = attempt == self.max_retries
            try:
                retry = False
                async with session.post(
                    f"{self.base_url}/api/chat", json=payload
                ) as response:
                    if response.status in RETRY_STATUSES and not last:
                        retry = True
                        retry_reasons.append(f"HTTP {response.status}")
                    else:
                        response.raise_for_status()
                        body = await response.json()
                        content = str(body["message"]["content"])
                        self._record_call(
                            payload,
                            role,
                            body,
                            content,
                            started_at=started_at,
                            duration_s=time.monotonic() - t0,
                            attempts=attempt + 1,
                            retry_reasons=retry_reasons,
                        )
                        return content
                if retry:
                    await asyncio.sleep(self.retry_backoff_s * 2**attempt)
            except TimeoutError:
                raise
            except aiohttp.ClientConnectionError as exc:
                if last:
                    raise
                retry_reasons.append(type(exc).__name__)
                await asyncio.sleep(self.retry_backoff_s * 2**attempt)
        raise AssertionError("unreachable")

    async def generate_structured(
        self,
        prompt: str,
        schema: type[SchemaT],
        *,
        system_prompt: str = "",
        role: RoleName = "default",
        temperature: float = 0.0,
    ) -> SchemaT:
        """POST /api/chat with schema.model_json_schema() in 'format' and validate via model_validate_json."""
        payload: dict[str, Any] = {
            "model": self.model_for_role(role),
            "messages": self._build_messages(prompt, system_prompt),
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {"num_ctx": self.num_ctx, "temperature": temperature},
        }
        raw = await self._post_chat(payload, role=role)
        return schema.model_validate_json(raw)

    async def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        role: RoleName = "default",
        temperature: float = 0.2,
    ) -> str:
        """POST /api/chat with stream=False and return assistant message content string."""
        payload: dict[str, Any] = {
            "model": self.model_for_role(role),
            "messages": self._build_messages(prompt, system_prompt),
            "stream": False,
            "options": {"num_ctx": self.num_ctx, "temperature": temperature},
        }
        return await self._post_chat(payload, role=role)
