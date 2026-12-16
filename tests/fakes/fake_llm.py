"""Deterministic in-memory fake implementing monkey_core.ports.LLMProvider."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from monkey_core.ports import RoleName, SchemaT


class FakeLLMProvider:
    """Deterministic in-memory fake implementing monkey_core.ports.LLMProvider."""

    def __init__(
        self,
        *,
        synthesis_model: str = "synth-fake-model",
        fast_chunk_model: str = "fast-fake-model",
    ) -> None:
        self._synthesis_model = synthesis_model
        self._fast_chunk_model = fast_chunk_model
        self._structured_queue: deque[BaseModel] = deque()
        self._text_queue: deque[str] = deque()
        self._structured_factories: dict[type[BaseModel], Callable[[str], Any]] = {}
        self._text_factory: Callable[[str], str] | None = None
        self._calls: list[dict[str, Any]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self._calls

    def enqueue_structured(self, response: BaseModel) -> None:
        self._structured_queue.append(response)

    def enqueue_text(self, response: str) -> None:
        self._text_queue.append(response)

    def set_structured_factory(
        self, schema: type[SchemaT], factory: Callable[[str], SchemaT]
    ) -> None:
        self._structured_factories[schema] = factory

    def set_text_factory(self, factory: Callable[[str], str]) -> None:
        self._text_factory = factory

    def model_for_role(self, role: RoleName = "default") -> str:
        if role in ("structure", "enrich"):
            return self._fast_chunk_model
        return self._synthesis_model

    async def generate_structured(
        self,
        prompt: str,
        schema: type[SchemaT],
        *,
        system_prompt: str = "",
        role: RoleName = "default",
        temperature: float = 0.0,
    ) -> SchemaT:
        self._calls.append(
            {
                "method": "structured",
                "prompt": prompt,
                "system_prompt": system_prompt,
                "role": role,
                "model_id": self.model_for_role(role),
                "schema": schema.__name__,
                "temperature": temperature,
            }
        )
        if self._structured_queue and isinstance(self._structured_queue[0], schema):
            return self._structured_queue.popleft()
        if schema in self._structured_factories:
            return self._structured_factories[schema](prompt)
        raise LookupError(
            f"No FakeLLMProvider response configured for schema {schema.__name__}"
        )

    async def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        role: RoleName = "default",
        temperature: float = 0.2,
    ) -> str:
        self._calls.append(
            {
                "method": "text",
                "prompt": prompt,
                "system_prompt": system_prompt,
                "role": role,
                "model_id": self.model_for_role(role),
                "temperature": temperature,
            }
        )
        if self._text_queue:
            return self._text_queue.popleft()
        if self._text_factory is not None:
            return self._text_factory(prompt)
        raise LookupError("No FakeLLMProvider text response configured")


__all__ = ["FakeLLMProvider"]
