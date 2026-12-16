"""Hexagonal Protocol interfaces (LLMProvider, CacheStore, CorpusSource)."""

from __future__ import annotations

from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from monkey_core.models import Chunk, ParsedDocument

RoleName = Literal["stratify", "structure", "enrich", "synthesis", "default"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)


@runtime_checkable
class LLMProvider(Protocol):
    """Port interface for role-routed text and schema-constrained JSON LLM generation."""

    def model_for_role(self, role: RoleName = "default") -> str: ...

    async def generate_structured(
        self,
        prompt: str,
        schema: type[SchemaT],
        *,
        system_prompt: str = "",
        role: RoleName = "default",
        temperature: float = 0.0,
    ) -> SchemaT: ...

    async def generate_text(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        role: RoleName = "default",
        temperature: float = 0.2,
    ) -> str: ...


@runtime_checkable
class CacheStore(Protocol):
    """Port interface for resumable stage caching keyed by
    (content_hash, stage, model_id, fingerprint)."""

    def get(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        *,
        fingerprint: str = "",
    ) -> dict[str, Any] | None: ...

    def get_entry(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        *,
        fingerprint: str = "",
    ) -> dict[str, Any] | None: ...

    def set(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        value: dict[str, Any],
        *,
        fingerprint: str = "",
    ) -> None: ...

    def has(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        *,
        fingerprint: str = "",
    ) -> bool: ...


@runtime_checkable
class CorpusSource(Protocol):
    """Port interface for loading documents and scored chunks from files or Knowledge Bases."""

    async def load_documents(self) -> list[ParsedDocument]: ...

    async def get_chunks(self, query: str | None = None, top_k: int = 15) -> list[Chunk]: ...


__all__ = ["CacheStore", "CorpusSource", "LLMProvider", "RoleName", "SchemaT"]
