"""In-memory FakeCache implementing monkey_core.ports.CacheStore."""

from __future__ import annotations

import copy
from typing import Any

FAKE_CREATED_AT = "2026-01-01T00:00:00+00:00"


class FakeCache:
    """In-memory stage cache implementing monkey_core.ports.CacheStore with hit/miss counters."""

    def __init__(self) -> None:
        self.store: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.writes: int = 0

    def get(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        *,
        fingerprint: str = "",
    ) -> dict[str, Any] | None:
        key = (content_hash, stage, model_id, fingerprint)
        val = self.store.get(key)
        if val is not None:
            self.hits += 1
            return copy.deepcopy(val)
        self.misses += 1
        return None

    def get_entry(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        *,
        fingerprint: str = "",
    ) -> dict[str, Any] | None:
        value = self.get(content_hash, stage, model_id, fingerprint=fingerprint)
        if value is None:
            return None
        return {
            "content_hash": content_hash,
            "stage": stage,
            "model_id": model_id,
            "fingerprint": fingerprint,
            "created_at": FAKE_CREATED_AT,
            "value": value,
        }

    def set(
        self,
        content_hash: str,
        stage: str,
        model_id: str,
        value: dict[str, Any],
        *,
        fingerprint: str = "",
    ) -> None:
        self.store[(content_hash, stage, model_id, fingerprint)] = copy.deepcopy(value)
        self.writes += 1

    def has(self, content_hash: str, stage: str, model_id: str, *, fingerprint: str = "") -> bool:
        return (content_hash, stage, model_id, fingerprint) in self.store
