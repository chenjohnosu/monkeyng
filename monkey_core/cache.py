"""Content-hash + stage + model_id resumable disk cache for Cognitive Architect pipelines."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ENTRY_NAME_RE = re.compile(r"[0-9a-f]{64}")


class DiskStageCache:
    """Atomic JSON disk cache keyed by (content_hash, stage, model_id) implementing CacheStore."""

    cache_dir: Path

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, content_hash: str, stage: str, model_id: str, fingerprint: str = "") -> Path:
        stage_dir = re.sub(r"[^A-Za-z0-9_.-]+", "_", stage) or "default"
        key = f"{content_hash}:{stage}:{model_id}"
        if fingerprint:
            key += f":{fingerprint}"
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self.cache_dir / stage_dir / f"{digest}.json"

    def get_entry(self, content_hash: str, stage: str, model_id: str, *, fingerprint: str = "") -> dict[str, Any] | None:
        """Return the whole stored entry (value plus model, fingerprint, created_at), or None on a miss or corrupt entry."""
        path = self._entry_path(content_hash, stage, model_id, fingerprint)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            path.unlink()
            return None
        return dict(payload)

    def get(self, content_hash: str, stage: str, model_id: str, *, fingerprint: str = "") -> dict[str, Any] | None:
        """Return the cached value for the key, or None on a miss or corrupt entry."""
        entry = self.get_entry(content_hash, stage, model_id, fingerprint=fingerprint)
        return None if entry is None else dict(entry["value"])

    def set(self, content_hash: str, stage: str, model_id: str, value: dict[str, Any], *, fingerprint: str = "") -> None:
        """Atomically store the value for the key, recording fingerprint and creation time."""
        path = self._entry_path(content_hash, stage, model_id, fingerprint)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "content_hash": content_hash,
            "stage": stage,
            "model_id": model_id,
            "fingerprint": fingerprint,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "value": value,
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(payload, tmp)
            tmp.flush()
            tmp_name = tmp.name
        os.replace(tmp_name, path)

    def has(self, content_hash: str, stage: str, model_id: str, *, fingerprint: str = "") -> bool:
        """Return True if an entry for the key exists on disk."""
        return self._entry_path(content_hash, stage, model_id, fingerprint).is_file()

    def clear(self) -> int:
        """Delete entries this cache wrote (64-hex-file-name JSON files); return the count deleted."""
        count = 0
        for file in self.cache_dir.glob("*/*.json"):
            if file.is_file() and _ENTRY_NAME_RE.fullmatch(file.stem):
                file.unlink()
                count += 1
        return count
