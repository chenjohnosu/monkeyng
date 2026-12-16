"""Tests for the one-way m4 -> Open WebUI migrator (scripts/migrate_m4_to_openwebui.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aioresponses import aioresponses

from monkey_core.cache import DiskStageCache
from monkey_core.models import compute_content_hash
from scripts.migrate_m4_to_openwebui import migrate_m4_project

WEBUI = "http://localhost:3000"
KB_ID = "kb-99"
CREATE_URL = f"{WEBUI}/api/v1/knowledge/create"
FILES_URL = f"{WEBUI}/api/v1/files/"
ADD_URL = f"{WEBUI}/api/v1/knowledge/{KB_ID}/file/add"


async def test_migrate_m4_project_uploads_files_and_seeds_cache(tmp_path: Path) -> None:
    """Feed synthetic m4 project dir and mock Open WebUI endpoints; assert uploads, KB links, and synthesis cache hits."""
    proj = tmp_path / "brand-study"
    (proj / "corpus").mkdir(parents=True)
    (proj / "text_cache").mkdir()

    doc1_text = "Brand study source one."
    doc2_text = "Brand study source two."
    (proj / "corpus" / "doc1.md").write_text(doc1_text, encoding="utf-8")
    (proj / "corpus" / "doc2.txt").write_text(doc2_text, encoding="utf-8")

    metadata = {
        "doc1.md": {"holistic_summary": "Summary of doc one."},
        "doc2.txt": {"holistic_summary": "Summary of doc two."},
    }
    (proj / "corpus_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    with aioresponses() as mocked:
        mocked.post(CREATE_URL, status=200, body=json.dumps({"id": KB_ID}), content_type="application/json")
        mocked.post(FILES_URL, status=200, body=json.dumps({"id": "f-1"}), content_type="application/json")
        mocked.post(FILES_URL, status=200, body=json.dumps({"id": "f-2"}), content_type="application/json")
        mocked.post(ADD_URL, status=200, body=json.dumps({"status": "ok"}), content_type="application/json")
        mocked.post(ADD_URL, status=200, body=json.dumps({"status": "ok"}), content_type="application/json")

        summary = await migrate_m4_project(
            project_dir=proj,
            kb_name="Brand Study",
            webui_url=WEBUI,
            api_key="sk-test",
            cache_dir=tmp_path / "cache",
            synthesis_model="gemma4:31b",
        )

    assert summary.kb_id == KB_ID
    assert summary.uploaded_files == 2
    assert summary.seeded_summaries == 2

    cache = DiskStageCache(tmp_path / "cache")
    assert cache.get(compute_content_hash(doc1_text), "synthesis", "gemma4:31b") == {
        "holistic_summary": "Summary of doc one."
    }


async def test_migrate_m4_missing_project_raises_file_not_found(tmp_path: Path) -> None:
    """Verify non-existent project directory raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        await migrate_m4_project(
            project_dir=tmp_path / "missing",
            kb_name="Brand Study",
            webui_url=WEBUI,
            api_key="sk-test",
            cache_dir=tmp_path / "cache",
            synthesis_model="gemma4:31b",
        )
