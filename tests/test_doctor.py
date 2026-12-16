"""Test of the doctor diagnostics report."""

from pathlib import Path

import pytest
from aioresponses import aioresponses

from monkey_core.doctor import run_doctor


@pytest.mark.asyncio
async def test_doctor_reports_healthy_with_mocked_ollama(lexicon_dir: Path, tmp_path: Path) -> None:
    """Verify monkey_core.doctor.run_doctor checks lexicon, cache, device, and mocked Ollama /api/tags."""
    with aioresponses() as mocked:
        mocked.get(
            "http://ollama.test:11434/api/tags",
            payload={"models": [{"name": "gemma4:31b"}]},
        )
        report = await run_doctor(
            ollama_base_url="http://ollama.test:11434",
            lexicon_dir=lexicon_dir,
            cache_dir=tmp_path,
            device="cpu",
            expected_models=["gemma4:31b"],
        )
    assert report.all_ok is True
    assert {check.name for check in report.checks} == {"device", "lexicon", "cache", "ollama"}
