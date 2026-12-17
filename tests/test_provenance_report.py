"""End-to-end provenance: a report run writes mirrored report, JSON and zip files."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from aioresponses import aioresponses

from monkey_core.cache import DiskStageCache
from monkey_core.llm_client import OllamaClient
from monkey_core.parser import parse_text
from monkey_core.provenance import LLMCallEvent, ModelRecord, StepEvent
from monkey_core.provenance_bundle import OriginalFile, sha256_bytes
from webapp.pipeline import Settings, produce_report

OLLAMA = "http://ollama.test:11434"
SENTIMENT = {
    "overall_polarity": "negative",
    "overall_score": -0.4,
    "confidence": 0.9,
    "rationale": "RATIONALE_TEXT",
    "aspects": [],
}


async def test_report_run_writes_mirrored_provenance(tmp_path: Path, lexicon_dir: Path) -> None:
    """The quick preset records steps and the model call, and writes three mirrored files."""
    doc = parse_text("Battery warranty complaints rose.\n\nCustomers were angry.", file_name="a.md")
    originals = {doc.doc_id: OriginalFile("a.docx", b"ORIGINAL-BYTES")}
    with aioresponses() as mocked:
        mocked.post(f"{OLLAMA}/api/chat", status=503)
        mocked.post(
            f"{OLLAMA}/api/chat",
            payload={
                "message": {"content": json.dumps(SENTIMENT)},
                "prompt_eval_count": 120,
                "eval_count": 30,
                "done_reason": "stop",
            },
        )
        async with OllamaClient(base_url=OLLAMA, num_ctx=4096, retry_backoff_s=0.0) as llm:
            settings = Settings(
                llm=llm,
                cache=DiskStageCache(tmp_path / "cache"),
                lexicon_dir=str(lexicon_dir),
                num_ctx=4096,
            )
            names, record = await produce_report(
                "quick",
                [doc],
                settings,
                title="Quick look",
                job_number=42,
                code_version="abc123",
                models=[ModelRecord(role="synthesis", name="gemma4:31b", digest="sha256:d1")],
                originals=originals,
                out_dir=tmp_path / "out",
                on_step=lambda i: None,
                progress=lambda m: None,
                created=datetime(2026, 12, 10, 14, 32, tzinfo=UTC),
                ollama_version="0.40.22",
            )

    out = tmp_path / "out"
    assert names.report == "20261210-1432Z_J0042_quick_report.html"
    assert names.provenance == "20261210-1432Z_J0042_quick_provenance.json"
    assert names.bundle == "20261210-1432Z_J0042_quick_provenance.zip"
    note = (out / "20261210-1432Z_J0042_quick_note.md").read_text(encoding="utf-8")
    assert note.startswith("**Quick look** · 1 document · J0042\n\n")
    report_bytes = (out / names.report).read_bytes()
    report_text = report_bytes.decode("utf-8")
    assert "J0042" in report_text
    assert names.provenance in report_text

    data = json.loads((out / names.provenance).read_text(encoding="utf-8"))
    assert data["format_version"] == "1.0"
    assert data["job"] == "J0042"
    assert data["code_version"] == "abc123"
    assert data["system"]["ollama"] == "0.40.22"
    assert data["report"] == {"path": names.report, "sha256": sha256_bytes(report_bytes)}
    step_events = [(e["step"], e["phase"]) for e in data["events"] if e["kind"] == "step"]
    assert step_events == [
        ("network", "start"),
        ("network", "end"),
        ("sentiment", "start"),
        ("sentiment", "end"),
    ]

    calls = [event for event in record.events if isinstance(event, LLMCallEvent)]
    assert len(calls) == 1
    call = calls[0]
    assert call.step == "sentiment"
    assert call.attempts == 2
    assert call.retry_reasons == ["HTTP 503"]
    assert call.prompt_tokens == 120
    assert call.output_tokens == 30
    assert "Battery warranty complaints rose." in call.prompt
    assert call.structured is True
    assert call.options["num_ctx"] == 4096
    assert call.input_cut_off is False
    assert call.output_cut_off is False
    assert all(isinstance(event, (StepEvent, LLMCallEvent)) for event in record.events)

    assert [p.verbatim for p in record.passages] == [True]
    passage = record.passages[0]
    assert doc.markdown[passage.start : passage.end] == doc.chunks[0].text

    with zipfile.ZipFile(out / names.bundle) as bundle:
        listing = bundle.namelist()
        for name in (
            names.report,
            names.provenance,
            "provenance.schema.json",
            "intermediate/documents/001.json",
            "intermediate/sections/02_sentiment.md",
        ):
            assert name in listing
        assert bundle.read("extracted/001.md").decode("utf-8") == doc.markdown
        assert bundle.read("originals/001.docx") == b"ORIGINAL-BYTES"

    first_doc = data["documents"][0]
    assert first_doc["original_path"] == "originals/001.docx"
    assert first_doc["original_sha256"] == sha256_bytes(b"ORIGINAL-BYTES")
    assert first_doc["extracted_sha256"] == sha256_bytes(doc.markdown.encode())
