"""Test for the readable provenance page."""

from __future__ import annotations

from monkey_core.parser import parse_text
from monkey_core.provenance import ModelRecord, ProvenanceRecorder
from monkey_core.provenance_bundle import build_record
from webapp.provenance_view import render_provenance


def test_every_event_is_shown_and_escaped() -> None:
    recorder = ProvenanceRecorder()
    recorder.begin_step("sentiment")
    recorder.record_llm_call(
        model="m1",
        role="synthesis",
        system_prompt="SYSTEM",
        prompt="<script>PROMPT</script>",
        response="RESPONSE",
        structured=True,
        prompt_tokens=120,
        started_at="2026-12-10T00:00:00+00:00",
        duration_s=1.25,
        attempts=2,
        retry_reasons=["HTTP 503"],
        output_cut_off=True,
    )
    recorder.record_cache_reuse(
        stage="enrich",
        model="m0",
        fingerprint="FP",
        content_hash="HASH",
        created_at=None,
        value={"label": "REUSED"},
    )
    recorder.record_truncation(doc_id="d1", reason="too long", kept_chars=5, total_chars=9)
    recorder.end_step(failed=True, error="BROKE")
    record = build_record(
        recorder,
        job="J0007",
        analysis="quick",
        created_at="2026-12-10T00:00:00+00:00",
        code_version="abc123",
        models=[ModelRecord(role="synthesis", name="m1", digest="sha256:d1")],
        settings={"steps": ["sentiment"], "num_ctx": 4096},
        docs=[parse_text("Some text.", file_name="<b>a</b>.md")],
        originals={},
    )
    page = render_provenance(record)
    assert "<script" not in page
    assert "<b>" not in page
    for text in (
        "Provenance of J0007", "abc123", "sha256:d1", "4096", "SYSTEM", "RESPONSE", "120 tokens in",
        "? tokens out", "1.2 s", "2 attempts (HTTP 503)", "ANSWER CUT OFF", "REUSED", "at an unknown time",
        "5 of 9 characters", "failed: BROKE", "1 passages, 1 with an exact position", "not available",
        "&lt;script&gt;PROMPT", "cut off at its length limit",
    ):  # fmt: skip
        assert text in page, text
