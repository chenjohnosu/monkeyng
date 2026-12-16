"""Tests for monkey_core.provenance and monkey_core.provenance_bundle."""

from datetime import UTC, datetime, timedelta, timezone

from monkey_core.models import Chunk
from monkey_core.parser import parse_text
from monkey_core.provenance import (
    CacheReuseEvent,
    LLMCallEvent,
    ProvenanceRecord,
    ProvenanceRecorder,
    StepEvent,
    TruncationEvent,
    current_recorder,
    estimate_tokens,
    recording,
)
from monkey_core.provenance_bundle import artifact_names, build_record, passage_records
from scripts.export_provenance_schema import main as export_schema

_CALL = {
    "model": "m",
    "role": "synthesis",
    "system_prompt": "S",
    "prompt": "P",
    "response": "R",
    "structured": False,
    "started_at": "2026-12-10T14:32:00+00:00",
    "duration_s": 1.5,
}


def test_recorder_numbers_events_and_tags_them_with_the_step() -> None:
    rec = ProvenanceRecorder()
    rec.begin_step("codebook")
    rec.record_llm_call(**_CALL)
    rec.record_cache_reuse(
        stage="synthesis", model="m", fingerprint="f", content_hash="h", created_at=None, value={"v": 1}
    )
    rec.end_step()
    rec.record_truncation(doc_id="d", reason="r", kept_chars=1, total_chars=2)
    assert [e.seq for e in rec.events] == [1, 2, 3, 4, 5]
    assert [e.step for e in rec.events] == ["codebook"] * 4 + [""]
    assert [type(e) for e in rec.events] == [
        StepEvent,
        LLMCallEvent,
        CacheReuseEvent,
        StepEvent,
        TruncationEvent,
    ]


def test_recording_sets_and_restores_the_current_recorder() -> None:
    outer = ProvenanceRecorder()
    inner = ProvenanceRecorder()
    assert current_recorder() is None
    with recording(outer):
        assert current_recorder() is outer
        with recording(inner):
            assert current_recorder() is inner
        assert current_recorder() is outer
    assert current_recorder() is None


def test_cut_off_warnings_cover_input_output_and_truncation() -> None:
    rec = ProvenanceRecorder()
    rec.begin_step("quotes")
    rec.record_llm_call(input_cut_off=True, output_cut_off=True, **_CALL)
    rec.record_llm_call(**_CALL)
    rec.record_truncation(doc_id="doc9", reason="r", kept_chars=10, total_chars=99)
    warnings = rec.cut_off_warnings()
    assert len(warnings) == 3
    assert "context window" in warnings[0]
    assert "length limit" in warnings[1]
    assert "doc9" in warnings[2]
    assert "10 of 99" in warnings[2]


def test_record_round_trips_through_json() -> None:
    rec = ProvenanceRecorder()
    rec.begin_step("enrich")
    rec.record_llm_call(**_CALL)
    rec.end_step(failed=True, error="boom")
    doc = parse_text("One.\n\nTwo.", file_name="a.md")
    record = build_record(
        rec,
        job="J0001",
        analysis="quick",
        created_at="2026-12-10T14:32:00+00:00",
        code_version="abc",
        models=[],
        settings={"num_ctx": 4096},
        docs=[doc],
        originals={},
    )
    loaded = ProvenanceRecord.model_validate_json(record.model_dump_json())
    assert loaded == record
    assert isinstance(loaded.events[1], LLMCallEvent)
    assert loaded.events[2] == StepEvent(
        seq=3, step="enrich", phase="end", at=loaded.events[2].at, failed=True, error="boom"
    )
    assert loaded.documents[0].original_path is None
    assert "python" in loaded.system


def test_estimate_tokens_counts_cjk_per_character() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens("中文字") == 3


def test_artifact_names_are_mirrored_and_in_utc() -> None:
    taipei = timezone(timedelta(hours=8))
    names = artifact_names(datetime(2026, 12, 10, 22, 32, tzinfo=taipei), 42, "Interview Study")
    assert names.stem == "20261210-1432Z_J0042_interview-study"
    assert names.report == f"{names.stem}_report.html"
    assert names.provenance == f"{names.stem}_provenance.json"
    assert names.bundle == f"{names.stem}_provenance.zip"
    assert artifact_names(datetime(2026, 1, 2, tzinfo=UTC), 7, "!!").stem == "20260102-0000Z_J0007_report"


def test_passage_records_mark_verbatim_positions() -> None:
    doc = parse_text("# Title\n\nFirst paragraph.\n\nSecond paragraph.", file_name="a.md")
    doc.chunks.append(
        Chunk(chunk_id="x", doc_id=doc.doc_id, file_name="a.md", chunk_index=9, text="Rewritten.")
    )
    records = passage_records([doc])
    assert [r.verbatim for r in records] == [True, False]
    assert doc.markdown[records[0].start : records[0].end] == doc.chunks[0].text
    assert (records[1].start, records[1].end) == (None, None)


def test_published_schema_is_current() -> None:
    assert export_schema(["--check"]) == 0
