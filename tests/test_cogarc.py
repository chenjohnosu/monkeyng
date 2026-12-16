"""Tests for monkey_core.cogarc stages, resumable caching, and the full pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from monkey_core.cache import DiskStageCache
from monkey_core.cogarc import (
    STAGE_FINGERPRINTS,
    EnrichOutput,
    QATurn,
    StratifyOutput,
    StructureOutput,
    SynthesisOutput,
    run_cogarc_pipeline,
    run_stratify,
)
from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.provenance import CacheReuseEvent, ProvenanceRecorder, recording
from tests.fakes import FakeCache, FakeLLMProvider
from tests.fakes.fake_cache import FAKE_CREATED_AT


def test_disk_stage_cache_roundtrip_and_clear(tmp_path: Path) -> None:
    """Verify DiskStageCache persists JSON across instances and clear() deletes entries."""
    value = {"is_interview": True, "turns": [{"question": "Why?", "answer": "Because."}]}
    cache = DiskStageCache(tmp_path)
    cache.set("content-hash-1", "stratify", "model-x", value)

    reopened = DiskStageCache(tmp_path)
    assert reopened.has("content-hash-1", "stratify", "model-x") is True
    assert reopened.get("content-hash-1", "stratify", "model-x") == value

    assert reopened.clear() == 1
    assert reopened.get("content-hash-1", "stratify", "model-x") is None
    assert reopened.has("content-hash-1", "stratify", "model-x") is False


async def test_stratify_splits_interview_and_skips_non_interview(
    sample_interview_doc: ParsedDocument,
    sample_en_doc: ParsedDocument,
    fake_llm: FakeLLMProvider,
    fake_cache: FakeCache,
) -> None:
    """Verify interview doc splits into Q&A chunks with question metadata while non-interview passes through with 0 LLM calls."""
    non_interview = await run_stratify(sample_en_doc, fake_llm)
    assert len(fake_llm.calls) == 0
    assert non_interview is not sample_en_doc
    assert non_interview.chunks == sample_en_doc.chunks

    fake_llm.enqueue_structured(
        StratifyOutput(
            is_interview=True,
            turns=[
                QATurn(question="How was onboarding?", answer="Fast and clear."),
                QATurn(question="What about pricing?", answer="Too expensive."),
            ],
        )
    )
    out_doc = await run_stratify(sample_interview_doc, fake_llm, cache=fake_cache)
    assert len(fake_llm.calls) == 1
    assert len(out_doc.chunks) == 2
    assert out_doc.chunks[0].question == "How was onboarding?"
    assert out_doc.chunks[0].text == "Fast and clear."
    assert out_doc.chunks[0].speaker == "Interviewee"
    assert out_doc.chunks[1].question == "What about pricing?"
    assert out_doc.chunks[1].text == "Too expensive."
    assert out_doc.chunks[0].chunk_id == f"{sample_interview_doc.doc_id}_qa0"


async def test_cogarc_pipeline_enriches_chunks_and_resumes_from_cache(
    sample_en_doc: ParsedDocument,
    fake_llm: FakeLLMProvider,
    fake_cache: FakeCache,
) -> None:
    """Verify full pipeline stamps themes, hypothetical_question, and holistic_summary, hits cache on 2nd run (0 LLM calls), and processes only newly added docs."""
    fake_llm.set_structured_factory(
        StructureOutput,
        lambda prompt: StructureOutput(themes=["onboarding", "pricing"]),
    )
    fake_llm.set_structured_factory(
        EnrichOutput,
        lambda prompt: EnrichOutput(
            hypothetical_question="What drives customer satisfaction with pricing?"
        ),
    )
    fake_llm.set_structured_factory(
        SynthesisOutput,
        lambda prompt: SynthesisOutput(holistic_summary="A holistic summary of the document."),
    )

    first = await run_cogarc_pipeline([sample_en_doc], fake_llm, cache=fake_cache)
    doc = first[0]
    assert len(doc.chunks) >= 1
    assert doc.holistic_summary == "A holistic summary of the document."
    for chunk in doc.chunks:
        assert chunk.themes == ["onboarding", "pricing"]
        assert chunk.hypothetical_question == "What drives customer satisfaction with pricing?"
        assert chunk.holistic_summary == "A holistic summary of the document."
        assert chunk.embed_text
        assert "Themes: onboarding, pricing" in chunk.embed_text
        assert "Question: What drives customer satisfaction with pricing?" in chunk.embed_text
    assert len(fake_llm.calls) >= 2 * len(sample_en_doc.chunks) + 1

    calls_after_first = len(fake_llm.calls)
    second = await run_cogarc_pipeline([sample_en_doc], fake_llm, cache=fake_cache)
    assert len(fake_llm.calls) == calls_after_first
    resumed = second[0]
    assert resumed.holistic_summary == "A holistic summary of the document."
    for chunk in resumed.chunks:
        assert chunk.themes == ["onboarding", "pricing"]
        assert chunk.hypothetical_question == "What drives customer satisfaction with pricing?"
        assert chunk.embed_text

    extra_doc = parse_text("New paragraph one.\n\nNew paragraph two.", file_name="new.md")
    assert len(extra_doc.chunks) >= 1
    calls_before_extra = len(fake_llm.calls)
    third = await run_cogarc_pipeline([sample_en_doc, extra_doc], fake_llm, cache=fake_cache)
    assert len(fake_llm.calls) - calls_before_extra == 2 * len(extra_doc.chunks) + 1

    extra_result = next(d for d in third if d.doc_id == extra_doc.doc_id)
    assert extra_result.holistic_summary == "A holistic summary of the document."
    for chunk in extra_result.chunks:
        assert chunk.themes == ["onboarding", "pricing"]
        assert chunk.hypothetical_question == "What drives customer satisfaction with pricing?"
        assert chunk.embed_text


def test_cache_fingerprint_is_part_of_the_key(tmp_path: Path) -> None:
    """Verify the fingerprint becomes part of the cache key and isolates entries."""
    c = DiskStageCache(tmp_path)
    c.set("h", "synthesis", "m", {"v": 1}, fingerprint="a")
    assert c.get("h", "synthesis", "m", fingerprint="a") == {"v": 1}
    assert c.get("h", "synthesis", "m", fingerprint="b") is None
    assert c.get("h", "synthesis", "m") is None
    assert c.has("h", "synthesis", "m", fingerprint="a") is True


def test_cache_entries_record_fingerprint_and_utc_date(tmp_path: Path) -> None:
    """Verify cache entries record the fingerprint, a UTC creation date, and the value."""
    c = DiskStageCache(tmp_path)
    c.set("h", "synthesis", "m", {"v": 1}, fingerprint="a")
    (entry,) = (tmp_path / "synthesis").glob("*.json")
    payload = json.loads(entry.read_text())
    assert payload["fingerprint"] == "a"
    assert payload["created_at"].endswith("+00:00")
    assert payload["value"] == {"v": 1}


def test_cache_clear_leaves_other_json_alone(tmp_path: Path) -> None:
    """Verify clear() deletes only this cache's entries, not other JSON under the cache folder."""
    c = DiskStageCache(tmp_path)
    c.set("h1", "stratify", "m", {"v": 1})
    c.set("h2", "synthesis", "m", {"v": 2})
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "J0042.json").write_text("{}")
    (tmp_path / "notes.json").write_text("{}")
    assert c.clear() == 2
    assert (tmp_path / "jobs" / "J0042.json").exists()
    assert (tmp_path / "notes.json").exists()


async def test_cogarc_stages_cache_with_their_fingerprints(
    sample_en_doc: ParsedDocument,
    fake_llm: FakeLLMProvider,
    fake_cache: FakeCache,
) -> None:
    """Verify every CogArc stage caches reads and writes under its STAGE_FINGERPRINTS entry."""
    fake_llm.set_structured_factory(
        StructureOutput,
        lambda prompt: StructureOutput(themes=["onboarding", "pricing"]),
    )
    fake_llm.set_structured_factory(
        EnrichOutput,
        lambda prompt: EnrichOutput(
            hypothetical_question="What drives customer satisfaction with pricing?"
        ),
    )
    fake_llm.set_structured_factory(
        SynthesisOutput,
        lambda prompt: SynthesisOutput(holistic_summary="A holistic summary of the document."),
    )

    await run_cogarc_pipeline([sample_en_doc], fake_llm, cache=fake_cache)
    assert fake_cache.store
    for _, stage, _, fingerprint in fake_cache.store:
        assert fingerprint == STAGE_FINGERPRINTS[stage]


async def test_cache_reuse_is_recorded_with_model_fingerprint_and_date(
    fake_llm: FakeLLMProvider, fake_cache: FakeCache
) -> None:
    """A second run records one cache reuse per cached stage result, with the entry's date."""
    doc = parse_text("Only paragraph.", file_name="a.md")
    fake_llm.set_structured_factory(StructureOutput, lambda prompt: StructureOutput(themes=["t"]))
    fake_llm.set_structured_factory(EnrichOutput, lambda prompt: EnrichOutput(hypothetical_question="q"))
    fake_llm.set_structured_factory(SynthesisOutput, lambda prompt: SynthesisOutput(holistic_summary="s"))

    first = ProvenanceRecorder()
    with recording(first):
        await run_cogarc_pipeline([doc], fake_llm, cache=fake_cache)
    assert first.events == []

    second = ProvenanceRecorder()
    with recording(second):
        await run_cogarc_pipeline([doc], fake_llm, cache=fake_cache)

    reuses = [event for event in second.events if isinstance(event, CacheReuseEvent)]
    assert [event.stage for event in reuses] == ["structure", "enrich", "synthesis"]
    synthesis = reuses[-1]
    assert synthesis.model == "synth-fake-model"
    assert synthesis.fingerprint == STAGE_FINGERPRINTS["synthesis"]
    assert synthesis.content_hash == doc.content_hash
    assert synthesis.created_at == FAKE_CREATED_AT
    assert synthesis.value == {"holistic_summary": "s"}


async def test_stratified_turns_get_positions_only_when_verbatim(
    fake_llm: FakeLLMProvider,
) -> None:
    """An answer found word for word gets its offsets; a reworded answer gets none."""
    text = "Q: How was onboarding?\nA: Fast and clear.\nQ: Pricing?\nA: Too expensive."
    doc = parse_text(text, file_name="i.md")
    fake_llm.enqueue_structured(
        StratifyOutput(
            is_interview=True,
            turns=[
                QATurn(question="How was onboarding?", answer="Fast and clear."),
                QATurn(question="Pricing?", answer="It costs too much."),
            ],
        )
    )
    found, reworded = (await run_stratify(doc, fake_llm)).chunks
    assert found.start is not None
    assert found.end is not None
    assert text[found.start : found.end] == "Fast and clear."
    assert (reworded.start, reworded.end) == (None, None)
