"""Tests for whole-corpus retrieval: doc-diversity, summary selection, and map-reduce sweep."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from monkey_core.models import Chunk, ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.provenance import ProvenanceRecorder, TruncationEvent, recording
from monkey_core.retrieval import (
    corpus_sweep_map_reduce,
    dedupe_to_best_per_doc,
    select_document_summaries,
)
from tests.fakes import FakeLLMProvider


class _SweepOut(BaseModel):
    headline: str
    doc_count: int


def _make_chunk(doc_id: str, chunk_index: int, score: float) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_c{chunk_index}",
        doc_id=doc_id,
        file_name=f"{doc_id}.md",
        chunk_index=chunk_index,
        text=f"{doc_id} passage {chunk_index}",
        score=score,
    )


def test_dedupe_to_best_per_doc_collapses_fifteen_chunks_to_three() -> None:
    """Assert 15 chunks across 3 documents collapse to 3 chunks sorted by descending score."""
    chunks: list[Chunk] = []
    for doc_id, scores in (
        ("d1", [0.50, 0.60, 0.95, 0.70, 0.80]),
        ("d2", [0.40, 0.55, 0.65, 0.85, 0.50]),
        ("d3", [0.75, 0.30, 0.40, 0.50, 0.60]),
    ):
        chunks.extend(_make_chunk(doc_id, i, score) for i, score in enumerate(scores))
    assert len(chunks) == 15

    result = dedupe_to_best_per_doc(chunks)

    assert len(result) == 3
    assert [c.score for c in result] == [0.95, 0.85, 0.75]


def test_select_document_summaries_prefers_holistic_and_falls_back() -> None:
    """Assert holistic_summary is preferred when present and raw markdown is used when absent."""
    doc_with_summary = ParsedDocument(
        doc_id="s1",
        file_name="s1.md",
        markdown="Longer raw body.",
        holistic_summary="Concise synthesis.",
    )
    doc_raw = ParsedDocument(
        doc_id="s2",
        file_name="s2.md",
        markdown="Raw body paragraph.",
        holistic_summary=None,
    )

    results = select_document_summaries([doc_with_summary, doc_raw])

    assert [summary for _, summary, _ in results] == ["Concise synthesis.", "Raw body paragraph."]


async def test_corpus_sweep_single_pass_vs_batched_map_reduce(fake_llm: FakeLLMProvider) -> None:
    """Assert <=batch_size makes 1 structured call and >batch_size makes ceil(N/batch_size) MAP text calls + 1 REDUCE structured call."""
    # Single-pass mode: 3 docs with batch_size=5.
    single_docs = [
        parse_text(f"Single pass document {i}.", file_name=f"single_{i}.md", doc_id=f"single_{i}")
        for i in range(3)
    ]
    fake_llm.enqueue_structured(_SweepOut(headline="ok", doc_count=3))

    result, citations = await corpus_sweep_map_reduce(
        single_docs,
        fake_llm,
        task_instruction="Sweep the corpus.",
        reduce_schema=_SweepOut,
        batch_size=5,
    )

    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["method"] == "structured"
    assert result == _SweepOut(headline="ok", doc_count=3)
    assert [c.doc_id for c in citations] == [f"single_{i}" for i in range(3)]

    # Batched mode: 7 docs with batch_size=3 => ceil(7/3) == 3 MAP text calls + 1 REDUCE structured call.
    batch_llm = FakeLLMProvider()
    batch_docs = [
        parse_text(f"Batch document {i} body.", file_name=f"batch_{i}.md", doc_id=f"batch_{i}")
        for i in range(7)
    ]
    batch_llm.set_text_factory(lambda _: "Batch note")
    batch_llm.enqueue_structured(_SweepOut(headline="all", doc_count=7))

    batch_result, batch_citations = await corpus_sweep_map_reduce(
        batch_docs,
        batch_llm,
        task_instruction="Sweep the corpus.",
        reduce_schema=_SweepOut,
        batch_size=3,
    )

    assert [call["method"] for call in batch_llm.calls] == ["text", "text", "text", "structured"]
    assert batch_result == _SweepOut(headline="all", doc_count=7)
    assert len(batch_citations) == 7

    # Empty corpus is rejected.
    with pytest.raises(ValueError, match="empty document list"):
        await corpus_sweep_map_reduce(
            [],
            FakeLLMProvider(),
            task_instruction="Sweep the corpus.",
            reduce_schema=_SweepOut,
        )


def test_unsummarized_long_document_records_a_truncation() -> None:
    """Falling back to the start of a long text records a truncation; short or summarized do not."""
    long_doc = parse_text("x" * 50, file_name="long.md")
    short_doc = parse_text("short", file_name="short.md")
    summarized = parse_text("y" * 50, file_name="sum.md")
    summarized.holistic_summary = "A summary."

    rec = ProvenanceRecorder()
    with recording(rec):
        entries = select_document_summaries([long_doc, short_doc, summarized], fallback_max_chars=10)

    assert [summary for _, summary, _ in entries] == ["x" * 10, "short", "A summary."]
    assert rec.events == [
        TruncationEvent(
            seq=1,
            step="",
            doc_id=long_doc.doc_id,
            reason="no summary; the start of the text was used instead",
            kept_chars=10,
            total_chars=50,
        )
    ]
