"""Tests for whole-corpus retrieval: doc-diversity and citations."""

from __future__ import annotations

from pydantic import BaseModel

from monkey_core.models import Chunk
from monkey_core.retrieval import (
    dedupe_to_best_per_doc,
)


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
