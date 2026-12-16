"""Tests for monkey_core typed domain models (hashing, enrichment, provenance)."""

from __future__ import annotations

from monkey_core.models import (
    AnalysisResult,
    Chunk,
    Citation,
    ParsedDocument,
    compute_content_hash,
)


def test_compute_content_hash_deterministic() -> None:
    """Verify SHA-256 hex length of 64 and deterministic output for EN and ZH strings."""
    assert len(compute_content_hash("hello")) == 64
    assert compute_content_hash("hello") == compute_content_hash("hello")
    zh = "你好，世界"
    assert len(compute_content_hash(zh)) == 64
    assert compute_content_hash(zh) == compute_content_hash(zh)


def test_chunk_embed_text_with_and_without_enrichment() -> None:
    """Verify Chunk.embed_text omits empty fields and appends themes, axial_theme, and hypothetical_question in order."""
    plain = Chunk(
        chunk_id="c1",
        doc_id="d1",
        file_name="a.md",
        chunk_index=0,
        text="Raw body.",
    )
    assert plain.embed_text == "Raw body."

    enriched = Chunk(
        chunk_id="c2",
        doc_id="d1",
        file_name="a.md",
        chunk_index=1,
        text="Raw body.",
        themes=["pricing", "ux"],
        axial_theme="Cost Friction",
        hypothetical_question="Why did users churn?",
    )
    expected = (
        "Raw body.\n"
        "Themes: pricing, ux\n"
        "Axial Theme: Cost Friction\n"
        "Question: Why did users churn?"
    )
    assert enriched.embed_text == expected


def test_parsed_document_auto_populates_content_hash() -> None:
    """Verify ParsedDocument auto-fills content_hash from markdown and preserves explicit content_hash."""
    doc = ParsedDocument(doc_id="d1", file_name="a.md", markdown="# Title")
    assert doc.content_hash == compute_content_hash("# Title")

    explicit = ParsedDocument(
        doc_id="d2",
        file_name="b.md",
        markdown="# Title",
        content_hash="explicit-hash",
    )
    assert explicit.content_hash == "explicit-hash"


def test_analysis_result_provenance_serialization() -> None:
    """Verify AnalysisResult round-trips Citation list, model_id, prompt_hash, retrieval_config, and created_at via model_dump_json."""
    citation = Citation(file_name="a.md", doc_id="d1", chunk_index=2)
    result = AnalysisResult(
        plugin="qda",
        data={"score": 1.0},
        model_id="claude-test",
        prompt_hash="ph-123",
        retrieval_config={"top_k": 5},
        citations=[citation],
    )
    reloaded = AnalysisResult.model_validate_json(result.model_dump_json())
    assert reloaded.model_id == "claude-test"
    assert reloaded.prompt_hash == "ph-123"
    assert reloaded.retrieval_config == {"top_k": 5}
    assert reloaded.citations[0].file_name == "a.md"
    assert reloaded.created_at == result.created_at
