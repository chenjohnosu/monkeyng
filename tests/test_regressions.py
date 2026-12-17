"""Regression tests: analysis output content, provenance, and Ollama session cleanup."""

from __future__ import annotations

import numpy as np

from monkey_core.parser import parse_text
from monkey_core.practitioner import (
    DifferentialTheme,
    EntityExtractionOutput,
    ExtractedEntity,
    PersonaCard,
    PersonaSegmentOutput,
    QuoteMiningOutput,
    SubcorpusComparisonOutput,
    TimelineEntry,
    TimelineOutput,
    VerbatimQuote,
    compare_subcorpora,
    extract_entities,
    extract_timeline,
    mine_quotes,
    segment_personas,
)
from monkey_core.qda import CategorizeOutput, CodebookOutput, generate_codebook
from monkey_core.topics import run_topic_modeling
from tests.fakes import FakeLLMProvider

DOC = parse_text(
    "# Report\n\nBattery warranty complaints rose while charging network delays persisted.",
    file_name="a.md",
)


async def test_practitioner_summaries_show_findings_and_model_id(
    fake_llm: FakeLLMProvider,
) -> None:
    """Every practitioner summary carries the findings themselves and the model used."""
    fake_llm.enqueue_structured(
        QuoteMiningOutput(
            quotes=[VerbatimQuote(quote="QUOTE_TEXT", theme="t", speaker="s", source_file="a.md")]
        )
    )
    fake_llm.enqueue_structured(
        SubcorpusComparisonOutput(
            shared_themes=["SHARED_THEME"],
            differential_themes=[
                DifferentialTheme(
                    theme="DIFF_THEME", group_a_stance="x", group_b_stance="y", key_contrast="z"
                )
            ],
            executive_summary="overview",
        )
    )
    fake_llm.enqueue_structured(
        PersonaSegmentOutput(
            personas=[
                PersonaCard(
                    persona_name="PERSONA_NAME",
                    characteristics=[],
                    core_needs=["need"],
                    pain_points=["pain"],
                    representative_quote="q",
                    estimated_proportion=0.5,
                )
            ]
        )
    )
    fake_llm.enqueue_structured(
        TimelineOutput(
            events=[
                TimelineEntry(
                    timestamp_or_date="2025",
                    event="EVENT_NAME",
                    significance="s",
                    source_file="a.md",
                )
            ]
        )
    )
    fake_llm.enqueue_structured(
        EntityExtractionOutput(
            entities=[
                ExtractedEntity(
                    name="ENTITY_NAME", entity_type="org", role_or_context="r", source_file="a.md"
                )
            ]
        )
    )
    results = [
        (await mine_quotes([DOC], fake_llm), ["QUOTE_TEXT"]),
        (await compare_subcorpora([DOC], [DOC], fake_llm), ["SHARED_THEME", "DIFF_THEME"]),
        (await segment_personas([DOC], fake_llm), ["PERSONA_NAME", "need", "pain"]),
        (await extract_timeline([DOC], fake_llm), ["EVENT_NAME"]),
        (await extract_entities([DOC], [], fake_llm), ["ENTITY_NAME"]),
    ]
    for result, expected in results:
        assert result.model_id == fake_llm.model_for_role("synthesis")
        for text in expected:
            assert text in result.summary_markdown


def test_topic_summary_reports_topics_and_guardrail_error() -> None:
    """The topic summary lists each topic, or states why none were modeled."""
    docs = [
        parse_text(f"Passage {i} about battery warranty and charging delays.", file_name=f"{i}.md")
        for i in range(6)
    ]

    def embed(texts: list[str]) -> np.ndarray:
        return np.random.RandomState(0).rand(len(texts), 8)

    result = run_topic_modeling(docs, embedding_fn=embed)
    for topic in result.data["topics"]:
        assert topic["label"] in result.summary_markdown
    assert "Insufficient passages" in run_topic_modeling(docs[:2]).summary_markdown


async def test_codebook_covers_every_document(fake_llm: FakeLLMProvider) -> None:
    """Many documents are all sent to the model."""
    docs = [parse_text(f"Marker DOCMARK{i:02d} text.", file_name=f"{i}.md") for i in range(25)]
    fake_llm.enqueue_structured(CodebookOutput(entries=[], methodology_note="n"))
    result = await generate_codebook(docs, fake_llm, research_question="q")
    assert all(f"DOCMARK{i:02d}" in fake_llm.calls[0]["prompt"] for i in range(25))
    assert len(result.citations) == 25


def test_model_must_return_codebook_entries_and_assignments() -> None:
    """Optional lists let a constrained model skip them, so these are required in the schema."""
    assert "entries" in CodebookOutput.model_json_schema()["required"]
    assert "assignments" in CategorizeOutput.model_json_schema()["required"]
