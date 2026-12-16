"""Tests for the practitioner suite: quotes, compare, segment, timeline, and entities."""

from __future__ import annotations

from monkey_core.models import Chunk, ParsedDocument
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
from tests.fakes import FakeLLMProvider


async def test_mine_quotes_enforces_word_limit(
    sample_interview_doc: ParsedDocument, fake_llm: FakeLLMProvider
) -> None:
    """mine_quotes drops quotes over max_words and records the surviving quote's word_count."""
    valid_quote = " ".join(["excellent"] * 10)  # exactly 10 words, within the limit
    oversized_quote = " ".join(["unacceptable"] * 75)  # 75 words, exceeds the limit

    fake_llm.enqueue_structured(
        QuoteMiningOutput(
            quotes=[
                VerbatimQuote(
                    quote=valid_quote,
                    theme="satisfaction",
                    speaker="Respondent A",
                    source_file=sample_interview_doc.file_name,
                ),
                VerbatimQuote(
                    quote=oversized_quote,
                    theme="satisfaction",
                    speaker="Respondent A",
                    source_file=sample_interview_doc.file_name,
                ),
            ]
        )
    )

    res = await mine_quotes([sample_interview_doc], fake_llm, max_words=60)

    assert res.plugin == "quote_mining"
    assert len(fake_llm.calls) == 1
    assert isinstance(res.model_id, str)
    assert res.prompt_hash
    quotes = res.data["quotes"]
    assert len(quotes) == 1
    assert quotes[0]["quote"] == valid_quote
    assert quotes[0]["word_count"] == 10


async def test_compare_segment_and_timeline_workflows(
    sample_en_doc: ParsedDocument, sample_zh_doc: ParsedDocument, fake_llm: FakeLLMProvider
) -> None:
    """compare/segment/timeline each return a provenance envelope carrying structured data."""
    fake_llm.enqueue_structured(
        SubcorpusComparisonOutput(
            shared_themes=["adoption", "pricing"],
            differential_themes=[
                DifferentialTheme(
                    theme="onboarding",
                    group_a_stance="welcomes the complexity",
                    group_b_stance="finds it overwhelming",
                    key_contrast="Depth versus simplicity.",
                )
            ],
            executive_summary="Group A and Group B diverge on onboarding.",
        )
    )
    fake_llm.enqueue_structured(
        PersonaSegmentOutput(
            personas=[
                PersonaCard(
                    persona_name="Efficiency Seeker",
                    characteristics=["time-pressured"],
                    core_needs=["speed"],
                    pain_points=["slow load times"],
                    representative_quote="I need answers in seconds.",
                    estimated_proportion=0.6,
                )
            ]
        )
    )
    fake_llm.enqueue_structured(
        TimelineOutput(
            events=[
                TimelineEntry(
                    timestamp_or_date="2024-03-01",
                    event="First public launch",
                    significance="Marked broad adoption.",
                    source_file=sample_en_doc.file_name,
                )
            ]
        )
    )

    comparison = await compare_subcorpora([sample_en_doc], [sample_zh_doc], fake_llm)
    assert comparison.plugin == "compare"
    assert isinstance(comparison.model_id, str)
    assert comparison.prompt_hash
    assert len(comparison.citations) == 2
    assert comparison.data["shared_themes"] == ["adoption", "pricing"]
    assert comparison.data["differential_themes"][0]["theme"] == "onboarding"
    assert "Group A and Group B diverge on onboarding." in comparison.summary_markdown

    segment = await segment_personas([sample_en_doc], fake_llm)
    assert segment.plugin == "segment"
    assert isinstance(segment.model_id, str)
    assert segment.prompt_hash
    assert len(segment.citations) == 1
    assert segment.data["personas"][0]["persona_name"] == "Efficiency Seeker"

    timeline = await extract_timeline([sample_en_doc], fake_llm)
    assert timeline.plugin == "timeline"
    assert isinstance(timeline.model_id, str)
    assert timeline.prompt_hash
    assert len(timeline.citations) == 1
    assert timeline.data["events"][0]["event"] == "First public launch"

    assert len(fake_llm.calls) == 3


async def test_extract_entities_enforces_doc_diversity_and_empty_guards(
    fake_llm: FakeLLMProvider,
) -> None:
    """Empty inputs make 0 LLM calls; 8 chunks across 2 docs dedupe to 2 citations with doc-diversity."""
    # Empty-input guards: all five functions short-circuit before any LLM call.
    await mine_quotes([], fake_llm)
    await compare_subcorpora([], [], fake_llm)
    await segment_personas([], fake_llm)
    await extract_timeline([], fake_llm)
    await extract_entities([], [], fake_llm)
    assert len(fake_llm.calls) == 0

    eight_chunks = [
        Chunk(chunk_id="a_c0", doc_id="doc_a", file_name="a.md", chunk_index=0, text="alpha", score=0.1),
        Chunk(chunk_id="a_c1", doc_id="doc_a", file_name="a.md", chunk_index=1, text="beta", score=0.9),
        Chunk(chunk_id="a_c2", doc_id="doc_a", file_name="a.md", chunk_index=2, text="gamma", score=0.4),
        Chunk(chunk_id="a_c3", doc_id="doc_a", file_name="a.md", chunk_index=3, text="delta", score=0.2),
        Chunk(chunk_id="b_c0", doc_id="doc_b", file_name="b.md", chunk_index=0, text="one", score=0.3),
        Chunk(chunk_id="b_c1", doc_id="doc_b", file_name="b.md", chunk_index=1, text="two", score=0.7),
        Chunk(chunk_id="b_c2", doc_id="doc_b", file_name="b.md", chunk_index=2, text="three", score=0.5),
        Chunk(chunk_id="b_c3", doc_id="doc_b", file_name="b.md", chunk_index=3, text="four", score=0.1),
    ]
    fake_llm.enqueue_structured(
        EntityExtractionOutput(
            entities=[
                ExtractedEntity(
                    name="Acme Corp",
                    entity_type="ORG",
                    role_or_context="product vendor",
                    source_file="a.md",
                ),
                ExtractedEntity(
                    name="Beta Labs",
                    entity_type="ORG",
                    role_or_context="competitor",
                    source_file="b.md",
                ),
            ]
        )
    )

    res = await extract_entities([], eight_chunks, fake_llm, entity_types=["ORG"])

    assert len(fake_llm.calls) == 1
    assert res.plugin == "entity"
    assert res.retrieval_config["enforce_doc_diversity"] is True
    assert len(res.citations) == 2
    assert res.data["entities"][0]["entity_type"] == "ORG"
