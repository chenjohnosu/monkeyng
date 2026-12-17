"""Bilingual whole-corpus sentiment distribution and named-entity stance analysis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from monkey_core.models import AnalysisResult, ParsedDocument
from monkey_core.ports import LLMProvider
from monkey_core.prompts import (
    SENTIMENT_DOCUMENT_PROMPT,
    STANCE_ENTITY_PROMPT,
    SYSTEM_ANALYST,
    prompt_hash,
    render_prompt,
)
from monkey_core.quote_check import QuoteChecker
from monkey_core.retrieval import (
    PART_TOKENS,
    analyze_full_text,
    documents_to_citations,
)

Polarity = Literal["positive", "negative", "neutral", "mixed"]
StanceLabel = Literal["supportive", "critical", "neutral", "ambivalent"]


# The model fills in the fields in this order: the evidence comes first, so that the label follows from it.
class AspectSentiment(BaseModel):
    """Aspect-level bilingual sentiment assessment with verbatim supporting quote."""

    aspect: str
    source_file: str
    evidence_quote: str
    polarity: Polarity
    score: float = Field(ge=-1.0, le=1.0)


class DocumentSentiment(BaseModel):
    """Corpus or document-level sentiment distribution with aspect breakdown."""

    aspects: list[AspectSentiment] = Field(default_factory=list)
    rationale: str
    overall_polarity: Polarity
    overall_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)


class EntityStanceItem(BaseModel):
    """Named-entity or brand stance assessment with intensity, key drivers, and verbatim quote."""

    entity: str
    source_file: str
    verbatim_quote: str
    key_drivers: list[str] = Field(default_factory=list)
    stance: StanceLabel
    intensity: float = Field(ge=0.0, le=1.0)


class EntityStanceReport(BaseModel):
    """Multi-entity stance analysis report."""

    entities: list[EntityStanceItem] = Field(default_factory=list)
    synthesis: str


async def analyze_sentiment(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    aspects: Sequence[str] | None = None,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Extract structured DocumentSentiment & AspectSentiment from the full text of every document."""
    if not docs:
        return AnalysisResult(
            plugin="sentiment",
            data={},
            summary_markdown="No documents provided for sentiment analysis.",
            model_id=llm.model_for_role("synthesis"),
            prompt_hash=prompt_hash(SENTIMENT_DOCUMENT_PROMPT, SYSTEM_ANALYST),
        )

    aspects_clause = (
        f"Focus on aspects: {', '.join(aspects)}."
        if aspects
        else "Identify the primary substantive aspects automatically."
    )

    result, parts = await analyze_full_text(
        docs,
        llm,
        DocumentSentiment,
        make_prompt=lambda part: render_prompt(
            SENTIMENT_DOCUMENT_PROMPT, aspects_clause=aspects_clause, corpus_text=part
        ),
        merge_instruction=(
            "Return the sentiment of the whole set. Merge equal aspects, and copy evidence quotes "
            f"and file names exactly. {aspects_clause}"
        ),
        part_tokens=part_tokens,
    )

    lines = [
        "# Sentiment Analysis",
        "",
        f"- **Overall polarity:** {result.overall_polarity}",
        f"- **Overall score:** {result.overall_score:+.2f}",
        f"- **Confidence:** {result.confidence:.2f}",
        f"- **Rationale:** {result.rationale}",
        "",
        "## Aspects",
        "",
    ]
    checker = QuoteChecker(docs)
    for aspect in result.aspects:
        lines.append(
            f"- **{aspect.aspect}** — {aspect.polarity} ({aspect.score:+.2f}): "
            f"“{aspect.evidence_quote}” ({aspect.source_file})"
            f"{checker.mark(aspect.evidence_quote, aspect.source_file)}"
        )
    if checker.checked:
        lines += ["", checker.summary()]

    return AnalysisResult(
        plugin="sentiment",
        data=result.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(SENTIMENT_DOCUMENT_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"full_text": True, "parts": parts},
        citations=documents_to_citations(docs),
    )


async def analyze_stance(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    target_entities: Sequence[str] | None = None,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Extract the stance toward named entities from the full text of every document."""
    if not docs:
        return AnalysisResult(
            plugin="stance",
            data={},
            summary_markdown="No documents provided for stance analysis.",
            model_id=llm.model_for_role("synthesis"),
            prompt_hash=prompt_hash(STANCE_ENTITY_PROMPT, SYSTEM_ANALYST),
        )

    entities_clause = (
        f"Focus on entities: {', '.join(target_entities)}."
        if target_entities
        else "Identify the primary named entities and brands automatically."
    )

    result, parts = await analyze_full_text(
        docs,
        llm,
        EntityStanceReport,
        make_prompt=lambda part: render_prompt(
            STANCE_ENTITY_PROMPT, entities_clause=entities_clause, corpus_text=part
        ),
        merge_instruction=(
            "Return the stance toward each entity over the whole set, with one entry per entity. Where "
            "documents disagree, say so in the synthesis. Copy quotes and file names exactly. "
            f"{entities_clause}"
        ),
        part_tokens=part_tokens,
    )

    lines = ["# Entity Stance Analysis", ""]
    checker = QuoteChecker(docs)
    for item in result.entities:
        drivers = ", ".join(item.key_drivers) if item.key_drivers else "none"
        lines.append(
            f"- **{item.entity}** — {item.stance} (intensity {item.intensity:.2f}): "
            f"“{item.verbatim_quote}” ({item.source_file}) [drivers: {drivers}]"
            f"{checker.mark(item.verbatim_quote, item.source_file)}"
        )
    if checker.checked:
        lines += ["", checker.summary()]
    lines += ["", f"**Synthesis:** {result.synthesis}", ""]

    return AnalysisResult(
        plugin="stance",
        data=result.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(STANCE_ENTITY_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"full_text": True, "parts": parts},
        citations=documents_to_citations(docs),
    )


__all__ = [
    "AspectSentiment",
    "DocumentSentiment",
    "EntityStanceItem",
    "EntityStanceReport",
    "Polarity",
    "StanceLabel",
    "analyze_sentiment",
    "analyze_stance",
]
