"""Bilingual whole-corpus sentiment distribution and named-entity stance analysis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from monkey_core.models import AnalysisResult, Citation, ParsedDocument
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
    combine_results,
    corpus_sweep_map_reduce,
    fit_corpus_text,
    select_document_summaries,
    split_into_parts,
)

Polarity = Literal["positive", "negative", "neutral", "mixed"]
StanceLabel = Literal["supportive", "critical", "neutral", "ambivalent"]


class AspectSentiment(BaseModel):
    """Aspect-level bilingual sentiment assessment with verbatim supporting quote."""

    aspect: str
    polarity: Polarity
    score: float = Field(ge=-1.0, le=1.0)
    evidence_quote: str
    source_file: str


class DocumentSentiment(BaseModel):
    """Corpus or document-level sentiment distribution with aspect breakdown."""

    overall_polarity: Polarity
    overall_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    aspects: list[AspectSentiment] = Field(default_factory=list)


class EntityStanceItem(BaseModel):
    """Named-entity or brand stance assessment with intensity, key drivers, and verbatim quote."""

    entity: str
    stance: StanceLabel
    intensity: float = Field(ge=0.0, le=1.0)
    key_drivers: list[str] = Field(default_factory=list)
    verbatim_quote: str
    source_file: str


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

    parts = split_into_parts(
        [(f"Document: {doc.file_name}", doc.markdown) for doc in docs], part_tokens
    )
    results: list[DocumentSentiment] = []
    for part in parts:
        prompt = render_prompt(
            SENTIMENT_DOCUMENT_PROMPT, aspects_clause=aspects_clause, corpus_text=part
        )
        results.append(
            await llm.generate_structured(
                prompt, DocumentSentiment, system_prompt=SYSTEM_ANALYST, role="synthesis"
            )
        )
    result = await combine_results(
        results,
        llm,
        DocumentSentiment,
        task_instruction=(
            "Each result below is the sentiment of one part of the same set of documents. Return the "
            "sentiment of the whole set. Merge equal aspects, and copy evidence quotes and file names "
            f"exactly. {aspects_clause}"
        ),
        max_tokens=part_tokens,
    )
    citations = [
        Citation(file_name=doc.file_name, doc_id=doc.doc_id, excerpt=doc.markdown[:240]) for doc in docs
    ]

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
        retrieval_config={"full_text": True, "parts": len(parts)},
        citations=citations,
    )


async def analyze_stance(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    target_entities: Sequence[str] | None = None,
    sweep: bool = False,
    batch_size: int = 15,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Extract named-entity EntityStanceReport via selective synthesis or map-reduce sweep."""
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

    if sweep:
        result, citations = await corpus_sweep_map_reduce(
            docs,
            llm,
            task_instruction=f"Assess stance toward each target entity. {entities_clause}",
            reduce_schema=EntityStanceReport,
            batch_size=batch_size,
            system_prompt=SYSTEM_ANALYST,
        )
    else:
        entries = select_document_summaries(docs)
        citations = [cit for _, _, cit in entries]
        corpus_text = await fit_corpus_text(
            [(f"Document: {doc.file_name} (doc_id={doc.doc_id})", summary) for doc, summary, _ in entries],
            llm,
            task_instruction=f"Note the stance toward each entity. {entities_clause}",
            max_tokens=2 * part_tokens,
        )
        prompt = render_prompt(
            STANCE_ENTITY_PROMPT,
            entities_clause=entities_clause,
            corpus_text=corpus_text,
        )
        result = await llm.generate_structured(
            prompt, EntityStanceReport, system_prompt=SYSTEM_ANALYST, role="synthesis"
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
        retrieval_config={"prefer_synthesis": True, "sweep": sweep, "batch_size": batch_size},
        citations=citations,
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
