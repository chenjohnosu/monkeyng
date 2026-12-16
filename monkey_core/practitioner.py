"""Qualitative & market-research suite: quote_mining, compare, segment, timeline, entity."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from monkey_core.models import AnalysisResult, Chunk, Citation, ParsedDocument
from monkey_core.ports import LLMProvider
from monkey_core.prompts import (
    PRACTITIONER_COMPARE_PROMPT,
    PRACTITIONER_ENTITY_PROMPT,
    PRACTITIONER_QUOTES_PROMPT,
    PRACTITIONER_SEGMENT_PROMPT,
    PRACTITIONER_TIMELINE_PROMPT,
    SYSTEM_ANALYST,
    prompt_hash,
    render_prompt,
)
from monkey_core.quote_check import QuoteChecker
from monkey_core.retrieval import (
    PART_TOKENS,
    chunks_to_citations,
    dedupe_to_best_per_doc,
    fit_corpus_text,
    select_document_summaries,
    split_into_parts,
)


class VerbatimQuote(BaseModel):
    """Report-ready verbatim respondent quote (<60 words) linked to theme and source."""

    quote: str
    theme: str
    speaker: str | None = None
    source_file: str
    word_count: int = 0


class QuoteMiningOutput(BaseModel):
    """Structured quote mining output."""

    quotes: list[VerbatimQuote] = Field(default_factory=list)


class DifferentialTheme(BaseModel):
    """Cross-subcorpus thematic contrast between Group A and Group B."""

    theme: str
    group_a_stance: str
    group_b_stance: str
    key_contrast: str


class SubcorpusComparisonOutput(BaseModel):
    """Structured differential analysis across two sub-corpora."""

    shared_themes: list[str] = Field(default_factory=list)
    differential_themes: list[DifferentialTheme] = Field(default_factory=list)
    executive_summary: str


class PersonaCard(BaseModel):
    """Qualitative respondent segment / persona card with estimated corpus share."""

    persona_name: str
    characteristics: list[str] = Field(default_factory=list)
    core_needs: list[str] = Field(default_factory=list)
    pain_points: list[str] = Field(default_factory=list)
    representative_quote: str
    estimated_proportion: float = Field(ge=0.0, le=1.0)


class PersonaSegmentOutput(BaseModel):
    """Structured persona segmentation output."""

    personas: list[PersonaCard] = Field(default_factory=list)


class TimelineEntry(BaseModel):
    """Chronological event extracted from corpus documents."""

    timestamp_or_date: str
    event: str
    significance: str
    source_file: str


class TimelineOutput(BaseModel):
    """Structured chronological timeline output."""

    events: list[TimelineEntry] = Field(default_factory=list)


class ExtractedEntity(BaseModel):
    """Typed named entity extracted across diverse corpus documents."""

    name: str
    entity_type: str
    role_or_context: str
    source_file: str


class EntityExtractionOutput(BaseModel):
    """Structured entity extraction output."""

    entities: list[ExtractedEntity] = Field(default_factory=list)


def _quote_length(text: str) -> int:
    """Count CJK characters per character and remaining non-CJK whitespace-separated words."""
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    remainder = len(re.sub(r"[一-鿿]", " ", text).split())
    return cjk + remainder


def _empty_result(plugin: str, template: str, llm: LLMProvider) -> AnalysisResult:
    """Build the empty-data AnalysisResult envelope returned when inputs are empty."""
    return AnalysisResult(
        plugin=plugin,
        data={},
        summary_markdown="No documents provided.",
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(template, SYSTEM_ANALYST),
    )


async def _summary_text(
    entries: Sequence[tuple[ParsedDocument, str, Citation]],
    llm: LLMProvider,
    task_instruction: str,
    max_tokens: int,
) -> str:
    """Render every document summary as one labeled text, or as notes when they do not fit."""
    return await fit_corpus_text(
        [(f"Document: {doc.file_name}", summary) for doc, summary, _ in entries],
        llm,
        task_instruction=task_instruction,
        max_tokens=max_tokens,
    )


def _merge_entities(entities: Sequence[ExtractedEntity]) -> list[ExtractedEntity]:
    """Join equal names found in different parts, keeping every type, role and source."""
    merged: dict[str, ExtractedEntity] = {}
    for entity in entities:
        key = entity.name.strip().casefold()
        known = merged.get(key)
        if known is None:
            merged[key] = entity.model_copy()
            continue
        if entity.entity_type.casefold() not in known.entity_type.casefold().split(", "):
            known.entity_type += f", {entity.entity_type}"
        if entity.role_or_context not in known.role_or_context.split("; "):
            known.role_or_context += f"; {entity.role_or_context}"
        if entity.source_file not in known.source_file.split(", "):
            known.source_file += f", {entity.source_file}"
    return list(merged.values())


async def mine_quotes(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    topic_focus: str = "",
    max_words: int = 60,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Mine verbatim quotes (each <= max_words words) from the full text of every document."""
    if not docs:
        return _empty_result("quote_mining", PRACTITIONER_QUOTES_PROMPT, llm)

    parts = split_into_parts([(f"Passage from {d.file_name}", d.markdown) for d in docs], part_tokens)
    kept: list[VerbatimQuote] = []
    seen: set[str] = set()
    for part in parts:
        prompt = render_prompt(
            PRACTITIONER_QUOTES_PROMPT,
            topic_focus=topic_focus,
            max_words=max_words,
            corpus_text=part,
        )
        answer = await llm.generate_structured(
            prompt, QuoteMiningOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
        )
        for quote in answer.quotes:
            quote.word_count = _quote_length(quote.quote)
            key = " ".join(quote.quote.split()).casefold()
            if 0 < quote.word_count <= max_words and key not in seen:
                seen.add(key)
                kept.append(quote)
    output = QuoteMiningOutput(quotes=kept)
    lines = ["## Quote Mining"]
    checker = QuoteChecker(docs)
    for quote in kept:
        speaker = f" — {quote.speaker}" if quote.speaker else ""
        lines.append(
            f'- **{quote.theme}**: "{quote.quote}"{speaker} '
            f"({quote.source_file}, {quote.word_count} words)"
            f"{checker.mark(quote.quote, quote.source_file)}"
        )
    if checker.checked:
        lines += ["", checker.summary()]
    if not kept:
        lines.append("- No quotes within the requested word limit.")
    return AnalysisResult(
        plugin="quote_mining",
        data=output.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(PRACTITIONER_QUOTES_PROMPT, SYSTEM_ANALYST),
        retrieval_config={
            "topic_focus": topic_focus,
            "max_words": max_words,
            "parts": len(parts),
        },
        citations=chunks_to_citations([c for d in docs for c in d.chunks]),
    )


async def compare_subcorpora(
    group_a_docs: Sequence[ParsedDocument],
    group_b_docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    group_a_label: str = "Group A",
    group_b_label: str = "Group B",
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Differential thematic analysis of two sub-corpora built from document summaries."""
    if not group_a_docs or not group_b_docs:
        return _empty_result("compare", PRACTITIONER_COMPARE_PROMPT, llm)

    group_a_entries = select_document_summaries(group_a_docs)
    group_b_entries = select_document_summaries(group_b_docs)
    task = "Note the themes, positions and contrasts in these documents."
    prompt = render_prompt(
        PRACTITIONER_COMPARE_PROMPT,
        group_a_label=group_a_label,
        group_a_text=await _summary_text(group_a_entries, llm, task, part_tokens),
        group_b_label=group_b_label,
        group_b_text=await _summary_text(group_b_entries, llm, task, part_tokens),
    )
    output = await llm.generate_structured(
        prompt, SubcorpusComparisonOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
    )
    citations = [cit for _, _, cit in group_a_entries] + [cit for _, _, cit in group_b_entries]
    lines = ["## Subcorpus Comparison", "", output.executive_summary]
    if output.shared_themes:
        lines += ["", f"**Shared themes ({group_a_label} / {group_b_label}):**"]
        lines += [f"- {theme}" for theme in output.shared_themes]
    if output.differential_themes:
        lines += ["", "**Differential themes:**"]
        lines += [
            f"- **{theme.theme}** — {group_a_label}: {theme.group_a_stance} | "
            f"{group_b_label}: {theme.group_b_stance} | {theme.key_contrast}"
            for theme in output.differential_themes
        ]
    return AnalysisResult(
        plugin="compare",
        data=output.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(PRACTITIONER_COMPARE_PROMPT, SYSTEM_ANALYST),
        citations=citations,
    )


async def segment_personas(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    max_personas: int = 4,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Segment the corpus audience into persona cards with estimated shares."""
    if not docs:
        return _empty_result("segment", PRACTITIONER_SEGMENT_PROMPT, llm)

    entries = select_document_summaries(docs)
    prompt = render_prompt(
        PRACTITIONER_SEGMENT_PROMPT,
        max_personas=max_personas,
        corpus_text=await _summary_text(
            entries,
            llm,
            "Note who speaks in each document, with their needs, pain points and telling quotes.",
            2 * part_tokens,
        ),
    )
    output = await llm.generate_structured(
        prompt, PersonaSegmentOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
    )
    citations = [cit for _, _, cit in entries]
    lines = ["## Persona Segmentation"]
    checker = QuoteChecker(docs)
    for persona in output.personas:
        lines.append(
            f"- **{persona.persona_name}** (~{persona.estimated_proportion:.0%} of corpus): "
            f'"{persona.representative_quote}"{checker.mark(persona.representative_quote)}'
        )
        if persona.core_needs:
            lines.append(f"  - Core needs: {', '.join(persona.core_needs)}")
        if persona.pain_points:
            lines.append(f"  - Pain points: {', '.join(persona.pain_points)}")
    if checker.checked:
        lines += ["", checker.summary()]
    if not output.personas:
        lines.append("- No distinct personas identified.")
    return AnalysisResult(
        plugin="segment",
        data=output.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(PRACTITIONER_SEGMENT_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"max_personas": max_personas},
        citations=citations,
    )


async def extract_timeline(
    docs: Sequence[ParsedDocument], llm: LLMProvider, *, part_tokens: int = PART_TOKENS
) -> AnalysisResult:
    """Build a chronological event timeline from the corpus documents."""
    if not docs:
        return _empty_result("timeline", PRACTITIONER_TIMELINE_PROMPT, llm)

    entries = select_document_summaries(docs)
    prompt = render_prompt(
        PRACTITIONER_TIMELINE_PROMPT,
        corpus_text=await _summary_text(
            entries, llm, "List every dated event with its date and file name.", 2 * part_tokens
        ),
    )
    output = await llm.generate_structured(
        prompt, TimelineOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
    )
    citations = [cit for _, _, cit in entries]
    lines = ["## Timeline"]
    lines += [
        f"- **{e.timestamp_or_date}** — {e.event}: {e.significance} ({e.source_file})"
        for e in output.events
    ]
    if not output.events:
        lines.append("- No dated events identified.")
    return AnalysisResult(
        plugin="timeline",
        data=output.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(PRACTITIONER_TIMELINE_PROMPT, SYSTEM_ANALYST),
        citations=citations,
    )


async def extract_entities(
    docs: Sequence[ParsedDocument],
    chunks: Sequence[Chunk],
    llm: LLMProvider,
    *,
    entity_types: Sequence[str] | None = None,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Extract typed entities from the full text of docs, or from the best given chunk per document."""
    if not docs and not chunks:
        return _empty_result("entity", PRACTITIONER_ENTITY_PROMPT, llm)

    used_chunks = dedupe_to_best_per_doc(chunks) if chunks else [c for d in docs for c in d.chunks]
    texts = (
        [(f"Passage from {c.file_name}", c.text) for c in used_chunks]
        if chunks
        else [(f"Passage from {d.file_name}", d.markdown) for d in docs if d.markdown.strip()]
    )
    if not texts:
        return _empty_result("entity", PRACTITIONER_ENTITY_PROMPT, llm)

    parts = split_into_parts(texts, part_tokens)
    found: list[ExtractedEntity] = []
    for part in parts:
        prompt = render_prompt(
            PRACTITIONER_ENTITY_PROMPT,
            entity_types=", ".join(entity_types) if entity_types else "any",
            passages=part,
        )
        answer = await llm.generate_structured(
            prompt, EntityExtractionOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
        )
        found.extend(answer.entities)
    output = EntityExtractionOutput(entities=_merge_entities(found))
    lines = ["## Entity Extraction"]
    lines += [
        f"- **{e.name}** ({e.entity_type}) — {e.role_or_context} ({e.source_file})"
        for e in output.entities
    ]
    if not output.entities:
        lines.append("- No entities identified.")
    return AnalysisResult(
        plugin="entity",
        data=output.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(PRACTITIONER_ENTITY_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"enforce_doc_diversity": bool(chunks), "parts": len(parts)},
        citations=chunks_to_citations(used_chunks),
    )
