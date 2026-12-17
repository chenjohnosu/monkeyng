"""Qualitative & market-research suite: quote_mining, compare, segment, timeline, entity."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from monkey_core.models import AnalysisResult, Chunk, ParsedDocument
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
    analyze_full_text,
    chunks_to_citations,
    dedupe_to_best_per_doc,
    documents_to_citations,
    fit_corpus_text,
    read_in_parts,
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


async def _group_text(docs: Sequence[ParsedDocument], llm: LLMProvider, max_tokens: int) -> str:
    """Return the full text of a group, or notes on every part of it when it does not fit."""
    return await fit_corpus_text(
        [(f"Document: {doc.file_name}", doc.markdown) for doc in docs],
        llm,
        task_instruction="Note the themes, positions and contrasts in these documents.",
        max_tokens=max_tokens,
    )


_YEAR = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH_NAME = re.compile(rf"\b({'|'.join(_MONTHS)})[a-z]*\b", re.IGNORECASE)
_ISO_REST = re.compile(r"^\s*[-/.年]\s*(\d{1,2})(?!\d)(?:\s*[-/.月]\s*(\d{1,2})(?!\d))?")
_DAY = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?(?!\d)")


def _date_key(text: str) -> tuple[int, int, int]:
    """Return (year, month, day) for sorting, 0 where unknown; a text without a year sorts last."""
    year = _YEAR.search(text)
    if year is None:
        return (9999, 0, 0)
    month = day = 0
    iso = _ISO_REST.match(text[year.end() :])
    name = _MONTH_NAME.search(text)
    if iso and 1 <= int(iso[1]) <= 12:
        month, day = int(iso[1]), int(iso[2] or 0)
    elif name:
        month = _MONTHS.index(name[1].casefold()) + 1
        found = _DAY.search(text.replace(year[0], " ", 1))
        day = int(found[1]) if found else 0
    return (int(year[0]), month, day)


def _merge_events(events: Sequence[TimelineEntry]) -> list[TimelineEntry]:
    """Put the events of all parts in order of date, each once; undated ones keep their order at the end."""
    unique: dict[tuple[str, str, str], TimelineEntry] = {}
    for event in events:
        key = (event.timestamp_or_date.casefold(), event.event.casefold(), event.source_file)
        unique.setdefault(key, event)
    return sorted(unique.values(), key=lambda event: _date_key(event.timestamp_or_date))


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

    answers = await read_in_parts(
        docs,
        llm,
        QuoteMiningOutput,
        make_prompt=lambda part: render_prompt(
            PRACTITIONER_QUOTES_PROMPT, topic_focus=topic_focus, max_words=max_words, corpus_text=part
        ),
        part_tokens=part_tokens,
    )
    kept: list[VerbatimQuote] = []
    seen: set[str] = set()
    for answer in answers:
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
            "parts": len(answers),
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
    """Differential thematic analysis of two sub-corpora, from their full text."""
    if not group_a_docs or not group_b_docs:
        return _empty_result("compare", PRACTITIONER_COMPARE_PROMPT, llm)

    prompt = render_prompt(
        PRACTITIONER_COMPARE_PROMPT,
        group_a_label=group_a_label,
        group_a_text=await _group_text(group_a_docs, llm, part_tokens),
        group_b_label=group_b_label,
        group_b_text=await _group_text(group_b_docs, llm, part_tokens),
    )
    output = await llm.generate_structured(
        prompt, SubcorpusComparisonOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
    )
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
        retrieval_config={"full_text": True},
        citations=documents_to_citations([*group_a_docs, *group_b_docs]),
    )


async def segment_personas(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    max_personas: int = 4,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Group the people in the full text into persona cards with estimated shares."""
    if not docs:
        return _empty_result("segment", PRACTITIONER_SEGMENT_PROMPT, llm)

    output, parts = await analyze_full_text(
        docs,
        llm,
        PersonaSegmentOutput,
        make_prompt=lambda part: render_prompt(
            PRACTITIONER_SEGMENT_PROMPT, max_personas=max_personas, corpus_text=part
        ),
        merge_instruction=(
            f"Merge similar personas into at most {max_personas} for the whole set. Estimate each "
            "proportion over the whole set, and copy one representative_quote per persona exactly."
        ),
        part_tokens=part_tokens,
    )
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
        retrieval_config={"max_personas": max_personas, "full_text": True, "parts": parts},
        citations=documents_to_citations(docs),
    )


async def extract_timeline(
    docs: Sequence[ParsedDocument], llm: LLMProvider, *, part_tokens: int = PART_TOKENS
) -> AnalysisResult:
    """List the events in the full text of every document, in order of date."""
    if not docs:
        return _empty_result("timeline", PRACTITIONER_TIMELINE_PROMPT, llm)

    answers = await read_in_parts(
        docs,
        llm,
        TimelineOutput,
        make_prompt=lambda part: render_prompt(PRACTITIONER_TIMELINE_PROMPT, corpus_text=part),
        part_tokens=part_tokens,
    )
    output = TimelineOutput(events=_merge_events([e for answer in answers for e in answer.events]))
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
        retrieval_config={"full_text": True, "parts": len(answers)},
        citations=documents_to_citations(docs),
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
