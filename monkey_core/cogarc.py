"""4-stage Cognitive Architect pipeline (stratify -> structure -> enrich -> synthesis)."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

from monkey_core.models import Chunk, ParsedDocument, compute_content_hash
from monkey_core.ports import CacheStore, LLMProvider
from monkey_core.prompts import (
    COGARC_ENRICH_PROMPT,
    COGARC_STRATIFY_PROMPT,
    COGARC_STRUCTURE_PROMPT,
    COGARC_SYNTHESIS_PROMPT,
    SYSTEM_ANALYST,
    render_prompt,
    stage_fingerprint,
)
from monkey_core.provenance import current_recorder

CogArcStage = Literal["stratify", "structure", "enrich", "synthesis"]
ProgressCallback = Callable[[str, int, int], Awaitable[None] | None]

_INTERVIEW_TURN_RE = re.compile(
    r"(?mi)^\s*"
    r"(interviewer|interviewee|moderator|respondent|participant|q|a|訪員|访员|受訪者|受访者|问|答)"
    r"\s*[:：]"
)


class QATurn(BaseModel):
    """Single stratified interviewer question and respondent answer pair."""

    question: str
    answer: str
    speaker: str | None = None


class StratifyOutput(BaseModel):
    """Structured output for CogArc Stage 0 (Data Unitizing)."""

    is_interview: bool
    turns: list[QATurn] = Field(default_factory=list)


class StructureOutput(BaseModel):
    """Structured output for CogArc Stage 1 (Open Coding: 2-4 conceptual themes)."""

    themes: list[str]


class EnrichOutput(BaseModel):
    """Structured output for CogArc Stage 2 (HyDE / Memoing)."""

    hypothetical_question: str


class SynthesisOutput(BaseModel):
    """Structured output for CogArc Stage 3 (Holistic Document Summarization)."""

    holistic_summary: str


STAGE_FINGERPRINTS: dict[str, str] = {
    "stratify": stage_fingerprint(COGARC_STRATIFY_PROMPT, SYSTEM_ANALYST, StratifyOutput),
    "structure": stage_fingerprint(COGARC_STRUCTURE_PROMPT, SYSTEM_ANALYST, StructureOutput),
    "enrich": stage_fingerprint(COGARC_ENRICH_PROMPT, SYSTEM_ANALYST, EnrichOutput),
    "synthesis": stage_fingerprint(COGARC_SYNTHESIS_PROMPT, SYSTEM_ANALYST, SynthesisOutput),
}


def _cached_value(
    cache: CacheStore | None,
    resume: bool,
    content_hash: str,
    stage: CogArcStage,
    model_id: str,
) -> dict[str, Any] | None:
    """Return a cached stage value (recording its reuse for provenance), or None on a miss."""
    if cache is None or not resume:
        return None
    entry = cache.get_entry(content_hash, stage, model_id, fingerprint=STAGE_FINGERPRINTS[stage])
    if entry is None:
        return None
    value = dict(entry["value"])
    recorder = current_recorder()
    if recorder is not None:
        recorder.record_cache_reuse(
            stage=stage,
            model=str(entry.get("model_id", model_id)),
            fingerprint=str(entry.get("fingerprint", STAGE_FINGERPRINTS[stage])),
            content_hash=content_hash,
            created_at=entry.get("created_at"),
            value=value,
        )
    return value


def _answer_span(markdown: str, answer: str) -> tuple[int | None, int | None]:
    """Return the (start, end) offsets of the answer's first verbatim occurrence, or (None, None)."""
    start = markdown.find(answer) if answer else -1
    if start < 0:
        return None, None
    return start, start + len(answer)


def looks_like_interview(text: str) -> bool:
    """Return True when text contains >=2 explicit speaker/Q&A turn prefixes."""
    return len(_INTERVIEW_TURN_RE.findall(text)) >= 2


async def run_stratify(
    doc: ParsedDocument,
    llm: LLMProvider,
    *,
    cache: CacheStore | None = None,
    resume: bool = True,
) -> ParsedDocument:
    """Stage 0: unitize an interview transcript into question/answer chunk turns."""
    if not looks_like_interview(doc.markdown):
        return doc.model_copy(deep=True)
    model_id = llm.model_for_role("stratify")
    cached = _cached_value(cache, resume, doc.content_hash, "stratify", model_id)
    if cached is not None:
        out = StratifyOutput.model_validate(cached)
    else:
        out = await llm.generate_structured(
            render_prompt(COGARC_STRATIFY_PROMPT, text=doc.markdown),
            StratifyOutput,
            system_prompt=SYSTEM_ANALYST,
            role="stratify",
        )
        if cache is not None:
            cache.set(
                doc.content_hash,
                "stratify",
                model_id,
                out.model_dump(),
                fingerprint=STAGE_FINGERPRINTS["stratify"],
            )
    new_doc = doc.model_copy(deep=True)
    if out.is_interview and out.turns:
        new_doc.chunks = [
            Chunk(
                chunk_id=f"{doc.doc_id}_qa{idx}",
                doc_id=doc.doc_id,
                file_name=doc.file_name,
                chunk_index=idx,
                text=turn.answer,
                start=_answer_span(doc.markdown, turn.answer)[0],
                end=_answer_span(doc.markdown, turn.answer)[1],
                question=turn.question,
                speaker=turn.speaker or "Interviewee",
            )
            for idx, turn in enumerate(out.turns)
        ]
    return new_doc


async def run_structure(
    doc: ParsedDocument,
    llm: LLMProvider,
    *,
    cache: CacheStore | None = None,
    resume: bool = True,
) -> ParsedDocument:
    """Stage 1: open-code every chunk into 2-4 conceptual themes."""
    new_doc = doc.model_copy(deep=True)
    for chunk in new_doc.chunks:
        c_hash = compute_content_hash(chunk.text)
        model_id = llm.model_for_role("structure")
        cached = _cached_value(cache, resume, c_hash, "structure", model_id)
        if cached is not None:
            out = StructureOutput.model_validate(cached)
        else:
            out = await llm.generate_structured(
                render_prompt(COGARC_STRUCTURE_PROMPT, chunk_text=chunk.text),
                StructureOutput,
                system_prompt=SYSTEM_ANALYST,
                role="structure",
            )
            if cache is not None:
                cache.set(
                    c_hash,
                    "structure",
                    model_id,
                    out.model_dump(),
                    fingerprint=STAGE_FINGERPRINTS["structure"],
                )
        chunk.themes = out.themes
    return new_doc


async def run_enrich(
    doc: ParsedDocument,
    llm: LLMProvider,
    *,
    cache: CacheStore | None = None,
    resume: bool = True,
) -> ParsedDocument:
    """Stage 2: derive one hypothetical question per chunk from its themes (HyDE)."""
    new_doc = doc.model_copy(deep=True)
    for chunk in new_doc.chunks:
        c_hash = compute_content_hash(f"{chunk.text}|{'|'.join(chunk.themes)}")
        model_id = llm.model_for_role("enrich")
        cached = _cached_value(cache, resume, c_hash, "enrich", model_id)
        if cached is not None:
            out = EnrichOutput.model_validate(cached)
        else:
            out = await llm.generate_structured(
                render_prompt(
                    COGARC_ENRICH_PROMPT,
                    themes="|".join(chunk.themes),
                    chunk_text=chunk.text,
                ),
                EnrichOutput,
                system_prompt=SYSTEM_ANALYST,
                role="enrich",
            )
            if cache is not None:
                cache.set(
                    c_hash,
                    "enrich",
                    model_id,
                    out.model_dump(),
                    fingerprint=STAGE_FINGERPRINTS["enrich"],
                )
        chunk.hypothetical_question = out.hypothetical_question
    return new_doc


async def run_synthesis(
    doc: ParsedDocument,
    llm: LLMProvider,
    *,
    cache: CacheStore | None = None,
    resume: bool = True,
) -> ParsedDocument:
    """Stage 3: summarize the whole document and stamp the summary on every chunk."""
    model_id = llm.model_for_role("synthesis")
    cached = _cached_value(cache, resume, doc.content_hash, "synthesis", model_id)
    if cached is not None:
        out = SynthesisOutput.model_validate(cached)
    else:
        out = await llm.generate_structured(
            render_prompt(
                COGARC_SYNTHESIS_PROMPT,
                file_name=doc.file_name,
                document_text=doc.markdown,
            ),
            SynthesisOutput,
            system_prompt=SYSTEM_ANALYST,
            role="synthesis",
        )
        if cache is not None:
            cache.set(
                doc.content_hash,
                "synthesis",
                model_id,
                out.model_dump(),
                fingerprint=STAGE_FINGERPRINTS["synthesis"],
            )
    new_doc = doc.model_copy(deep=True)
    new_doc.holistic_summary = out.holistic_summary
    for chunk in new_doc.chunks:
        chunk.holistic_summary = out.holistic_summary
    return new_doc


_STAGE_FUNCTIONS: dict[
    CogArcStage,
    Callable[..., Awaitable[ParsedDocument]],
] = {
    "stratify": run_stratify,
    "structure": run_structure,
    "enrich": run_enrich,
    "synthesis": run_synthesis,
}


async def run_cogarc_pipeline(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    cache: CacheStore | None = None,
    stages: Sequence[CogArcStage] = ("stratify", "structure", "enrich", "synthesis"),
    resume: bool = True,
    on_progress: ProgressCallback | None = None,
) -> list[ParsedDocument]:
    """Run the configured CogArc stages over every document, reporting progress."""
    results: list[ParsedDocument] = list(docs)
    for stage in stages:
        stage_fn = _STAGE_FUNCTIONS[stage]
        for idx, doc in enumerate(results):
            results[idx] = await stage_fn(doc, llm, cache=cache, resume=resume)
            if on_progress is not None:
                res = on_progress(stage, idx + 1, len(docs))
                if inspect.isawaitable(res):
                    await res
    return results
