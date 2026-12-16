"""Whole-corpus retrieval modes: doc-diversity, selective synthesis, and map-reduce sweep."""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable, Sequence

from monkey_core.models import Chunk, Citation, ParsedDocument
from monkey_core.ports import LLMProvider, SchemaT
from monkey_core.prompts import (
    MAP_REDUCE_DOCUMENT_PROMPT,
    MAP_REDUCE_SYNTHESIS_PROMPT,
    SYSTEM_ANALYST,
    render_prompt,
)
from monkey_core.provenance import current_recorder, estimate_tokens

# About a third of the model's context window: leaves room for the instructions and the answer.
PART_TOKENS = 8000

_CUT_MARKS = ("\n\n", "\n", "。", ". ", " ")

SweepProgressCallback = Callable[[int, int], Awaitable[None] | None]


def chunks_to_citations(chunks: Sequence[Chunk], max_excerpt_chars: int = 240) -> list[Citation]:
    """Convert Chunk objects into Citation provenance records with bounded excerpts."""
    return [
        Citation(
            file_name=c.file_name,
            doc_id=c.doc_id,
            chunk_index=c.chunk_index,
            page=c.page,
            score=c.score,
            excerpt=c.text.strip()[:max_excerpt_chars],
        )
        for c in chunks
    ]


def dedupe_to_best_per_doc(chunks: Sequence[Chunk], top_k: int | None = None) -> list[Chunk]:
    """Collapse candidate chunks to the single highest-scoring chunk per document in descending score order."""
    best: dict[str, Chunk] = {}
    for c in chunks:
        key = c.doc_id or c.file_name
        current = best.get(key)
        if current is None or (c.score, -c.chunk_index) > (current.score, -current.chunk_index):
            best[key] = c
    winners = sorted(best.values(), key=lambda c: (-c.score, c.doc_id, c.chunk_index))
    if top_k is not None:
        winners = winners[:top_k]
    return winners


def select_document_summaries(
    docs: Sequence[ParsedDocument],
    ranked_chunks: Sequence[Chunk] | None = None,
    *,
    top_k_docs: int | None = None,
    fallback_max_chars: int = 2000,
) -> list[tuple[ParsedDocument, str, Citation]]:
    """Rank documents by relevance and return (doc, holistic_summary_or_raw_fallback, citation) tuples."""
    ordered: list[ParsedDocument] = list(docs)
    if ranked_chunks:
        winners = dedupe_to_best_per_doc(ranked_chunks)
        doc_ids = {d.doc_id for d in ordered}
        best_by_doc: dict[str, float] = {}
        for c in winners:
            key = c.doc_id or c.file_name
            if key in doc_ids:
                best_by_doc[key] = c.score
        if best_by_doc:
            ranked = [d for d in ordered if d.doc_id in best_by_doc]
            ranked.sort(key=lambda d: (-best_by_doc[d.doc_id], d.doc_id))
            ordered = ranked
    selected = ordered if top_k_docs is None else ordered[:top_k_docs]
    recorder = current_recorder()
    if recorder is not None:
        for doc in ordered[len(selected) :]:
            recorder.record_truncation(
                doc_id=doc.doc_id,
                reason="more documents than this step uses; this one was left out",
                kept_chars=0,
                total_chars=len(doc.markdown),
            )
    results: list[tuple[ParsedDocument, str, Citation]] = []
    for doc in selected:
        summary = doc.holistic_summary or next(
            (c.holistic_summary for c in doc.chunks if c.holistic_summary), None
        )
        if not summary:
            summary = doc.markdown[:fallback_max_chars].strip()
            if recorder is not None and len(doc.markdown) > fallback_max_chars:
                recorder.record_truncation(
                    doc_id=doc.doc_id,
                    reason="no summary; the start of the text was used instead",
                    kept_chars=fallback_max_chars,
                    total_chars=len(doc.markdown),
                )
        citation = Citation(
            file_name=doc.file_name,
            doc_id=doc.doc_id,
            excerpt=summary[:240],
        )
        results.append((doc, summary, citation))
    return results


def _split_text(text: str, max_tokens: int) -> list[str]:
    """Cut a text into pieces of at most max_tokens; the pieces joined equal the text."""
    if estimate_tokens(text) <= max_tokens or len(text) < 2:
        return [text]
    middle = len(text) // 2
    cut = middle
    for mark in _CUT_MARKS:
        places = [i + len(mark) for i in (text.rfind(mark, 0, middle), text.find(mark, middle)) if i >= 0]
        near = [place for place in places if len(text) // 4 < place < len(text) * 3 // 4]
        if near:
            cut = min(near, key=lambda place: abs(place - middle))
            break
    return _split_text(text[:cut], max_tokens) + _split_text(text[cut:], max_tokens)


def split_into_parts(texts: Sequence[tuple[str, str]], max_tokens: int) -> list[str]:
    """Pack (heading, text) pairs into parts of about max_tokens, cutting long texts but losing nothing."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    parts: list[list[str]] = [[]]
    size = 0
    for heading, text in texts:
        pieces = _split_text(text, max_tokens)
        for number, piece in enumerate(pieces, start=1):
            label = f"{heading} (part {number} of {len(pieces)})" if len(pieces) > 1 else heading
            tokens = estimate_tokens(piece)
            if parts[-1] and size + tokens > max_tokens:
                parts.append([])
                size = 0
            parts[-1].append(f"### {label}\n{piece}")
            size += tokens
    return ["\n\n".join(part) for part in parts if part]


async def combine_results(
    results: Sequence[SchemaT],
    llm: LLMProvider,
    schema: type[SchemaT],
    *,
    task_instruction: str,
    max_tokens: int = PART_TOKENS,
) -> SchemaT:
    """Merge one structured result per part into a single result; one result needs no model call."""
    if not results:
        raise ValueError("Cannot combine an empty list of results.")
    left = list(results)
    while len(left) > 1:
        groups: list[list[SchemaT]] = [[]]
        size = 0
        for result in left:
            tokens = estimate_tokens(result.model_dump_json())
            if len(groups[-1]) >= 2 and size + tokens > max_tokens:
                groups.append([])
                size = 0
            groups[-1].append(result)
            size += tokens
        merged: list[SchemaT] = []
        for group in groups:
            if len(group) == 1:
                merged.append(group[0])
                continue
            prompt = render_prompt(
                MAP_REDUCE_SYNTHESIS_PROMPT,
                task_instruction=task_instruction,
                batch_summaries="\n\n".join(
                    f"### Result {number}\n{result.model_dump_json()}"
                    for number, result in enumerate(group, start=1)
                ),
            )
            merged.append(
                await llm.generate_structured(
                    prompt, schema, system_prompt=SYSTEM_ANALYST, role="synthesis"
                )
            )
        left = merged
    return left[0]


async def fit_corpus_text(
    texts: Sequence[tuple[str, str]],
    llm: LLMProvider,
    *,
    task_instruction: str,
    max_tokens: int = 2 * PART_TOKENS,
) -> str:
    """Return the (heading, text) pairs as one text, or notes on every part when they do not fit."""
    parts = split_into_parts(texts, max_tokens)
    while len(parts) > 1:
        notes: list[tuple[str, str]] = []
        for number, part in enumerate(parts, start=1):
            prompt = render_prompt(
                MAP_REDUCE_DOCUMENT_PROMPT, task_instruction=task_instruction, batch_documents=part
            )
            note = await llm.generate_text(prompt, system_prompt=SYSTEM_ANALYST, role="synthesis")
            notes.append((f"Notes {number}", note))
        shorter = split_into_parts(notes, max_tokens)
        if len(shorter) >= len(parts):  # not shrinking: the model call records what does not fit
            return "\n\n".join(shorter)
        parts = shorter
    return "\n\n".join(parts)


async def corpus_sweep_map_reduce(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    task_instruction: str,
    reduce_schema: type[SchemaT],
    batch_size: int = 15,
    system_prompt: str = SYSTEM_ANALYST,
    on_progress: SweepProgressCallback | None = None,
) -> tuple[SchemaT, list[Citation]]:
    """Guarantee 100% corpus coverage via single-pass (<=batch_size) or batched MAP + structured REDUCE (>batch_size)."""
    if not docs:
        raise ValueError("Cannot run corpus sweep on an empty document list.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    doc_entries = select_document_summaries(docs, top_k_docs=len(docs))
    citations = [cit for _, _, cit in doc_entries]
    formatted_entries = [
        f"### Document: {doc.file_name} (doc_id={doc.doc_id})\n{summary}"
        for doc, summary, _ in doc_entries
    ]

    async def _progress(done: int, total: int) -> None:
        if on_progress is None:
            return
        outcome = on_progress(done, total)
        if inspect.isawaitable(outcome):
            await outcome

    if len(doc_entries) <= batch_size:
        prompt = render_prompt(
            MAP_REDUCE_SYNTHESIS_PROMPT,
            task_instruction=task_instruction,
            batch_summaries="\n\n".join(formatted_entries),
        )
        await _progress(1, 1)
        result = await llm.generate_structured(
            prompt, reduce_schema, system_prompt=system_prompt, role="synthesis"
        )
        return (result, citations)

    total_batches = math.ceil(len(doc_entries) / batch_size)
    batch_notes: list[str] = []
    for start in range(0, len(formatted_entries), batch_size):
        batch_no = start // batch_size + 1
        prompt = render_prompt(
            MAP_REDUCE_DOCUMENT_PROMPT,
            task_instruction=task_instruction,
            batch_documents="\n\n".join(formatted_entries[start : start + batch_size]),
        )
        batch_notes.append(
            await llm.generate_text(prompt, system_prompt=system_prompt, role="synthesis")
        )
        await _progress(batch_no, total_batches)

    reduce_prompt = render_prompt(
        MAP_REDUCE_SYNTHESIS_PROMPT,
        task_instruction=task_instruction,
        batch_summaries="\n\n---\n\n".join(batch_notes),
    )
    result = await llm.generate_structured(
        reduce_prompt, reduce_schema, system_prompt=system_prompt, role="synthesis"
    )
    return (result, citations)
