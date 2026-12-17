"""Ways to read a whole corpus: every document in full, in parts that fit the model."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from monkey_core.models import Chunk, Citation, ParsedDocument
from monkey_core.ports import LLMProvider, SchemaT
from monkey_core.prompts import (
    MAP_REDUCE_DOCUMENT_PROMPT,
    MAP_REDUCE_SYNTHESIS_PROMPT,
    SYSTEM_ANALYST,
    render_prompt,
)
from monkey_core.provenance import estimate_tokens

# About a third of the model's context window: leaves room for the instructions and the answer.
PART_TOKENS = 8000

_CUT_MARKS = ("\n\n", "\n", "。", ". ", " ")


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


def documents_to_citations(
    docs: Sequence[ParsedDocument], max_excerpt_chars: int = 240
) -> list[Citation]:
    """Cite every document an analysis read in full, with the start of its text as the excerpt."""
    return [
        Citation(file_name=d.file_name, doc_id=d.doc_id, excerpt=d.markdown[:max_excerpt_chars])
        for d in docs
    ]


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
                MAP_REDUCE_DOCUMENT_PROMPT,
                task_instruction=f"{task_instruction} Give the file name with every point.",
                batch_documents=part,
            )
            note = await llm.generate_text(prompt, system_prompt=SYSTEM_ANALYST, role="synthesis")
            notes.append((f"Notes {number} (cite the documents named in them, never these notes)", note))
        shorter = split_into_parts(notes, max_tokens)
        if len(shorter) >= len(parts):  # not shrinking: the model call records what does not fit
            return "\n\n".join(shorter)
        parts = shorter
    return "\n\n".join(parts)


async def read_in_parts(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    schema: type[SchemaT],
    *,
    make_prompt: Callable[[str], str],
    part_tokens: int = PART_TOKENS,
) -> list[SchemaT]:
    """Ask the same question of the full text of every document, and return one answer per part."""
    parts = split_into_parts([(f"Document: {d.file_name}", d.markdown) for d in docs], part_tokens)
    return [
        await llm.generate_structured(
            make_prompt(part), schema, system_prompt=SYSTEM_ANALYST, role="synthesis"
        )
        for part in parts
    ]


async def analyze_full_text(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    schema: type[SchemaT],
    *,
    make_prompt: Callable[[str], str],
    merge_instruction: str,
    part_tokens: int = PART_TOKENS,
) -> tuple[SchemaT, int]:
    """Read every document to its end in parts; return the merged answer and the number of parts."""
    answers = await read_in_parts(
        docs, llm, schema, make_prompt=make_prompt, part_tokens=part_tokens
    )
    merged = await combine_results(
        answers,
        llm,
        schema,
        task_instruction=(
            "Each result below comes from one part of the same set of documents. Return one result "
            f"for the whole set. {merge_instruction}"
        ),
        max_tokens=part_tokens,
    )
    return merged, len(answers)

