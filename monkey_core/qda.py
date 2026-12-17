"""Grounded Theory QDA suite: codebook, axial clustering, deductive categorization, meta-synthesis."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from pydantic import BaseModel, Field
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from monkey_core.models import AnalysisResult, Chunk, ParsedDocument
from monkey_core.ports import LLMProvider
from monkey_core.prompts import (
    QDA_AXIAL_PROMPT,
    QDA_CATEGORIZE_PROMPT,
    QDA_CODEBOOK_PROMPT,
    QDA_INTERPRET_PROMPT,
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
    split_into_parts,
)


class CodebookEntry(BaseModel):
    """Single inductive or deductive Grounded Theory codebook entry."""

    code: str
    definition: str
    inclusion_criteria: str
    exclusion_criteria: str
    example_quote: str
    source_file: str


class CodebookOutput(BaseModel):
    """Structured QDA codebook output."""

    entries: list[CodebookEntry]
    methodology_note: str = ""


class AxialClusterOutput(BaseModel):
    """LLM axial coding synthesis for a single hierarchical passage cluster."""

    axial_theme: str
    core_relationship: str
    included_open_codes: list[str] = Field(default_factory=list)
    supporting_summary: str


class DeductiveAssignment(BaseModel):
    """Per-document deductive category assignment with rationale and confidence."""

    # The model fills in the fields in this order: the evidence comes before the category.
    doc_id: str
    file_name: str
    supporting_excerpt: str
    rationale: str
    assigned_category: str
    confidence: float = Field(ge=0.0, le=1.0)


class CategorizeOutput(BaseModel):
    """Structured deductive categorization report."""

    assignments: list[DeductiveAssignment]
    category_counts: dict[str, int] = Field(default_factory=dict)


class InterpretOutput(BaseModel):
    """Corpus-wide Grounded Theory meta-synthesis output."""

    core_phenomenon: str
    cross_cutting_themes: list[str] = Field(default_factory=list)
    synthesis_narrative: str
    theoretical_propositions: list[str] = Field(default_factory=list)


def _empty_result(plugin: str, template: str, llm: LLMProvider) -> AnalysisResult:
    """Build a deterministic no-corpus result without any LLM call."""
    return AnalysisResult(
        plugin=plugin,
        data={},
        summary_markdown="No documents provided.",
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(template, SYSTEM_ANALYST),
    )


def _cell(text: str) -> str:
    """Make a text safe for one cell of a Markdown table."""
    return " ".join(text.split()).replace("|", "\\|")


async def generate_codebook(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    research_question: str = "",
    deductive_seed_codes: Sequence[str] | None = None,
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Build a codebook with checked example quotes from the full text of every document."""
    if not docs:
        return _empty_result("qda_codebook", QDA_CODEBOOK_PROMPT, llm)

    seed = ", ".join(deductive_seed_codes) if deductive_seed_codes else "(none)"
    out, parts = await analyze_full_text(
        docs,
        llm,
        CodebookOutput,
        make_prompt=lambda part: render_prompt(
            QDA_CODEBOOK_PROMPT,
            research_question=research_question,
            seed_codes=seed,
            corpus_text=part,
        ),
        merge_instruction=(
            "Build one qualitative codebook. Merge codes only when they mean the same thing, and keep "
            "every other code, also one found in a single document. Copy one example_quote per code "
            "exactly. In source_file, list every file named for the merged codes, separated by commas. "
            f"Research question: {research_question}. Seed codes: {seed}."
        ),
        part_tokens=part_tokens,
    )

    lines = ["# Qualitative Codebook", "", "| Code | Definition | Documents |", "| --- | --- | --- |"]
    lines += [
        f"| {_cell(e.code)} | {_cell(e.definition)} | {_cell(e.source_file)} |" for e in out.entries
    ]
    checker = QuoteChecker(docs)
    quotes = []
    for entry in out.entries:
        quote = " ".join(entry.example_quote.split())
        if quote:
            found = checker.file_of(quote)
            quotes.append(
                f"- **{entry.code}**: “{quote}” ({found or entry.source_file})"
                f"{checker.mark(quote, found or entry.source_file)}"
            )
    if quotes:
        lines += ["", "## Example quotes", "", *quotes]
    if checker.checked:
        lines += ["", checker.summary()]
    if out.methodology_note.strip():
        lines += ["", f"**Methodology note:** {out.methodology_note}"]
    return AnalysisResult(
        plugin="qda_codebook",
        data=out.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(QDA_CODEBOOK_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"full_text": True, "parts": parts},
        citations=documents_to_citations(docs),
    )


async def cluster_and_axial_code(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    n_clusters: int = 3,
    embedding_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> AnalysisResult:
    """Hierarchically cluster corpus passages and synthesize axial themes per cluster."""
    if not docs:
        return _empty_result("qda_axial", QDA_AXIAL_PROMPT, llm)

    all_chunks = [c for d in docs for c in d.chunks if c.text.strip()]
    if len(all_chunks) < 2:
        cluster_members: list[tuple[int, list[Chunk]]] = [(0, all_chunks)]
    else:
        texts = [c.embed_text for c in all_chunks]
        vectors = (
            embedding_fn(texts)
            if embedding_fn is not None
            else np.asarray(TfidfVectorizer().fit_transform(texts).toarray())
        )
        model = AgglomerativeClustering(n_clusters=min(max(2, n_clusters), len(all_chunks)))
        labels = model.fit_predict(vectors)
        by_cluster: dict[int, list[Chunk]] = {}
        for chunk, label in zip(all_chunks, labels, strict=True):
            by_cluster.setdefault(int(label), []).append(chunk)
        cluster_members = sorted(by_cluster.items())

    cluster_outputs: list[AxialClusterOutput] = []
    for cluster_id, members in cluster_members:
        open_codes = list(dict.fromkeys(code for c in members for code in c.themes))
        passages = "\n\n".join(
            f"### {c.file_name} (chunk {c.chunk_index})\n{c.text}" for c in members
        )
        prompt = render_prompt(
            QDA_AXIAL_PROMPT,
            cluster_id=cluster_id,
            open_codes=", ".join(open_codes) if open_codes else "(none)",
            passages=passages,
        )
        axial_out = await llm.generate_structured(
            prompt, AxialClusterOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
        )
        for c in members:
            c.axial_theme = axial_out.axial_theme
        cluster_outputs.append(axial_out)

    lines = ["# Axial Coding Clusters", ""]
    for (cid, _), axial_out in zip(cluster_members, cluster_outputs, strict=True):
        lines.append(f"## Cluster {cid}: {axial_out.axial_theme}")
        lines.append(f"- **Core relationship:** {axial_out.core_relationship}")
        lines.append(f"- **Included open codes:** {', '.join(axial_out.included_open_codes) or '(none)'}")
        lines.append(f"- **Supporting summary:** {axial_out.supporting_summary}")
        lines.append("")
    return AnalysisResult(
        plugin="qda_axial",
        data={
            "n_clusters": len(cluster_outputs),
            "clusters": [a.model_dump() for a in cluster_outputs],
        },
        summary_markdown="\n".join(lines).strip(),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(QDA_AXIAL_PROMPT, SYSTEM_ANALYST),
        citations=chunks_to_citations(all_chunks),
    )


def _one_per_document(
    assignments: Sequence[DeductiveAssignment], docs: Sequence[ParsedDocument]
) -> tuple[list[DeductiveAssignment], list[str]]:
    """Keep one assignment per document, and name the documents that have none.

    A long document is read in parts; its category is the one with the highest total confidence.
    """
    by_doc: dict[str, list[DeductiveAssignment]] = {doc.doc_id: [] for doc in docs}
    names = Counter(doc.file_name for doc in docs)
    by_name = {doc.file_name: doc.doc_id for doc in docs if names[doc.file_name] == 1}
    for assignment in assignments:
        doc_id = assignment.doc_id if assignment.doc_id in by_doc else by_name.get(assignment.file_name)
        if doc_id is not None:
            by_doc[doc_id].append(assignment)
    kept: list[DeductiveAssignment] = []
    missing: list[str] = []
    for doc in docs:
        found = by_doc[doc.doc_id]
        if not found:
            missing.append(doc.file_name)
            continue
        totals: dict[str, float] = {}
        for item in found:
            totals[item.assigned_category] = totals.get(item.assigned_category, 0.0) + item.confidence
        winner = max(totals, key=lambda category: totals[category])
        best = max(
            (item for item in found if item.assigned_category == winner), key=lambda i: i.confidence
        )
        kept.append(best.model_copy(update={"doc_id": doc.doc_id, "file_name": doc.file_name}))
    return kept, missing


async def categorize_deductive(
    docs: Sequence[ParsedDocument],
    chunks: Sequence[Chunk],
    llm: LLMProvider,
    *,
    categories: Sequence[str],
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Assign documents to given categories from their full text, or from the best given chunk each."""
    if not categories:
        raise ValueError("categories must be non-empty")
    if not docs and not chunks:
        return _empty_result("qda_categorize", QDA_CATEGORIZE_PROMPT, llm)

    used_chunks = dedupe_to_best_per_doc(chunks) if chunks else [c for d in docs for c in d.chunks]
    texts = (
        [(f"{c.file_name} (doc_id={c.doc_id})", c.text) for c in used_chunks]
        if chunks
        else [(f"{d.file_name} (doc_id={d.doc_id})", d.markdown) for d in docs]
    )
    parts = split_into_parts(texts, part_tokens)
    assignments: list[DeductiveAssignment] = []
    for part in parts:
        prompt = render_prompt(
            QDA_CATEGORIZE_PROMPT, categories=", ".join(categories), documents=part
        )
        out = await llm.generate_structured(
            prompt, CategorizeOutput, system_prompt=SYSTEM_ANALYST, role="synthesis"
        )
        assignments.extend(out.assignments)
    missing: list[str] = []
    if not chunks:
        assignments, missing = _one_per_document(assignments, docs)
    category_counts = dict(Counter(a.assigned_category for a in assignments))
    lines = ["# Deductive Categorization", ""]
    lines += [f"- **{a.assigned_category}** — {a.file_name} (confidence {a.confidence:.2f}): {a.rationale}" for a in assignments]
    lines += ["", f"**Category counts:** {', '.join(f'{k}: {v}' for k, v in category_counts.items()) or '(none)'}"]
    if missing:
        lines += ["", f"**Not categorized:** the model gave no category for {', '.join(missing)}."]
    return AnalysisResult(
        plugin="qda_categorize",
        data={
            "assignments": [a.model_dump() for a in assignments],
            "category_counts": category_counts,
        },
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(QDA_CATEGORIZE_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"enforce_doc_diversity": bool(chunks), "parts": len(parts)},
        citations=chunks_to_citations(used_chunks),
    )


async def interpret_meta_synthesis(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    research_question: str = "",
    part_tokens: int = PART_TOKENS,
) -> AnalysisResult:
    """Interpret the whole study from the full text (core phenomenon and propositions)."""
    if not docs:
        return _empty_result("qda_interpret", QDA_INTERPRET_PROMPT, llm)

    out, parts = await analyze_full_text(
        docs,
        llm,
        InterpretOutput,
        make_prompt=lambda part: render_prompt(
            QDA_INTERPRET_PROMPT, research_question=research_question, corpus_text=part
        ),
        merge_instruction=(
            "Produce one higher-order interpretation of the study. Keep differences and exceptions "
            "between the documents, with the names of the documents. "
            f"Research question: {research_question}."
        ),
        part_tokens=part_tokens,
    )

    lines = ["# Meta-Synthesis Interpretation", "", f"**Core phenomenon:** {out.core_phenomenon}", ""]
    lines += [f"- {t}" for t in out.cross_cutting_themes]
    lines += ["", out.synthesis_narrative, "", "## Theoretical Propositions", ""]
    lines += [f"{i}. {p}" for i, p in enumerate(out.theoretical_propositions, start=1)]
    return AnalysisResult(
        plugin="qda_interpret",
        data=out.model_dump(),
        summary_markdown="\n".join(lines),
        model_id=llm.model_for_role("synthesis"),
        prompt_hash=prompt_hash(QDA_INTERPRET_PROMPT, SYSTEM_ANALYST),
        retrieval_config={"full_text": True, "parts": parts},
        citations=documents_to_citations(docs),
    )


__all__ = [
    "AxialClusterOutput",
    "CategorizeOutput",
    "CodebookEntry",
    "CodebookOutput",
    "DeductiveAssignment",
    "InterpretOutput",
    "categorize_deductive",
    "cluster_and_axial_code",
    "generate_codebook",
    "interpret_meta_synthesis",
]
