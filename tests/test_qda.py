"""Tests for monkey_core.qda: codebook, axial coding, deductive categorization, meta-synthesis."""

from __future__ import annotations

import pytest

from monkey_core.models import Chunk, ParsedDocument
from monkey_core.qda import (
    AxialClusterOutput,
    CategorizeOutput,
    CodebookEntry,
    CodebookOutput,
    DeductiveAssignment,
    InterpretOutput,
    categorize_deductive,
    cluster_and_axial_code,
    generate_codebook,
    interpret_meta_synthesis,
)
from tests.fakes import FakeLLMProvider


async def test_generate_codebook_and_empty_guard(
    sample_interview_doc: ParsedDocument, fake_llm: FakeLLMProvider
) -> None:
    """Empty corpus short-circuits without LLM calls; a normal run carries provenance."""
    empty = await generate_codebook([], fake_llm)
    assert len(fake_llm.calls) == 0
    assert empty.plugin == "qda_codebook"

    entry = CodebookEntry(
        code="grid_reliability",
        definition="Statements about grid reliability trade-offs",
        inclusion_criteria="Explicit reliability claims",
        exclusion_criteria="Price-only statements",
        example_quote="reliability improves",
        source_file="sample_interview.txt",
    )
    fake_llm.enqueue_structured(
        CodebookOutput(entries=[entry], methodology_note="Inductive coding")
    )

    res = await generate_codebook([sample_interview_doc], fake_llm)
    assert res.plugin == "qda_codebook"
    assert res.model_id == "synth-fake-model"
    assert len(res.prompt_hash) == 16
    assert len(res.citations) == 1


async def test_cluster_and_axial_code_stamps_axial_theme(
    sample_en_doc: ParsedDocument, fake_llm: FakeLLMProvider
) -> None:
    """Every clustered passage gets stamped with the axial theme from the LLM output."""
    fake_llm.set_structured_factory(
        AxialClusterOutput,
        lambda _: AxialClusterOutput(
            axial_theme="Grid Reliability",
            core_relationship="Subsidies drive storage",
            included_open_codes=["storage"],
            supporting_summary="Summary",
        ),
    )

    res = await cluster_and_axial_code([sample_en_doc], fake_llm, n_clusters=2)

    assert sample_en_doc.chunks[0].axial_theme == "Grid Reliability"
    assert res.plugin == "qda_axial"


async def test_categorize_deductive_enforces_doc_diversity(
    fake_llm: FakeLLMProvider,
) -> None:
    """Six chunks from two documents collapse to one citation per document; empty categories rejected."""
    six_chunks = [
        Chunk(
            chunk_id=f"chunk_{i}",
            doc_id="d1" if i < 3 else "d2",
            file_name="a.md" if i < 3 else "b.md",
            chunk_index=i,
            text=f"passage {i}",
            score=1.0 / (i + 1),
        )
        for i in range(6)
    ]
    fake_llm.enqueue_structured(
        CategorizeOutput(
            assignments=[
                DeductiveAssignment(
                    doc_id="d1",
                    file_name="a.md",
                    assigned_category="Policy",
                    confidence=0.9,
                    rationale="r",
                    supporting_excerpt="e",
                )
            ]
        )
    )

    res = await categorize_deductive(
        [], six_chunks, fake_llm, categories=["Policy", "Market"]
    )
    assert len(res.citations) == 2

    with pytest.raises(ValueError, match="categories"):
        await categorize_deductive([], six_chunks, fake_llm, categories=[])


async def test_interpret_meta_synthesis_sweep_and_provenance(
    sample_en_doc: ParsedDocument,
    sample_zh_doc: ParsedDocument,
    fake_llm: FakeLLMProvider,
) -> None:
    """Sweep mode with batch_size=1 makes two MAP calls plus one REDUCE call."""
    fake_llm.set_text_factory(lambda _: "MAP batch summary")
    fake_llm.enqueue_structured(
        InterpretOutput(
            core_phenomenon="Subsidy-driven storage adoption",
            cross_cutting_themes=["reliability"],
            synthesis_narrative="Narrative across the corpus.",
            theoretical_propositions=["Subsidies accelerate deployment"],
        )
    )

    res = await interpret_meta_synthesis(
        [sample_en_doc, sample_zh_doc], fake_llm, sweep=True, batch_size=1
    )

    map_calls = [call for call in fake_llm.calls if call["method"] == "text"]
    reduce_calls = [
        call
        for call in fake_llm.calls
        if call["method"] == "structured" and call["schema"] == "InterpretOutput"
    ]
    assert len(map_calls) == 2
    assert len(reduce_calls) == 1
    assert res.data["core_phenomenon"] == "Subsidy-driven storage adoption"
