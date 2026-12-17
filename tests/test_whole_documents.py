"""Analyses must read every document to its end, or say what they left out."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from monkey_core.cache import DiskStageCache
from monkey_core.cogarc import EnrichOutput, StructureOutput, SynthesisOutput
from monkey_core.models import AnalysisResult, ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.practitioner import (
    EntityExtractionOutput,
    ExtractedEntity,
    PersonaSegmentOutput,
    QuoteMiningOutput,
    SubcorpusComparisonOutput,
    TimelineEntry,
    TimelineOutput,
    VerbatimQuote,
    extract_entities,
    extract_timeline,
    mine_quotes,
)
from monkey_core.provenance import ProvenanceRecorder, TruncationEvent, estimate_tokens, recording
from monkey_core.qda import (
    AxialClusterOutput,
    CategorizeOutput,
    CodebookOutput,
    DeductiveAssignment,
    InterpretOutput,
    categorize_deductive,
)
from monkey_core.retrieval import (
    _split_text,
    combine_results,
    fit_corpus_text,
    split_into_parts,
)
from monkey_core.sentiment import (
    DocumentSentiment,
    EntityStanceReport,
    analyze_sentiment,
)
from tests.fakes import FakeLLMProvider
from webapp.pipeline import NETWORK, PRESETS, TOPICS, Preset, Settings, Step, run_preset

PART = 300  # tokens; each long document below needs several parts

Analysis = Callable[[list[ParsedDocument], FakeLLMProvider], Awaitable[AnalysisResult]]


def _long_docs(count: int = 3) -> list[ParsedDocument]:
    filler = "\n\n".join(f"Parking was easy on visit {i}, and staff were kind." for i in range(120))
    return [
        parse_text(f"{filler}\n\nENDMARK{i}", file_name=f"d{i}.md", doc_id=f"d{i}") for i in range(count)
    ]


def _model() -> FakeLLMProvider:
    llm = FakeLLMProvider()
    llm.set_text_factory(lambda prompt: "Short note.")
    answers: list[Any] = [
        DocumentSentiment(overall_polarity="mixed", overall_score=0, confidence=0.5, rationale="r"),
        EntityStanceReport(synthesis="s"),
        EntityExtractionOutput(),
        QuoteMiningOutput(),
        PersonaSegmentOutput(),
        TimelineOutput(),
        SubcorpusComparisonOutput(executive_summary="e"),
        CategorizeOutput(assignments=[]),
        CodebookOutput(entries=[]),
        InterpretOutput(core_phenomenon="c", synthesis_narrative="n"),
        AxialClusterOutput(axial_theme="t", core_relationship="r", supporting_summary="s"),
        StructureOutput(themes=["t"]),
        EnrichOutput(hypothetical_question="q?"),
        SynthesisOutput(holistic_summary="New summary."),
    ]
    for answer in answers:
        llm.set_structured_factory(type(answer), lambda prompt, answer=answer: answer)
    return llm


def _prompts(llm: FakeLLMProvider) -> str:
    return "\n".join(call["prompt"] for call in llm.calls)


@pytest.mark.parametrize(
    "analysis",
    [
        lambda docs, llm: analyze_sentiment(docs, llm, part_tokens=PART),
        lambda docs, llm: extract_entities(docs, [], llm, part_tokens=PART),
        lambda docs, llm: categorize_deductive(docs, [], llm, categories=["A"], part_tokens=PART),
        lambda docs, llm: mine_quotes(docs, llm, part_tokens=PART),
    ],
    ids=["sentiment", "entities", "categories", "quotes"],
)
async def test_full_text_analyses_read_to_the_end(analysis: Analysis) -> None:
    llm = _model()
    recorder = ProvenanceRecorder()
    with recording(recorder):
        await analysis(_long_docs(), llm)
    sent = _prompts(llm)
    for i in range(3):
        assert f"ENDMARK{i}" in sent
    assert "visit 60," in sent
    assert all(estimate_tokens(call["prompt"]) < 2 * PART + 200 for call in llm.calls)
    assert not [event for event in recorder.events if isinstance(event, TruncationEvent)]


ALL_STEPS = sorted({step for preset in PRESETS.values() for step in preset.steps}, key=lambda s: s.key)


@pytest.mark.parametrize(
    "step",
    # These two count words in the program and never ask the model.
    [step for step in ALL_STEPS if step not in (NETWORK, TOPICS)],
    ids=lambda step: step.key,
)
async def test_every_step_of_every_report_reads_every_document_to_its_end(
    step: Step, tmp_path: Path
) -> None:
    """A new analysis that reads only summaries, or only the start of a text, fails here."""
    docs = _long_docs(4)
    for doc in docs:
        doc.holistic_summary = "ONLYASUMMARY"
    llm = _model()
    settings = Settings(
        llm, DiskStageCache(tmp_path), "lexicon", 3 * PART, terms=("A",), groups=("x", "x", "y", "y")
    )
    preset = Preset("T", "D", (step,))
    sections = await run_preset(preset, docs, settings, lambda index: None, lambda message: None)
    assert not sections[-1].failed, sections[-1].markdown
    sent = _prompts(llm)
    for text in ("visit 0,", "visit 60,", "visit 119,", *(f"ENDMARK{i}" for i in range(4))):
        assert text in sent
    assert "ONLYASUMMARY" not in sent


async def test_the_timeline_joins_parts_in_order_of_date() -> None:
    def event(date: str, name: str) -> TimelineEntry:
        return TimelineEntry(timestamp_or_date=date, event=name, significance="s", source_file="a.md")

    llm = FakeLLMProvider()
    first = [event("last summer", "undated"), event("March 2020", "b"), event("2021-01-05", "e")]
    second = [event("2020年3月9日", "c"), event("2019", "a"), event("12 May 2020", "d"), event("2019", "a")]
    for events in (first, second):
        llm.enqueue_structured(TimelineOutput(events=events))
    docs = [parse_text("word " * 200, file_name=f"{x}.md", doc_id=x) for x in "ab"]
    result = await extract_timeline(docs, llm, part_tokens=PART)
    assert [item["event"] for item in result.data["events"]] == ["a", "b", "c", "d", "e", "undated"]
    assert len(llm.calls) == 2


@pytest.mark.parametrize(
    "text",
    ["x" * 5000, "电池保修期太短。" * 400, "One line.\n" * 900, "Para one.\n\nPara two. " * 300, ""],
    ids=["no-breaks", "chinese", "lines", "paragraphs", "empty"],
)
def test_cutting_a_text_loses_nothing(text: str) -> None:
    pieces = _split_text(text, 100)
    assert "".join(pieces) == text
    assert all(estimate_tokens(piece) <= 100 for piece in pieces)


def test_short_documents_share_a_part_and_cut_ones_are_labeled() -> None:
    assert split_into_parts([("a", "one"), ("b", "two")], 100) == ["### a\none\n\n### b\ntwo"]
    parts = split_into_parts([("a", "word " * 200)], 100)
    assert parts[0].startswith(f"### a (part 1 of {len(parts)})\n")
    with pytest.raises(ValueError, match="max_tokens"):
        split_into_parts([("a", "one")], 0)


async def test_results_of_many_parts_become_one() -> None:
    llm = _model()
    one = DocumentSentiment(overall_polarity="mixed", overall_score=0, confidence=1, rationale="r" * 400)
    assert await combine_results([one], llm, DocumentSentiment, task_instruction="t") is one
    assert not llm.calls
    await combine_results([one] * 9, llm, DocumentSentiment, task_instruction="t", max_tokens=1)
    assert len(llm.calls) == 8, "nine results need eight merges of two"


async def test_notes_that_do_not_shrink_still_end() -> None:
    llm = FakeLLMProvider()
    llm.set_text_factory(lambda prompt: "word " * 500)
    text = await fit_corpus_text([("a", "word " * 900)], llm, task_instruction="t", max_tokens=100)
    assert text


async def test_a_name_found_in_two_documents_is_listed_once() -> None:
    llm = FakeLLMProvider()
    for name, kind, source in (("Acme", "ORG", "a.md"), ("ACME", "Company", "b.md")):
        entity = ExtractedEntity(
            name=name, entity_type=kind, role_or_context=f"in {source}", source_file=source
        )
        llm.enqueue_structured(EntityExtractionOutput(entities=[entity]))
    docs = [parse_text("word " * 200, file_name=f"{x}.md", doc_id=x) for x in "ab"]
    result = await extract_entities(docs, [], llm, part_tokens=PART)
    assert result.summary_markdown.count("cme") + result.summary_markdown.count("CME") == 1
    assert result.data["entities"][0]["entity_type"] == "ORG, Company"
    assert result.data["entities"][0]["source_file"] == "a.md, b.md"
    assert result.data["entities"][0]["role_or_context"] == "in a.md; in b.md"


async def test_quotes_of_every_part_are_kept_once() -> None:
    llm = FakeLLMProvider()
    for texts in (["Parking was easy."], ["parking  was easy.", "Staff were kind."]):
        quotes = [VerbatimQuote(quote=text, theme="t", source_file="a.md") for text in texts]
        llm.enqueue_structured(QuoteMiningOutput(quotes=quotes))
    docs = [parse_text("word " * 200, file_name=f"{x}.md", doc_id=x) for x in "ab"]
    result = await mine_quotes(docs, llm, part_tokens=PART)
    assert [quote["quote"] for quote in result.data["quotes"]] == ["Parking was easy.", "Staff were kind."]


async def test_each_document_gets_one_category_and_missing_ones_are_named() -> None:
    def assign(doc: str, category: str, confidence: float) -> DeductiveAssignment:
        return DeductiveAssignment(
            doc_id=doc,
            file_name=f"{doc}.md",
            assigned_category=category,
            confidence=confidence,
            rationale=f"{category} because",
            supporting_excerpt="x",
        )

    llm = FakeLLMProvider()
    answer = CategorizeOutput(
        assignments=[assign("d0", "Price", 0.9), assign("d0", "Staff", 0.6), assign("d0", "Staff", 0.7)]
    )
    llm.enqueue_structured(answer)
    docs = [parse_text("Text.", file_name=f"d{i}.md", doc_id=f"d{i}") for i in range(2)]
    result = await categorize_deductive(docs, [], llm, categories=["Price", "Staff"])
    assert result.data["category_counts"] == {"Staff": 1}
    assert result.data["assignments"][0]["confidence"] == 0.7
    assert "**Not categorized:** the model gave no category for d1.md." in result.summary_markdown
