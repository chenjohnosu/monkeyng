"""Analyses must read every document to its end, or say what they left out."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from monkey_core.models import AnalysisResult, ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.practitioner import (
    EntityExtractionOutput,
    ExtractedEntity,
    PersonaSegmentOutput,
    QuoteMiningOutput,
    SubcorpusComparisonOutput,
    TimelineOutput,
    VerbatimQuote,
    compare_subcorpora,
    extract_entities,
    extract_timeline,
    mine_quotes,
    segment_personas,
)
from monkey_core.provenance import ProvenanceRecorder, TruncationEvent, estimate_tokens, recording
from monkey_core.qda import CategorizeOutput, DeductiveAssignment, categorize_deductive
from monkey_core.retrieval import (
    _split_text,
    combine_results,
    fit_corpus_text,
    select_document_summaries,
    split_into_parts,
)
from monkey_core.sentiment import (
    DocumentSentiment,
    EntityStanceReport,
    analyze_sentiment,
    analyze_stance,
)
from tests.fakes import FakeLLMProvider

PART = 300  # tokens; each long document below needs several parts

Analysis = Callable[[list[ParsedDocument], FakeLLMProvider], Awaitable[AnalysisResult]]


def _long_docs(count: int = 3) -> list[ParsedDocument]:
    filler = "\n\n".join(f"Parking was easy on visit {i}, and staff were kind." for i in range(120))
    return [
        parse_text(f"{filler}\n\nENDMARK{i}", file_name=f"d{i}.md", doc_id=f"d{i}") for i in range(count)
    ]


def _summarized_docs(count: int) -> list[ParsedDocument]:
    docs = [parse_text(f"Body {i}.", file_name=f"s{i}.md", doc_id=f"s{i}") for i in range(count)]
    for i, doc in enumerate(docs):
        doc.holistic_summary = f"SUMMARY{i}."
    return docs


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


@pytest.mark.parametrize("part_tokens", [8000, 20], ids=["fits", "needs-notes"])
@pytest.mark.parametrize(
    "analysis",
    [
        lambda docs, llm, size: analyze_stance(docs, llm, part_tokens=size),
        lambda docs, llm, size: segment_personas(docs, llm, part_tokens=size),
        lambda docs, llm, size: extract_timeline(docs, llm, part_tokens=size),
        lambda docs, llm, size: compare_subcorpora(docs[:25], docs[25:], llm, part_tokens=size),
    ],
    ids=["stance", "personas", "timeline", "comparison"],
)
async def test_summary_analyses_use_every_document(
    analysis: Callable[[list[ParsedDocument], FakeLLMProvider, int], Awaitable[AnalysisResult]],
    part_tokens: int,
) -> None:
    llm = _model()
    await analysis(_summarized_docs(50), llm, part_tokens)
    sent = _prompts(llm)
    for i in range(50):
        assert f"SUMMARY{i}." in sent
    assert (len(llm.calls) == 1) == (part_tokens == 8000)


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


def test_a_document_left_out_by_a_limit_is_recorded() -> None:
    recorder = ProvenanceRecorder()
    with recording(recorder):
        assert len(select_document_summaries(_summarized_docs(5), top_k_docs=3)) == 3
    left_out = [event for event in recorder.events if isinstance(event, TruncationEvent)]
    assert [(event.doc_id, event.kept_chars) for event in left_out] == [("s3", 0), ("s4", 0)]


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
