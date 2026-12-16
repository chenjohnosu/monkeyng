"""The quote check compares words with the documents, without a model."""

from __future__ import annotations

import time

import pytest

from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.practitioner import (
    PersonaCard,
    PersonaSegmentOutput,
    QuoteMiningOutput,
    VerbatimQuote,
    mine_quotes,
    segment_personas,
)
from monkey_core.quote_check import QuoteChecker
from monkey_core.sentiment import (
    AspectSentiment,
    DocumentSentiment,
    EntityStanceItem,
    EntityStanceReport,
    analyze_sentiment,
    analyze_stance,
)
from tests.fakes import FakeLLMProvider

ONE = parse_text(
    "**Ann:** I, I think that it’s helpful to have the signs in two languages.\n\n"
    "Parking was easy.  Staff were\nkind, and nobody judged us at the front desk.",
    file_name="one.md",
)
TWO = parse_text("电池保修期太短，客户很不满意。The lighthouse is confusing.", file_name="two.md")
DOCS = [ONE, TWO]


@pytest.mark.parametrize(
    ("quote", "source"),
    [
        ("Staff were kind, and nobody judged us", "one.md"),
        ("I, I think that it's HELPFUL", "one.md"),
        ("Parking was easy ... nobody judged us", "one.md (doc_id=x)"),
        ("“Parking was easy. […] at the front desk.”", "one.md"),
        ("保修期太短,客户很不满意", "two.md"),
        ("The lighthouse is confusing", ""),
        ("The lighthouse is confusing", "unknown.md"),
    ],
)
def test_word_for_word_quotes_get_no_mark(quote: str, source: str) -> None:
    checker = QuoteChecker(DOCS)
    assert checker.mark(quote, source) == ""
    assert "1 of 1" in checker.summary()
    assert "Check” above" not in checker.summary()


def test_a_tidied_quote_shows_the_original_words() -> None:
    checker = QuoteChecker(DOCS)
    mark = checker.mark("I think it's helpful to have the signs in two languages.", "one.md")
    assert "not word for word. one.md says: “I think that it’s helpful" in mark
    assert checker.summary().startswith("**Quote check:** 0 of 1")
    assert "1 marked with “Check” above." in checker.summary()


def test_wrong_files_and_invented_quotes_are_marked() -> None:
    checker = QuoteChecker(DOCS)
    assert "in two.md, not in the file named" in checker.mark("The lighthouse is confusing", "one.md")
    assert "not found in the documents" in checker.mark("Prices doubled after the merger", "one.md")
    assert "Check" in checker.mark("nobody judged us ... Parking was easy", "one.md"), "wrong order"
    assert "Check" in checker.mark("park", "one.md"), "part of a word is not a quote"
    assert (checker.checked, checker.exact) == (4, 0)


def test_nothing_to_check() -> None:
    checker = QuoteChecker(DOCS)
    assert checker.mark("", "one.md") == checker.mark("…", "one.md") == ""
    assert checker.summary() == ""
    assert "not found" in QuoteChecker([]).mark("Parking was easy")


def test_the_largest_job_is_checked_quickly() -> None:
    docs: list[ParsedDocument] = [
        parse_text(f"visit {i} was easy and staff {i} were kind " * 750, file_name=f"{i}.md")
        for i in range(50)
    ]
    assert sum(len(doc.markdown) for doc in docs) > 1_400_000
    started = time.monotonic()
    checker = QuoteChecker(docs)
    for i in range(10):
        checker.mark(f"visit {i} was really quite easy and the staff were not kind", "1.md")
    assert time.monotonic() - started < 20


async def test_every_analysis_that_prints_quotes_checks_them() -> None:
    made_up = "Prices doubled after the merger"
    good = "Parking was easy."
    llm = FakeLLMProvider()
    aspects = [
        AspectSentiment(aspect="a", polarity="neutral", score=0, evidence_quote=q, source_file="one.md")
        for q in (good, made_up)
    ]
    llm.enqueue_structured(
        DocumentSentiment(
            overall_polarity="mixed", overall_score=0, confidence=1, rationale="r", aspects=aspects
        )
    )
    stances = [
        EntityStanceItem(
            entity="e", stance="neutral", intensity=0, verbatim_quote=q, source_file="one.md"
        )
        for q in (good, made_up)
    ]
    llm.enqueue_structured(EntityStanceReport(entities=stances, synthesis="s"))
    quotes = [VerbatimQuote(quote=q, theme="t", source_file="one.md") for q in (good, made_up)]
    llm.enqueue_structured(QuoteMiningOutput(quotes=quotes))
    cards = [
        PersonaCard(persona_name="p", representative_quote=q, estimated_proportion=0.5)
        for q in (good, made_up)
    ]
    llm.enqueue_structured(PersonaSegmentOutput(personas=cards))
    results = [
        await analyze_sentiment(DOCS, llm),
        await analyze_stance(DOCS, llm),
        await mine_quotes(DOCS, llm),
        await segment_personas(DOCS, llm),
    ]
    assert len(llm.calls) == 4, "the check makes no model calls"
    for result in results:
        assert "**Quote check:** 1 of 2 quotes" in result.summary_markdown, result.plugin
        marked = [line for line in result.summary_markdown.splitlines() if "[Check:" in line]
        assert len(marked) == 1
        assert made_up in marked[0]
