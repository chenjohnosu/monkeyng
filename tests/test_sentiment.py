"""Tests for bilingual whole-corpus sentiment distribution and named-entity stance analysis."""

from __future__ import annotations

import os

import pytest

from monkey_core.llm_client import OllamaClient
from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.qda import DeductiveAssignment
from monkey_core.sentiment import (
    AspectSentiment,
    DocumentSentiment,
    EntityStanceItem,
    EntityStanceReport,
    analyze_sentiment,
    analyze_stance,
)
from tests.fakes import FakeLLMProvider


async def test_analyze_sentiment_selective_and_aspects(
    sample_en_doc: ParsedDocument, sample_zh_doc: ParsedDocument, fake_llm: FakeLLMProvider
) -> None:
    """Verify DocumentSentiment schema validation, aspect wiring in prompt, and Citation attachment."""
    fake_llm.enqueue_structured(
        DocumentSentiment(
            overall_polarity="mixed",
            overall_score=0.15,
            confidence=0.82,
            rationale="Subsidies lift demand while compute costs temper margins.",
            aspects=[
                AspectSentiment(
                    aspect="subsidies",
                    polarity="positive",
                    score=0.6,
                    evidence_quote="Grid subsidies shortened the payback period.",
                    source_file="sample_en.md",
                ),
                AspectSentiment(
                    aspect="算力成本",
                    polarity="negative",
                    score=-0.4,
                    evidence_quote="算力成本上行压缩了储能项目利润。",
                    source_file="sample_zh.txt",
                ),
            ],
        )
    )

    res = await analyze_sentiment(
        [sample_en_doc, sample_zh_doc],
        fake_llm,
        aspects=["subsidies", "算力成本"],
    )

    assert "subsidies" in fake_llm.calls[0]["prompt"]
    assert "算力成本" in fake_llm.calls[0]["prompt"]
    assert res.data["overall_polarity"] == "mixed"
    assert len(res.citations) == 2


async def test_stance_of_many_parts_becomes_one_report(fake_llm: FakeLLMProvider) -> None:
    """Each part is read on its own, and one more call merges the reports."""
    docs: list[ParsedDocument] = [
        parse_text("Rebates helped. " * 20 + f"END{i}", file_name=f"d{i}.md", doc_id=f"d{i}")
        for i in range(2)
    ]
    item = EntityStanceItem(
        entity="Horizon Grid",
        stance="supportive",
        intensity=0.8,
        key_drivers=["rebates"],
        verbatim_quote="Rebates helped.",
        source_file="d0.md",
    )
    for synthesis in ("part one", "part two", "Overall supportive."):
        fake_llm.enqueue_structured(EntityStanceReport(entities=[item], synthesis=synthesis))

    res = await analyze_stance(docs, fake_llm, target_entities=["Horizon Grid"], part_tokens=100)

    prompts = [call["prompt"] for call in fake_llm.calls]
    assert len(prompts) == 3
    assert "END0" in prompts[0] and "END1" in prompts[1]
    assert "part one" in prompts[2] and "part two" in prompts[2]
    assert res.data["synthesis"] == "Overall supportive."
    assert "1 of 1 quotes are word for word" in res.summary_markdown


async def test_sentiment_and_stance_empty_corpus_guard(fake_llm: FakeLLMProvider) -> None:
    """Verify empty document list returns clean summary_markdown with 0 LLM calls."""
    sentiment_res = await analyze_sentiment([], fake_llm)
    stance_res = await analyze_stance([], fake_llm)

    assert len(fake_llm.calls) == 0
    assert sentiment_res.data == {}
    assert "No documents" in sentiment_res.summary_markdown
    assert stance_res.data == {}
    assert "No documents" in stance_res.summary_markdown


@pytest.mark.integration
async def test_live_ollama_bilingual_sentiment_smoke() -> None:
    """Optional live Ollama smoke test sending EN and ZH paragraphs to local Ollama when MONKEY_RUN_LIVE_OLLAMA=1."""
    if os.getenv("MONKEY_RUN_LIVE_OLLAMA") != "1":
        pytest.skip("Set MONKEY_RUN_LIVE_OLLAMA=1 to run live Ollama test")

    en_doc = parse_text(
        "Operators welcome the new grid storage subsidies because they shorten payback periods.",
        file_name="live_en.md",
        doc_id="live_en",
    )
    zh_doc = parse_text(
        "这项储能补贴政策显著缩短了项目的投资回报周期，受到运营商欢迎。",
        file_name="live_zh.txt",
        doc_id="live_zh",
    )

    async with OllamaClient() as llm:
        res = await analyze_sentiment([en_doc, zh_doc], llm)

    assert res.data["overall_polarity"] in {"positive", "negative", "neutral", "mixed"}


def test_the_model_gives_its_evidence_before_the_label() -> None:
    """With the label first, the real model called "I never liked it" supportive."""
    for model, evidence, label in (
        (EntityStanceItem, "verbatim_quote", "stance"),
        (AspectSentiment, "evidence_quote", "polarity"),
        (DocumentSentiment, "rationale", "overall_polarity"),
        (DeductiveAssignment, "rationale", "assigned_category"),
    ):
        fields = list(model.model_json_schema()["properties"])
        assert fields.index(evidence) < fields.index(label)
