"""Tests for bilingual whole-corpus sentiment distribution and named-entity stance analysis."""

from __future__ import annotations

import os

import pytest

from monkey_core.llm_client import OllamaClient
from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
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


async def test_analyze_stance_sweep_map_reduce(fake_llm: FakeLLMProvider) -> None:
    """Verify analyze_stance with sweep=True runs batched MAP + REDUCE and populates EntityStanceReport."""
    docs: list[ParsedDocument] = [
        parse_text(
            f"Stance corpus document {index} body.",
            file_name=f"d{index + 1}.md",
            doc_id=f"d{index + 1}",
        )
        for index in range(4)
    ]
    fake_llm.set_text_factory(lambda _: "Intermediate stance notes")
    fake_llm.enqueue_structured(
        EntityStanceReport(
            entities=[
                EntityStanceItem(
                    entity="Horizon Grid",
                    stance="supportive",
                    intensity=0.8,
                    key_drivers=["rebates"],
                    verbatim_quote="Rebates accelerated storage.",
                    source_file="d1.md",
                )
            ],
            synthesis="Overall supportive.",
        )
    )

    res = await analyze_stance(
        docs,
        fake_llm,
        target_entities=["Horizon Grid"],
        sweep=True,
        batch_size=2,
    )

    assert len(fake_llm.calls) == 3
    assert res.retrieval_config["sweep"] is True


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
