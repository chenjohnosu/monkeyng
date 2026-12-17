"""Tests that single analyses pass on what the user chose, with a fake language model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monkey_core.cache import DiskStageCache
from monkey_core.parser import parse_text
from monkey_core.practitioner import (
    EntityExtractionOutput,
    SubcorpusComparisonOutput,
    TimelineOutput,
)
from monkey_core.qda import AxialClusterOutput, CategorizeOutput
from monkey_core.sentiment import DocumentSentiment, EntityStanceReport
from monkey_core.topics import run_topic_modeling
from tests.fakes import FakeLLMProvider
from webapp import pipeline
from webapp.pipeline import ENRICH, PRESETS, Preset, Section, Settings, run_preset

DOCS = [
    parse_text("ALPHA text about the museum.", file_name="a.md"),
    parse_text("BETA text about the harbor.", file_name="b.md"),
]


async def _run(key: str, llm: FakeLLMProvider, tmp_path: Path, **chosen: Any) -> Section:
    """Run the preset's last step and return its section."""
    steps = tuple(step for step in PRESETS[key].steps if step != ENRICH)
    settings = Settings(llm, DiskStageCache(tmp_path), "lexicon", 4096, **chosen)
    sections = await run_preset(
        Preset("T", "D", steps), DOCS, settings, lambda index: None, lambda message: None
    )
    return sections[-1]


@pytest.mark.parametrize(
    ("key", "answer"),
    [
        ("categories", CategorizeOutput(assignments=[])),
        (
            "sentiment",
            DocumentSentiment(
                overall_polarity="neutral", overall_score=0, confidence=1, rationale="r", aspects=[]
            ),
        ),
        ("stance", EntityStanceReport(entities=[], synthesis="s")),
        ("entities", EntityExtractionOutput(entities=[])),
    ],
)
async def test_the_list_of_terms_reaches_the_model(key: str, answer: Any, tmp_path: Path) -> None:
    prompts: list[str] = []
    llm = FakeLLMProvider()
    llm.set_structured_factory(type(answer), lambda prompt: prompts.append(prompt) or answer)
    section = await _run(key, llm, tmp_path, terms=("TERM_ONE", "名称二"))
    assert not section.failed, section.markdown
    assert "TERM_ONE, 名称二" in prompts[0]


async def test_a_comparison_keeps_the_two_knowledge_bases_apart(tmp_path: Path) -> None:
    prompts: list[str] = []
    answer = SubcorpusComparisonOutput(
        shared_themes=[], differential_themes=[], executive_summary="DIFFERENCES"
    )
    llm = FakeLLMProvider()
    llm.set_structured_factory(type(answer), lambda prompt: prompts.append(prompt) or answer)
    section = await _run("comparison", llm, tmp_path, groups=("First KB", "Second KB"))
    assert "DIFFERENCES" in section.markdown
    order = [prompts[0].index(text) for text in ("First KB", "ALPHA", "Second KB", "BETA")]
    assert order == sorted(order)
    failed = await _run("comparison", llm, tmp_path, groups=("First KB", "First KB"))
    assert failed.failed
    assert "two knowledge bases" in failed.markdown


async def test_timeline_and_groups_of_codes(tmp_path: Path) -> None:
    llm = FakeLLMProvider()
    llm.set_structured_factory(TimelineOutput, lambda prompt: TimelineOutput(events=[]))
    assert "No dated events" in (await _run("timeline", llm, tmp_path)).markdown
    cluster = AxialClusterOutput(
        cluster_id=0,
        axial_theme="AXIS",
        core_relationship="r",
        included_open_codes=[],
        supporting_summary="s",
    )
    llm.set_structured_factory(AxialClusterOutput, lambda prompt: cluster)
    assert "AXIS" in (await _run("axial", llm, tmp_path)).markdown


async def test_the_topic_map_runs_on_the_processor_and_shows_its_chart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def offline(docs: Any, **options: Any) -> Any:
        seen.update(options)
        vectors = np.random.RandomState(0)
        return run_topic_modeling(docs, embedding_fn=lambda t: vectors.rand(len(t), 8), **options)

    monkeypatch.setattr(pipeline, "run_topic_modeling", offline)
    text = "\n\n".join(f"The battery warranty number {i} was the problem here." for i in range(8))
    monkeypatch.setitem(globals(), "DOCS", [parse_text(text, file_name="a.md")])
    section = await _run("topics", FakeLLMProvider(), tmp_path)
    assert seen["device"] == "cpu"
    assert section.graph_html is not None
    assert "plotly" in section.graph_html
    assert "battery" in section.markdown
