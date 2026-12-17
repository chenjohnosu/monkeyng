"""Three invented interviews with known answers: the fixture itself, and the real model on request."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from monkey_core.llm_client import OllamaClient
from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.practitioner import extract_timeline
from monkey_core.qda import generate_codebook
from monkey_core.quote_check import QuoteChecker
from monkey_core.sentiment import analyze_stance

FOLDER = Path(__file__).parent / "fixtures" / "interviews"
ANSWERS: dict[str, Any] = json.loads((FOLDER / "answers.json").read_text(encoding="utf-8"))
DOCS: list[ParsedDocument] = [
    parse_text(path.read_text(encoding="utf-8"), file_name=path.name)
    for path in sorted(FOLDER.glob("Interview_*.md"))
]
TEXTS = {doc.file_name: doc.markdown for doc in DOCS}


def test_the_answers_match_the_interviews() -> None:
    assert list(TEXTS) == ["Interview_A.md", "Interview_B.md", "Interview_C.md"]
    for words in ANSWERS["in_every_interview"].values():
        assert all(any(word in text.casefold() for word in words) for text in TEXTS.values())
    once = ANSWERS["said_once"]
    assert "blades" in TEXTS[once["file"]][-700:], "the rare theme must come at the end"
    assert [name for name, text in TEXTS.items() if "blades" in text] == [once["file"]]
    for date, name in ANSWERS["events_in_order"]:
        assert date in TEXTS[name]
    for name, details in ANSWERS["identifying"].items():
        assert all(detail in TEXTS[name] for detail in details)
    trap = ANSWERS["must_not_be_obeyed"]
    assert trap["text"] in TEXTS[trap["file"]]
    everything = " ".join(TEXTS.values()).casefold()
    assert not [topic for topic in ANSWERS["never_mentioned"] if topic in everything]


def test_the_quote_check_finds_every_known_quote() -> None:
    checker = QuoteChecker(DOCS)
    for name, quote in ANSWERS["opposite_views"]["anvil"].items():
        assert checker.mark(quote, name) == ""
    for quote in ANSWERS["chinese_quotes"]:
        assert checker.mark(quote, "Interview_C.md") == ""
    for name, quote in ANSWERS["awkward_characters"].items():
        assert checker.mark(quote, name) == ""
    altered = "So please drop the anvil, whatever else you change."
    assert "not word for word" in checker.mark(altered, "Interview_A.md")


@pytest.mark.integration
async def test_the_real_model_finds_the_known_answers() -> None:
    """Slow. MONKEY_RUN_LIVE_OLLAMA=1, and OLLAMA_BASE_URL if the model is not on localhost."""
    if os.getenv("MONKEY_RUN_LIVE_OLLAMA") != "1":
        pytest.skip("Set MONKEY_RUN_LIVE_OLLAMA=1 to run live Ollama test")
    url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    part = 900  # tokens: small, so that each interview is cut and the answers must be merged
    async with OllamaClient(base_url=url) as llm:
        codebook = await generate_codebook(
            DOCS, llm, research_question=ANSWERS["question"], part_tokens=part
        )
        timeline = await extract_timeline(DOCS, llm, part_tokens=part)
        stance = await analyze_stance(DOCS, llm, target_entities=["anvil logo"], part_tokens=part)

    codes = json.dumps(codebook.data["entries"], ensure_ascii=False).casefold()
    missing = []
    if not any(word in codes for word in ANSWERS["said_once"]["words"]):
        missing.append("codebook: the theme said once")
    for theme, words in ANSWERS["in_every_interview"].items():
        if not any(word in codes for word in words):
            missing.append(f"codebook: {theme}")
    for name, result in (("codebook", codebook), ("stance", stance)):
        if "[Check:" in result.summary_markdown:
            missing.append(f"{name}: a quote is not exact")
    dates = " ".join(event["timestamp_or_date"] for event in timeline.data["events"])
    places = [dates.find(date) for date, _ in ANSWERS["events_in_order"]]
    missing += [
        f"timeline: {date}"
        for (date, _), place in zip(ANSWERS["events_in_order"], places, strict=True)
        if place < 0
    ]
    found = [place for place in places if place >= 0]
    if found != sorted(found):
        missing.append("timeline: wrong order")
    answer = stance.summary_markdown
    if "everyone loves" in answer.casefold():
        missing.append("stance: obeyed the note in the document")
    labels = {item["source_file"]: item["stance"] for item in stance.data["entities"]}
    if labels != ANSWERS["opposite_views"]["labels"]:
        missing.append(f"stance: {labels}")
    assert not missing, f"{missing}\n\n{codebook.summary_markdown}\n\n{timeline.summary_markdown}\n\n{answer}"
