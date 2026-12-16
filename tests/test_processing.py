"""Tests for the single text-processing entry point."""

from __future__ import annotations

import pytest

from monkey_core.cogarc import (
    EnrichOutput,
    StructureOutput,
    SynthesisOutput,
    run_cogarc_pipeline,
)
from monkey_core.models import ParsedDocument
from monkey_core.processing import PROCESSING_PATHS, process_documents
from tests.fakes import FakeCache, FakeLLMProvider


def _scripted_llm() -> FakeLLMProvider:
    """Return a fake LLM answering every CogArc stage with fixed output."""
    llm = FakeLLMProvider()
    llm.set_structured_factory(
        StructureOutput,
        lambda prompt: StructureOutput(themes=["t1", "t2"]),
    )
    llm.set_structured_factory(
        EnrichOutput,
        lambda prompt: EnrichOutput(hypothetical_question="Q?"),
    )
    llm.set_structured_factory(
        SynthesisOutput,
        lambda prompt: SynthesisOutput(holistic_summary="SUM"),
    )
    return llm


async def test_general_path_matches_the_cogarc_pipeline(sample_en_doc: ParsedDocument) -> None:
    """Verify the "general" path returns exactly what the CogArc pipeline returns directly."""
    via_entry = await process_documents(
        [sample_en_doc], _scripted_llm(), path="general", cache=FakeCache()
    )
    direct = await run_cogarc_pipeline([sample_en_doc], _scripted_llm(), cache=FakeCache())
    assert [d.model_dump() for d in via_entry] == [d.model_dump() for d in direct]


async def test_unknown_path_is_refused(sample_en_doc: ParsedDocument) -> None:
    """Verify an unknown processing path is rejected before any processing happens."""
    with pytest.raises(ValueError, match="legal"):
        await process_documents([sample_en_doc], _scripted_llm(), path="legal")


def test_general_is_the_only_path() -> None:
    """Verify the only defined processing path is "general"."""
    assert PROCESSING_PATHS == ("general",)
