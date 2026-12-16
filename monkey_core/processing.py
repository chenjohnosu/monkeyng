"""Single entry point for text processing; each named path chooses how documents are processed."""

from __future__ import annotations

from collections.abc import Sequence

from monkey_core.cogarc import ProgressCallback, run_cogarc_pipeline
from monkey_core.models import ParsedDocument
from monkey_core.ports import CacheStore, LLMProvider

__all__ = ["PROCESSING_PATHS", "process_documents"]

PROCESSING_PATHS: tuple[str, ...] = ("general",)


async def process_documents(
    docs: Sequence[ParsedDocument],
    llm: LLMProvider,
    *,
    path: str = "general",
    cache: CacheStore | None = None,
    resume: bool = True,
    on_progress: ProgressCallback | None = None,
) -> list[ParsedDocument]:
    """Process documents along the named path; "general" runs the CogArc pipeline unchanged.

    A new path must store its cache entries under stage names prefixed "<path>." so it never
    shares cached results with another path.
    """
    if path not in PROCESSING_PATHS:
        raise ValueError(
            f"Unknown processing path '{path}'. Known paths: {', '.join(PROCESSING_PATHS)}."
        )
    return await run_cogarc_pipeline(
        docs,
        llm,
        cache=cache,
        resume=resume,
        on_progress=on_progress,
    )
