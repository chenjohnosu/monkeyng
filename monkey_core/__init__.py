"""Monkey NG — hexagonal bilingual NLP and Qualitative Data Analysis (QDA) core."""

from __future__ import annotations

from monkey_core.models import (
    AnalysisResult,
    Chunk,
    Citation,
    ParsedDocument,
    compute_content_hash,
)

__version__ = "2.0.0"

__all__ = [
    "AnalysisResult",
    "Chunk",
    "Citation",
    "ParsedDocument",
    "__version__",
    "compute_content_hash",
]
