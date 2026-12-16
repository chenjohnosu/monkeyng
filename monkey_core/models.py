"""Typed domain models (ParsedDocument, Chunk, Citation, AnalysisResult provenance)."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, model_validator


def compute_content_hash(text: str) -> str:
    """Return the lowercase 64-character SHA-256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Chunk(BaseModel):
    """Single document passage enriched with optional Cognitive Architect metadata."""

    chunk_id: str
    doc_id: str
    file_name: str
    chunk_index: int
    text: str
    page: int | None = None
    start: int | None = None   # offset of the chunk text in ParsedDocument.markdown
    end: int | None = None     # end offset, exclusive
    score: float = 0.0
    speaker: str | None = None
    question: str | None = None
    themes: list[str] = Field(default_factory=list)
    hypothetical_question: str | None = None
    axial_theme: str | None = None
    holistic_summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def embed_text(self) -> str:
        """Concatenate raw chunk text with non-empty themes, axial_theme, and hypothetical_question."""
        stripped = self.text.strip()
        parts: list[str] = [stripped] if stripped else []
        if self.themes:
            parts.append(f"Themes: {', '.join(self.themes)}")
        if self.axial_theme:
            parts.append(f"Axial Theme: {self.axial_theme}")
        if self.hypothetical_question:
            parts.append(f"Question: {self.hypothetical_question}")
        return "\n".join(parts)


class ParsedDocument(BaseModel):
    """Markdown-normalized source document with language tag, content hash, and chunks."""

    doc_id: str
    file_name: str
    source_path: str | None = None
    markdown: str
    language: Literal["en", "zh"] = "en"
    page_count: int = 1
    content_hash: str = ""
    holistic_summary: str | None = None
    chunks: list[Chunk] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _populate_content_hash(self) -> ParsedDocument:
        """Populate content_hash from markdown via compute_content_hash when empty."""
        if not self.content_hash:
            self.content_hash = compute_content_hash(self.markdown)
        return self


class Citation(BaseModel):
    """Auditable source reference linking analytical claims back to document chunks."""

    file_name: str
    doc_id: str = ""
    chunk_index: int = 0
    page: int | None = None
    score: float = 0.0
    excerpt: str = ""


class AnalysisResult(BaseModel):
    """Standardized analytical output envelope with academic reproducibility provenance."""

    plugin: str
    data: dict[str, Any]
    summary_markdown: str = ""
    artifact_html: str | None = None
    artifact_mermaid: str | None = None
    model_id: str
    prompt_hash: str
    retrieval_config: dict[str, Any] = Field(default_factory=dict)
    citations: list[Citation] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


__all__ = ["AnalysisResult", "Chunk", "Citation", "ParsedDocument", "compute_content_hash"]
