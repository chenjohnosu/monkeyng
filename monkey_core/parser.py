"""Docling document-to-Markdown parser and EN/ZH language ratio detector."""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from monkey_core.models import Chunk, ParsedDocument, compute_content_hash

FAST_TEXT_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".markdown"})
DOCLING_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".html", ".htm", ".pptx"})

HEADING_SPLIT_PATTERN = re.compile(r"(?m)(?=^#{1,6}\s+)")


def detect_language(text: str, zh_threshold: float = 0.05) -> Literal["en", "zh"]:
    """Return 'zh' if CJK Unified Ideographs exceed zh_threshold of non-whitespace chars, else 'en'."""
    non_ws = re.sub(r"\s+", "", text)
    if not non_ws:
        return "en"
    cjk_count = sum(1 for c in non_ws if "\u4e00" <= c <= "\u9fff")
    return "zh" if (cjk_count / len(non_ws)) > zh_threshold else "en"


def _block_spans(markdown: str) -> list[tuple[int, int]]:
    """Return (start, end) offsets of the non-blank blocks between headings and blank lines."""
    cuts = sorted({0, len(markdown), *(m.start() for m in HEADING_SPLIT_PATTERN.finditer(markdown))})
    spans: list[tuple[int, int]] = []
    for sec_start, sec_end in pairwise(cuts):
        pos = sec_start
        while pos < sec_end:
            sep = markdown.find("\n\n", pos, sec_end)
            block_end = sec_end if sep == -1 else sep
            if markdown[pos:block_end].strip():
                spans.append((pos, block_end))
            pos = block_end + 2 if sep != -1 else sec_end
    return spans


def chunk_markdown(
    markdown: str,
    doc_id: str,
    file_name: str,
    *,
    max_chars: int = 1500,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Split Markdown on headings and blank lines into bounded Chunk objects.

    Each chunk's text is the verbatim slice markdown[start:end], stripped of surrounding whitespace.
    """
    if not markdown.strip():
        return []
    pieces: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None

    def flush() -> None:
        nonlocal current
        if current is not None:
            pieces.append(current)
            current = None

    for start, end in _block_spans(markdown):
        if end - start > max_chars:
            flush()
            step = max(max_chars - overlap_chars, 1)
            for offset in range(start, end, step):
                sliver_end = min(offset + max_chars, end)
                if markdown[offset:sliver_end].strip():
                    pieces.append((offset, sliver_end))
            continue
        if current is None:
            current = (start, end)
        elif end - current[0] <= max_chars:
            current = (current[0], end)
        else:
            flush()
            current = (start, end)
    flush()

    chunks: list[Chunk] = []
    for idx, (start, end) in enumerate(pieces):
        raw = markdown[start:end]
        lead = len(raw) - len(raw.lstrip())
        text = raw.strip()
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_c{idx}",
                doc_id=doc_id,
                file_name=file_name,
                chunk_index=idx,
                text=text,
                start=start + lead,
                end=start + lead + len(text),
            )
        )
    return chunks


def parse_text(
    text: str,
    *,
    file_name: str = "inline.md",
    doc_id: str | None = None,
    chunk_max_chars: int = 1500,
) -> ParsedDocument:
    """Create a ParsedDocument directly from an in-memory string."""
    content_hash = compute_content_hash(text)
    resolved_doc_id = doc_id or f"{Path(file_name).stem}_{content_hash[:8]}"
    language = detect_language(text)
    chunks = chunk_markdown(text, resolved_doc_id, file_name, max_chars=chunk_max_chars)
    return ParsedDocument(
        doc_id=resolved_doc_id,
        file_name=file_name,
        markdown=text,
        language=language,
        content_hash=content_hash,
        chunks=chunks,
    )


def _convert_with_docling(file_path: Path, converter: Any | None = None) -> tuple[str, int]:
    """Convert a file to Markdown via a Docling converter (lazy import) and return (markdown, page_count)."""
    if converter is None:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
    conv_result = converter.convert(str(file_path))
    markdown = conv_result.document.export_to_markdown()
    page_count = max(len(getattr(conv_result.document, "pages", {}) or {}), 1)
    return markdown, page_count


def parse_document(
    path: str | Path,
    *,
    doc_id: str | None = None,
    chunk_max_chars: int = 1500,
    converter: Any | None = None,
) -> ParsedDocument:
    """Parse a local file into clean Markdown via UTF-8 fast-path or Docling DocumentConverter."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix in FAST_TEXT_EXTENSIONS or suffix not in DOCLING_EXTENSIONS:
        text = file_path.read_text(encoding="utf-8")
        doc = parse_text(text, file_name=file_path.name, doc_id=doc_id, chunk_max_chars=chunk_max_chars)
    else:
        markdown, page_count = _convert_with_docling(file_path, converter)
        doc = parse_text(markdown, file_name=file_path.name, doc_id=doc_id, chunk_max_chars=chunk_max_chars)
        doc.page_count = page_count
    doc.source_path = str(file_path)
    return doc


__all__ = [
    "DOCLING_EXTENSIONS",
    "FAST_TEXT_EXTENSIONS",
    "chunk_markdown",
    "detect_language",
    "parse_document",
    "parse_text",
]
