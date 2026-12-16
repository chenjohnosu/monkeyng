"""Tests for monkey_core.parser: language detection, fast-path, conversion, and chunking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from monkey_core.parser import chunk_markdown, detect_language, parse_document, parse_text  # noqa: F401


def test_detect_language_en_zh_and_empty() -> None:
    """Assert >5% Chinese returns 'zh', English returns 'en', and empty/whitespace returns 'en'."""
    assert detect_language("") == "en"
    assert detect_language("   \n\t  ") == "en"
    assert detect_language("The quick brown fox jumps over the lazy dog.") == "en"
    # 1 CJK char out of 10 non-whitespace chars = 10% > 5% threshold -> zh
    assert detect_language("abcdefghi 中") == "zh"
    # 2 CJK chars out of 100 non-whitespace chars = 2% < 5% threshold -> en
    assert detect_language("a" * 98 + "中文") == "en"


def test_parse_document_txt_and_md_bypass_docling(sample_en_path: Path, sample_zh_path: Path) -> None:
    """Verify .md and .txt fixtures load UTF-8 directly without invoking a converter."""

    class _FailingConverter:
        def convert(self, *args: object, **kwargs: object) -> None:  # pragma: no cover
            raise AssertionError("fast-text extensions must not invoke the Docling converter")

    en_doc = parse_document(sample_en_path, converter=_FailingConverter())
    assert en_doc.language == "en"
    assert len(en_doc.chunks) >= 4

    zh_doc = parse_document(sample_zh_path, converter=_FailingConverter())
    assert zh_doc.language == "zh"


def test_parse_document_missing_path_raises_file_not_found(tmp_path: Path) -> None:
    """Assert FileNotFoundError is raised on non-existent file paths."""
    with pytest.raises(FileNotFoundError):
        parse_document(tmp_path / "missing.pdf")


def test_parse_document_docling_extension_uses_converter(tmp_path: Path) -> None:
    """Verify .pdf/.html paths invoke converter.convert() and preserve exported Markdown and page_count."""
    (tmp_path / "sample.pdf").write_bytes(b"%PDF-1.4 dummy bytes")

    document = SimpleNamespace(
        export_to_markdown=lambda: "# Converted Heading\n\nTable row",
        pages={1: object(), 2: object()},
    )
    conv_result = SimpleNamespace(document=document)

    class _StubConverter:
        def convert(self, path: str) -> object:
            return conv_result

    doc = parse_document(tmp_path / "sample.pdf", converter=_StubConverter())
    assert doc.page_count == 2
    assert "# Converted Heading" in doc.markdown


def test_chunk_markdown_respects_max_chars() -> None:
    """Verify oversized paragraphs are sliced within max_chars with sequential chunk_index values."""
    text = "x" * 600
    chunks = chunk_markdown(text, doc_id="doc", file_name="inline.md", max_chars=200, overlap_chars=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunks_are_verbatim_slices_with_offsets() -> None:
    """Every chunk's text equals markdown[start:end], for merged, split and heading chunks."""
    markdown = "# Title\nintro line\n\n\n\npara two\n## Sub\n\n" + "x" * 700 + "\n\nend  \n"
    for max_chars in (30, 200, 1500):
        chunks = chunk_markdown(markdown, "d", "f.md", max_chars=max_chars, overlap_chars=20)
        assert chunks
        for chunk in chunks:
            assert chunk.start is not None
            assert chunk.end is not None
            assert markdown[chunk.start : chunk.end] == chunk.text
            assert len(chunk.text) <= max_chars
    whole = chunk_markdown(markdown, "d", "f.md", max_chars=1500)
    assert len(whole) == 1
    assert whole[0].text == markdown.strip()
