"""Shared pytest fixtures for monkeyNG test suite."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from monkey_core.models import Chunk, ParsedDocument
from tests.fakes import FakeCache, FakeCorpusSource, FakeLLMProvider


@pytest.fixture(autouse=True)
def _aiohttp_stream_writer_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let aioresponses 0.7.9 build responses on aiohttp>=3.14 (requires `stream_writer`)."""
    import inspect

    from aiohttp import ClientResponse

    if "stream_writer" not in inspect.signature(ClientResponse.__init__).parameters:
        return
    original_init = ClientResponse.__init__

    def patched_init(self: ClientResponse, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("stream_writer", SimpleNamespace(output_size=0))
        original_init(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ClientResponse, "__init__", patched_init)


@pytest.fixture
def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def fixtures_dir(repo_root: Path) -> Path:
    """Return the tests/fixtures directory."""
    return Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def lexicon_dir(repo_root: Path) -> Path:
    """Return the lexicon directory at the repository root."""
    return repo_root / "lexicon"


@pytest.fixture
def sample_en_path(fixtures_dir: Path) -> Path:
    """Return the path to the English sample markdown fixture."""
    return fixtures_dir / "sample_en.md"


@pytest.fixture
def sample_zh_path(fixtures_dir: Path) -> Path:
    """Return the path to the Chinese sample text fixture."""
    return fixtures_dir / "sample_zh.txt"


@pytest.fixture
def sample_interview_path(fixtures_dir: Path) -> Path:
    """Return the path to the interview sample text fixture."""
    return fixtures_dir / "sample_interview.txt"


def _document_from_path(path: Path, language: str) -> ParsedDocument:
    """Build a ParsedDocument whose chunks are the file's blank-line-separated paragraphs."""
    markdown = path.read_text(encoding="utf-8")
    doc_id = path.stem
    chunks = [
        Chunk(
            chunk_id=f"{doc_id}_c{i}",
            doc_id=doc_id,
            file_name=path.name,
            chunk_index=i,
            text=paragraph,
            score=1.0 / (i + 1),
        )
        for i, paragraph in enumerate(markdown.split("\n\n"))
    ]
    return ParsedDocument(
        doc_id=doc_id,
        file_name=path.name,
        markdown=markdown,
        language=language,  # type: ignore[arg-type]
        chunks=chunks,
    )


@pytest.fixture
def sample_en_doc(sample_en_path: Path) -> ParsedDocument:
    """Return the parsed English sample document."""
    return _document_from_path(sample_en_path, "en")


@pytest.fixture
def sample_zh_doc(sample_zh_path: Path) -> ParsedDocument:
    """Return the parsed Chinese sample document."""
    return _document_from_path(sample_zh_path, "zh")


@pytest.fixture
def sample_interview_doc(sample_interview_path: Path) -> ParsedDocument:
    """Return the parsed interview sample document."""
    return _document_from_path(sample_interview_path, "en")


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    """Return a fresh in-memory fake LLM provider."""
    return FakeLLMProvider()


@pytest.fixture
def fake_cache() -> FakeCache:
    """Return a fresh in-memory fake cache."""
    return FakeCache()


@pytest.fixture
def fake_corpus(sample_en_doc: ParsedDocument, sample_zh_doc: ParsedDocument) -> FakeCorpusSource:
    """Return a fake corpus source seeded with the English and Chinese sample documents."""
    return FakeCorpusSource([sample_en_doc, sample_zh_doc])
