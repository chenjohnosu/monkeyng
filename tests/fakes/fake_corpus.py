"""In-memory FakeCorpusSource implementing monkey_core.ports.CorpusSource."""

from __future__ import annotations

from collections.abc import Sequence

from monkey_core.models import Chunk, ParsedDocument


class FakeCorpusSource:
    """In-memory CorpusSource implementation backed by a static sequence of ParsedDocuments."""

    def __init__(self, documents: Sequence[ParsedDocument] = ()) -> None:
        """Store a copy of the provided documents in document order."""
        self._documents: list[ParsedDocument] = list(documents)

    async def load_documents(self) -> list[ParsedDocument]:
        """Return a fresh list of all stored ParsedDocuments."""
        return list(self._documents)

    async def get_chunks(self, query: str | None = None, top_k: int = 15) -> list[Chunk]:
        """Return scored, sorted, and truncated deep copies of all stored chunks."""
        chunks: list[Chunk] = []
        for doc in self._documents:
            for chunk in doc.chunks:
                chunks.append(chunk.model_copy(deep=True))

        if query:
            query_words = query.lower().split()
            for chunk in chunks:
                if chunk.score == 0.0:
                    embed_lower = chunk.embed_text.lower()
                    overlap = sum(1 for word in query_words if word in embed_lower)
                    chunk.score = overlap / max(len(query_words), 1)

        chunks.sort(key=lambda c: (-c.score, c.doc_id, c.chunk_index))
        return chunks[: max(top_k, 0)]
