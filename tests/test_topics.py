"""Tests for BERTopic clustering, IsolationForest anomaly ranking, and Plotly knowledge map rendering."""

from __future__ import annotations

import hashlib
import sys
import types

import numpy as np
import pytest

from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.topics import (
    DEFAULT_EMBEDDING_MODEL_EN,
    DEFAULT_EMBEDDING_MODEL_ZH,
    _cluster_with_bertopic,
    detect_semantic_anomalies,
    model_topics,
    render_knowledge_map_html,
    run_topic_modeling,
    select_embedding_model_name,
    split_markdown_passages,
)


def _fake_embedder(texts: list[str]) -> np.ndarray:
    """Deterministic 8-D hash/keyword embedding helper for sub-second offline unit tests."""
    vectors = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        vectors.append(rng.standard_normal(8))
    vectors[-1] = np.full(8, 50.0)
    return np.asarray(vectors, dtype=np.float64)


def test_model_topics_fewer_than_four_passages_returns_guardrail() -> None:
    """Verify <4 passages returns {'error': ...} without invoking embeddings."""
    doc = parse_text(
        "A single short paragraph that is long enough to count as one passage.",
        file_name="single.md",
        doc_id="single",
    )
    result = model_topics([doc])
    assert "error" in result
    assert result["passage_count"] == 1


def test_select_embedding_model_routes_en_and_zh(
    sample_en_doc: ParsedDocument,
    sample_zh_doc: ParsedDocument,
) -> None:
    """Verify EN-only corpus selects EN model and ZH/mixed corpus selects BAAI/bge-m3."""
    assert select_embedding_model_name([sample_en_doc]) == DEFAULT_EMBEDDING_MODEL_EN
    assert select_embedding_model_name([sample_en_doc, sample_zh_doc]) == DEFAULT_EMBEDDING_MODEL_ZH


def test_model_topics_clusters_anomalies_and_plotly_map(
    sample_en_doc: ParsedDocument,
    sample_zh_doc: ParsedDocument,
) -> None:
    """Verify multi-section fixtures return non-empty topic clusters, ranked IsolationForest outliers, and Plotly HTML."""
    res = run_topic_modeling([sample_en_doc, sample_zh_doc], device="cpu", embedding_fn=_fake_embedder)
    assert len(res.data["topics"]) >= 2
    anomalies = res.data["anomalies"]
    assert len(anomalies) >= 4
    scores = [item["anomaly_score"] for item in anomalies]
    assert scores == sorted(scores, reverse=True)
    assert "plotly" in res.artifact_html
    assert "Corpus Knowledge Map" in res.artifact_html


def test_cluster_with_bertopic_unpacks_topics_probs_tuple(monkeypatch: pytest.MonkeyPatch) -> None:
    """Call `_cluster_with_bertopic` directly with a fake `bertopic` module whose `BERTopic.fit_transform` returns the REAL `(topics, None)` shape and `get_topic` returns `[(word, score)]`; assert labels incl. -1 and per-topic terms."""
    bertopic_module = types.ModuleType("bertopic")

    class _FakeBERTopic:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def fit_transform(
            self, texts: list[str], embeddings: np.ndarray | None = None
        ) -> tuple[list[int], None]:
            return ([i % 3 - (1 if i == 0 else 0) for i in range(len(texts))], None)

        def get_topic(self, tid: int) -> list[tuple[str, float]]:
            if tid >= 0:
                return [("alpha", 0.5), ("beta", 0.3)]
            return []

    bertopic_module.BERTopic = _FakeBERTopic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bertopic", bertopic_module)

    labels, terms = _cluster_with_bertopic([f"passage {i}" for i in range(16)], np.zeros((16, 8)))
    assert labels[0] == -1
    assert set(labels) == {-1, 0, 1, 2}
    assert terms[0] == ["alpha", "beta"]
    assert -1 not in terms


def test_knowledge_map_marks_only_true_outliers() -> None:
    """Assert `render_knowledge_map_html` flags only `is_outlier=True` anomalies as `[OUTLIER]`."""
    markdown = "\n\n".join(
        f"Distinct passage number {i} carrying its own unique wording for the map."
        for i in range(6)
    )
    doc = ParsedDocument(doc_id="six", file_name="six.md", markdown=markdown, language="en", chunks=[])
    passages = split_markdown_passages([doc])
    assert len(passages) == 6

    embeddings = np.random.default_rng(42).standard_normal((6, 8))
    embeddings[-1] = np.full(8, 40.0)
    anomalies = detect_semantic_anomalies(passages, embeddings)
    assert len(anomalies) == 6

    coords_2d = np.random.default_rng(7).standard_normal((6, 2))
    html = render_knowledge_map_html(
        passages, coords_2d, [0, 0, 0, 0, 0, 0], {0: "Topic Zero"}, anomalies=anomalies
    )
    outlier_count = sum(anomaly.is_outlier for anomaly in anomalies)
    assert html.count("[OUTLIER]") == outlier_count
    assert html.count("[OUTLIER]") < len(anomalies)
