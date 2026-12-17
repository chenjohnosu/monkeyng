"""Multilingual BERTopic clustering, IsolationForest anomaly detection, and Plotly knowledge map."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import CountVectorizer

from monkey_core.language import BilingualTokenizer
from monkey_core.models import AnalysisResult, Chunk, Citation, ParsedDocument

DEFAULT_EMBEDDING_MODEL_EN = "mixedbread-ai/mxbai-embed-large-v1"
DEFAULT_EMBEDDING_MODEL_ZH = "BAAI/bge-m3"
MIN_PASSAGES_FOR_TOPICS = 4

_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")


def _has_cjk(text: str) -> bool:
    """Return True if ``text`` contains any CJK Unified Ideograph character."""
    return any("一" <= ch <= "鿿" for ch in text)


class TopicCluster(BaseModel):
    """Discovered semantic topic cluster with top terms and representative excerpts."""

    topic_id: int
    label: str
    keywords: list[str]
    count: int
    representative_docs: list[str]


class AnomalyItem(BaseModel):
    """Passage ranked by IsolationForest semantic outlier score."""

    chunk_id: str
    file_name: str
    excerpt: str
    anomaly_score: float
    is_outlier: bool


def _top_terms(texts: Sequence[str], k: int = 5, *, lexicon_dir: str | None = None) -> list[str]:
    """Return the k most frequent BilingualTokenizer tokens (language auto-detected: zh if any CJK char) across texts."""
    language: Literal["en", "zh"] = "zh" if _has_cjk("".join(texts)) else "en"
    min_len = 2 if language == "zh" else 3
    counter: Counter[str] = Counter()
    tokenizer = BilingualTokenizer(lexicon_dir)
    for text in texts:
        for token in tokenizer.tokenize(text, language=language):
            if len(token) >= min_len:
                counter[token] += 1
    ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in ranked[:k]]


def resolve_compute_device(preferred: str = "auto") -> str:
    """Resolve 'auto' | 'cuda' | 'cpu' to an available torch device string without failing if torch is absent."""
    if preferred == "cpu":
        return "cpu"
    if preferred == "cuda":
        return "cuda"
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def select_embedding_model_name(
    docs: Sequence[ParsedDocument],
    en_model: str = DEFAULT_EMBEDDING_MODEL_EN,
    zh_model: str = DEFAULT_EMBEDDING_MODEL_ZH,
) -> str:
    """Select zh_model if any document has language == 'zh', otherwise en_model."""
    if any(doc.language == "zh" for doc in docs):
        return zh_model
    return en_model


def _cluster_with_kmeans(
    texts: Sequence[str],
    embeddings: np.ndarray,
    *,
    lexicon_dir: str | None = None,
) -> tuple[list[int], dict[int, list[str]]]:
    """Deterministic KMeans clustering; return (labels, {topic_id: top-5 terms})."""
    n = len(texts)
    n_clusters = min(max(2, n // 3), n - 1)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(embeddings)
    labels = [int(label) for label in km.labels_]
    terms_by_tid: dict[int, list[str]] = {}
    for tid in sorted(set(labels)):
        members = [texts[i] for i, label in enumerate(labels) if label == tid]
        if members:
            terms_by_tid[tid] = _top_terms(members, lexicon_dir=lexicon_dir)
    return labels, terms_by_tid


def _cluster_with_bertopic(
    texts: Sequence[str],
    embeddings: np.ndarray,
    *,
    lexicon_dir: str | None = None,
) -> tuple[list[int], dict[int, list[str]]]:
    """Cluster with BERTopic (lazy `from bertopic import BERTopic` INSIDE this function); return (labels incl. -1 outliers, {topic_id >= 0: top-5 terms})."""
    from bertopic import BERTopic

    # Without stop words, English topics are named "the, and, to".
    stop_words = sorted(BilingualTokenizer(lexicon_dir).stopwords_en)
    model = BERTopic(
        vectorizer_model=CountVectorizer(stop_words=stop_words),
        min_topic_size=max(3, len(texts) // 10),
        calculate_probabilities=False,
        verbose=False,
    )
    raw_topics, _ = model.fit_transform(list(texts), embeddings)
    labels = [int(topic) for topic in raw_topics]
    terms_by_tid: dict[int, list[str]] = {}
    for tid in sorted(set(labels)):
        if tid < 0:
            continue
        members = [texts[i] for i, label in enumerate(labels) if label == tid]
        if any(_has_cjk(member) for member in members):
            terms_by_tid[tid] = _top_terms(members, lexicon_dir=lexicon_dir)
        else:
            terms_by_tid[tid] = [str(word) for word, _ in (model.get_topic(tid) or [])][:5]
    return labels, terms_by_tid


def split_markdown_passages(docs: Sequence[ParsedDocument], min_chars: int = 30) -> list[Chunk]:
    """Collect non-empty chunks or Markdown sections (>= min_chars) across documents."""
    passages: list[Chunk] = []
    for doc in docs:
        source_texts = [chunk.text for chunk in doc.chunks] if doc.chunks else [doc.markdown]
        sections: list[str] = []
        for text in source_texts:
            parts = [seg.strip() for seg in _PARAGRAPH_SPLIT_RE.split(text) if seg.strip()]
            qualifying = [seg for seg in parts if len(seg) >= min_chars]
            sections.extend(qualifying if qualifying else parts)
        for idx, section in enumerate(sections):
            text = section.strip()
            passages.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_p{idx}",
                    doc_id=doc.doc_id,
                    file_name=doc.file_name,
                    chunk_index=idx,
                    text=text,
                )
            )
    return passages


def detect_semantic_anomalies(
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
    *,
    contamination: float = 0.15,
    random_state: int = 42,
) -> list[AnomalyItem]:
    """Score and rank passages from most anomalous to least anomalous via IsolationForest."""
    forest = IsolationForest(contamination=contamination, random_state=random_state).fit(embeddings)
    scores = forest.decision_function(embeddings)
    preds = forest.predict(embeddings)
    items = [
        AnomalyItem(
            chunk_id=chunk.chunk_id,
            file_name=chunk.file_name,
            excerpt=chunk.text[:200],
            anomaly_score=float(-score),
            is_outlier=bool(pred == -1),
        )
        for chunk, score, pred in zip(chunks, scores, preds, strict=True)
    ]
    return sorted(items, key=lambda item: item.anomaly_score, reverse=True)


def render_knowledge_map_html(
    chunks: Sequence[Chunk],
    coords_2d: np.ndarray,
    topic_ids: Sequence[int],
    topic_labels: dict[int, str],
    anomalies: Sequence[AnomalyItem] | None = None,
    title: str = "Corpus Knowledge Map",
) -> str:
    """Render an interactive 2-D Plotly HTML knowledge map colored by axial_theme or topic label."""
    outlier_ids = {item.chunk_id for item in (anomalies or []) if item.is_outlier}
    groups: dict[str, dict[str, list[Any]]] = {}
    for i, chunk in enumerate(chunks):
        tid = int(topic_ids[i])
        group_key = chunk.axial_theme or topic_labels.get(tid, f"Topic {tid}")
        hover = f"{chunk.file_name} | topic {tid}\n{chunk.text[:200]}"
        if chunk.chunk_id in outlier_ids:
            hover = f"[OUTLIER] {hover}"
        group = groups.setdefault(group_key, {"x": [], "y": [], "hover": []})
        group["x"].append(float(coords_2d[i, 0]))
        group["y"].append(float(coords_2d[i, 1]))
        group["hover"].append(hover)
    fig = go.Figure()
    for group_key in sorted(groups):
        group = groups[group_key]
        fig.add_trace(
            go.Scatter(
                x=group["x"],
                y=group["y"],
                mode="markers",
                name=group_key,
                marker=dict(size=9, line=dict(width=1, color="white")),
                text=group["hover"],
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Component 1",
        yaxis_title="Component 2",
        showlegend=True,
    )
    return str(fig.to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False}))


def model_topics(
    docs: Sequence[ParsedDocument],
    *,
    device: str = "auto",
    en_model: str = DEFAULT_EMBEDDING_MODEL_EN,
    zh_model: str = DEFAULT_EMBEDDING_MODEL_ZH,
    detect_anomalies: bool = True,
    embedding_fn: Callable[[list[str]], np.ndarray] | None = None,
    lexicon_dir: str | None = None,
) -> dict[str, Any]:
    """Model topics, detect IsolationForest outliers, and build a 2-D Plotly HTML knowledge map."""
    passages = split_markdown_passages(docs)
    if len(passages) < MIN_PASSAGES_FOR_TOPICS:
        return {
            "error": (
                f"Insufficient passages for topic modeling: minimum "
                f"{MIN_PASSAGES_FOR_TOPICS} required, got {len(passages)}."
            ),
            "passage_count": len(passages),
            "topics": [],
            "anomalies": [],
            "artifact_html": None,
        }
    model_name = select_embedding_model_name(docs, en_model=en_model, zh_model=zh_model)
    resolved_device = resolve_compute_device(device)
    texts = [passage.embed_text for passage in passages]
    if embedding_fn is not None:
        embeddings = np.asarray(embedding_fn(list(texts)), dtype=np.float64)
    else:
        from sentence_transformers import SentenceTransformer

        transformer = SentenceTransformer(model_name, device=resolved_device)
        embeddings = np.asarray(transformer.encode(texts, convert_to_numpy=True), dtype=np.float64)

    if len(texts) >= 15:
        labels, terms_by_tid = _cluster_with_bertopic(texts, embeddings, lexicon_dir=lexicon_dir)
    else:
        labels, terms_by_tid = _cluster_with_kmeans(texts, embeddings, lexicon_dir=lexicon_dir)

    topic_clusters: list[TopicCluster] = []
    for tid in sorted({label for label in labels if label >= 0}):
        members = [texts[i] for i, label in enumerate(labels) if label == tid]
        keywords = terms_by_tid.get(tid) or _top_terms(members, lexicon_dir=lexicon_dir)
        topic_clusters.append(
            TopicCluster(
                topic_id=tid,
                label=", ".join(keywords[:3]) or f"Topic {tid}",
                keywords=keywords,
                count=len(members),
                representative_docs=[member[:200] for member in members[:2]],
            )
        )
    topic_labels = {topic.topic_id: topic.label for topic in topic_clusters}
    if -1 in labels:
        topic_labels[-1] = "Unclustered"

    coords_source = embeddings
    if coords_source.shape[1] == 1:
        coords_source = np.hstack((coords_source, np.zeros((coords_source.shape[0], 1))))
    coords_2d = PCA(n_components=2, random_state=42).fit_transform(coords_source)

    anomalies: list[AnomalyItem] = []
    if detect_anomalies:
        anomalies = detect_semantic_anomalies(passages, embeddings)

    artifact_html = render_knowledge_map_html(
        passages, coords_2d, labels, topic_labels, anomalies if detect_anomalies else None
    )
    return {
        "passage_count": len(passages),
        "embedding_model": model_name,
        "device": resolved_device,
        "topics": [topic.model_dump() for topic in topic_clusters],
        "anomalies": [item.model_dump() for item in anomalies],
        "artifact_html": artifact_html,
    }


def run_topic_modeling(
    docs: Sequence[ParsedDocument],
    *,
    device: str = "auto",
    en_model: str = DEFAULT_EMBEDDING_MODEL_EN,
    zh_model: str = DEFAULT_EMBEDDING_MODEL_ZH,
    detect_anomalies: bool = True,
    embedding_fn: Callable[[list[str]], np.ndarray] | None = None,
    lexicon_dir: str | None = None,
) -> AnalysisResult:
    """Wrap model_topics() output into a provenance-tracked AnalysisResult."""
    payload = model_topics(
        docs,
        device=device,
        en_model=en_model,
        zh_model=zh_model,
        detect_anomalies=detect_anomalies,
        embedding_fn=embedding_fn,
        lexicon_dir=lexicon_dir,
    )
    model_name = str(
        payload.get("embedding_model")
        or select_embedding_model_name(docs, en_model=en_model, zh_model=zh_model)
    )
    anomaly_payloads = list(payload.get("anomalies", []))[:5]
    citations = [
        Citation(file_name=str(item.get("file_name", "")), excerpt=str(item.get("excerpt", "")))
        for item in anomaly_payloads
    ]
    error = payload.get("error")
    if error:
        summary = str(error)
    else:
        topics = list(payload.get("topics", []))
        lines = [
            f"Modeled {int(payload.get('passage_count', 0))} passages into "
            f"{len(topics)} semantic topics."
        ]
        for topic in topics:
            lines.append(f"- **{topic['label']}** ({topic['count']} passages)")
            lines.append(f"  - Keywords: {', '.join(topic['keywords'])}")
            for excerpt in topic["representative_docs"]:
                lines.append(f"  - Example: {' '.join(excerpt.split())}")
        summary = "\n".join(lines)
    return AnalysisResult(
        plugin="topics",
        data=payload,
        summary_markdown=summary,
        artifact_html=payload.get("artifact_html"),
        model_id=model_name,
        prompt_hash=hashlib.sha256(model_name.encode()).hexdigest()[:16],
        citations=citations,
    )


__all__ = [
    "DEFAULT_EMBEDDING_MODEL_EN",
    "DEFAULT_EMBEDDING_MODEL_ZH",
    "MIN_PASSAGES_FOR_TOPICS",
    "AnomalyItem",
    "TopicCluster",
    "detect_semantic_anomalies",
    "model_topics",
    "render_knowledge_map_html",
    "resolve_compute_device",
    "run_topic_modeling",
    "select_embedding_model_name",
    "split_markdown_passages",
]
