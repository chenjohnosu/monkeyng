"""Bilingual TF-IDF/YAKE keywords, NetworkX co-occurrence diagnostics, and Mermaid/Plotly graphs."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from itertools import combinations
from typing import Literal

import networkx as nx
import numpy as np
import plotly.graph_objects as go
import yake
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer

from monkey_core.language import BilingualTokenizer
from monkey_core.models import AnalysisResult, Citation, ParsedDocument


class KeywordScore(BaseModel):
    """Extracted corpus keyword with statistical salience score and raw token frequency."""

    term: str
    score: float
    frequency: int


class NetworkDiagnostics(BaseModel):
    """Structural metrics and community partitions for a keyword co-occurrence graph."""

    keywords: list[KeywordScore]
    node_count: int
    edge_count: int
    graph_density: float
    top_central_nodes: list[tuple[str, float]]
    community_clusters: list[list[str]]
    effective_min_cooccurrence: int


def extract_keywords(
    docs: Sequence[ParsedDocument],
    tokenizer: BilingualTokenizer,
    *,
    method: Literal["tfidf", "yake"] = "tfidf",
    top_n: int = 20,
) -> list[KeywordScore]:
    """Extract top_n bilingual keywords sorted by descending salience score."""
    if not docs:
        return []
    token_lists: list[list[str]] = [
        tokenizer.tokenize(doc.markdown, language=doc.language) for doc in docs
    ]
    if not any(token_lists):
        return []

    global_counter: Counter[str] = Counter()
    for toks in token_lists:
        global_counter.update(toks)

    if method == "tfidf":
        vectorizer = TfidfVectorizer(analyzer=lambda toks: toks, lowercase=False)
        matrix = vectorizer.fit_transform(token_lists)
        feature_names = vectorizer.get_feature_names_out()
        mean_weights = np.asarray(matrix.mean(axis=0)).ravel()
        candidates: list[KeywordScore] = []
        for index, name in enumerate(feature_names):
            term = str(name)
            candidates.append(
                KeywordScore(
                    term=term,
                    score=round(float(mean_weights[index]), 6),
                    frequency=int(global_counter.get(term, 0)),
                )
            )
        candidates.sort(key=lambda k: (-k.score, -k.frequency, k.term))
        return candidates[:top_n]

    joined_text = " ".join(token for doc_tokens in token_lists for token in doc_tokens)
    extractor = yake.KeywordExtractor(lan="en", n=1, top=top_n * 2)
    candidates = []
    for keyword, raw_score in extractor.extract_keywords(joined_text):
        term = str(keyword)
        if term not in global_counter:
            continue
        candidates.append(
            KeywordScore(
                term=term,
                score=round(1.0 / (1.0 + float(raw_score)), 6),
                frequency=int(global_counter[term]),
            )
        )
    candidates.sort(key=lambda k: (-k.score, -k.frequency, k.term))
    return candidates[:top_n]


def build_cooccurrence_network(
    docs: Sequence[ParsedDocument],
    tokenizer: BilingualTokenizer,
    keywords: Sequence[KeywordScore],
    *,
    min_cooccurrence: int = 2,
) -> tuple[nx.Graph, NetworkDiagnostics]:
    """Build a sentence-level co-occurrence NetworkX graph and compute structural diagnostics."""
    effective_min = 1 if len(docs) <= 1 else max(1, min_cooccurrence)
    candidate_terms = {kw.term for kw in keywords}

    pair_counts: Counter[tuple[str, str]] = Counter()
    for doc in docs:
        for sentence_tokens in tokenizer.tokenize_sentences(doc.markdown, language=doc.language):
            present_terms = set(sentence_tokens) & candidate_terms
            if len(present_terms) < 2:
                continue
            pair_counts.update(combinations(sorted(present_terms), 2))

    graph = nx.Graph()
    for kw in keywords:
        graph.add_node(kw.term, score=kw.score, frequency=kw.frequency)
    for (u, v), count in pair_counts.items():
        if count >= effective_min:
            graph.add_edge(u, v, weight=int(count))

    density = 0.0 if graph.number_of_nodes() < 2 else float(nx.density(graph))

    centrality = nx.degree_centrality(graph)
    top_central_nodes = [
        (str(node), float(weight))
        for node, weight in sorted(centrality.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    if graph.number_of_edges() > 0:
        clusters = nx.community.greedy_modularity_communities(graph, weight="weight")
        community_clusters: list[list[str]] = [sorted(cluster) for cluster in clusters]
    else:
        community_clusters = [[node] for node in sorted(graph.nodes())]

    diagnostics = NetworkDiagnostics(
        keywords=list(keywords),
        node_count=int(graph.number_of_nodes()),
        edge_count=int(graph.number_of_edges()),
        graph_density=density,
        top_central_nodes=top_central_nodes,
        community_clusters=community_clusters,
        effective_min_cooccurrence=int(effective_min),
    )
    return graph, diagnostics


def render_network_mermaid(graph: nx.Graph, max_edges: int = 40) -> str:
    """Render top weighted co-occurrence edges as a valid quote-escaped Mermaid graph TD diagram."""
    lines = ["graph TD"]
    nodes = sorted(graph.nodes())
    node_ids = {node: f"N{index}" for index, node in enumerate(nodes)}

    def _escape(term: str) -> str:
        return term.replace('"', "&quot;")

    for node in nodes:
        lines.append(f'    {node_ids[node]}["{_escape(node)}"]')

    edge_list: list[tuple[str, str, float]] = []
    for u, v, data in graph.edges(data=True):
        edge_list.append((str(u), str(v), float(data.get("weight", 1))))
    edge_list.sort(key=lambda e: (-e[2], e[0], e[1]))
    for u, v, weight in edge_list[:max_edges]:
        weight_label = f"{int(weight)}" if float(weight).is_integer() else f"{weight}"
        lines.append(
            f'    {node_ids[u]}["{_escape(u)}"] ---|{weight_label}| '
            f'{node_ids[v]}["{_escape(v)}"]'
        )

    return "\n".join(lines)


def render_network_plotly_html(
    graph: nx.Graph,
    diagnostics: NetworkDiagnostics,
    title: str = "Keyword Co-occurrence Network",
) -> str:
    """Render a self-contained interactive Plotly HTML spring-layout network graph."""
    if graph.number_of_nodes() > 0:
        positions = nx.spring_layout(graph, seed=42, weight="weight")
    else:
        positions = {}

    edge_x: list[float] = []
    edge_y: list[float] = []
    for u, v in graph.edges():
        edge_x.extend([float(positions[u][0]), float(positions[v][0]), float("nan")])
        edge_y.extend([float(positions[u][1]), float(positions[v][1]), float("nan")])
    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1.0, color="#9aa5b1"),
        hoverinfo="none",
        name="edges",
    )

    node_ids = list(graph.nodes())
    node_x = [float(positions[node][0]) for node in node_ids]
    node_y = [float(positions[node][1]) for node in node_ids]
    degrees = dict(graph.degree())
    max_degree = max(degrees.values(), default=0) or 1  # no keywords or no links between them
    node_size = [8.0 + 14.0 * (degrees[node] / max_degree) for node in node_ids]
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        marker=dict(size=node_size, color="#3b6ea5", line=dict(width=1.0, color="#ffffff")),
        text=[str(node) for node in node_ids],
        textposition="top center",
        hovertemplate="%{text}<extra></extra>",
        name="nodes",
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=dict(text=title),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="#ffffff",
    )
    return str(fig.to_html(full_html=True, include_plotlyjs=True, config={"displaylogo": False}))


def analyze_corpus_network(
    docs: Sequence[ParsedDocument],
    tokenizer: BilingualTokenizer,
    *,
    method: Literal["tfidf", "yake"] = "tfidf",
    top_n: int = 20,
    min_cooccurrence: int = 2,
) -> AnalysisResult:
    """Run end-to-end keyword extraction, network diagnostics, and Mermaid/Plotly artifact generation."""
    keywords = extract_keywords(docs, tokenizer, method=method, top_n=top_n)
    graph, diagnostics = build_cooccurrence_network(
        docs, tokenizer, keywords, min_cooccurrence=min_cooccurrence
    )
    mermaid = render_network_mermaid(graph)
    html = render_network_plotly_html(graph, diagnostics)

    citations: list[Citation] = []
    for doc in docs:
        excerpt = doc.chunks[0].text[:200] if doc.chunks else ""
        citations.append(Citation(file_name=doc.file_name, doc_id=doc.doc_id, excerpt=excerpt))

    summary_lines = [
        "# Keyword Co-occurrence Network",
        "",
        f"- Method: `{method}`",
        f"- Keywords: {len(keywords)}",
        f"- Nodes: {diagnostics.node_count}",
        f"- Edges: {diagnostics.edge_count}",
        f"- Density: {diagnostics.graph_density:.4f}",
        f"- Effective min co-occurrence: {diagnostics.effective_min_cooccurrence}",
        "",
        "## Top central nodes",
        "",
    ]
    for node, weight in diagnostics.top_central_nodes:
        summary_lines.append(f"- {node} ({weight:.4f})")

    return AnalysisResult(
        plugin="keywords_network",
        data={
            "method": method,
            "top_n": top_n,
            "min_cooccurrence": min_cooccurrence,
            "keywords": [kw.model_dump() for kw in keywords],
            "node_count": diagnostics.node_count,
            "edge_count": diagnostics.edge_count,
            "graph_density": diagnostics.graph_density,
            "top_central_nodes": diagnostics.top_central_nodes,
            "community_clusters": diagnostics.community_clusters,
            "effective_min_cooccurrence": diagnostics.effective_min_cooccurrence,
        },
        summary_markdown="\n".join(summary_lines),
        artifact_html=html,
        artifact_mermaid=mermaid,
        model_id=f"statistical:{method}",
        prompt_hash=hashlib.sha256(f"{method}:{top_n}:{min_cooccurrence}".encode()).hexdigest()[:16],
        citations=citations,
    )


__all__ = [
    "KeywordScore",
    "NetworkDiagnostics",
    "analyze_corpus_network",
    "build_cooccurrence_network",
    "extract_keywords",
    "render_network_mermaid",
    "render_network_plotly_html",
]
