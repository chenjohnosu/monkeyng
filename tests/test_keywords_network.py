"""Tests for bilingual keyword extraction, co-occurrence networks, and Mermaid/Plotly rendering."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from monkey_core.keywords_network import (
    analyze_corpus_network,
    build_cooccurrence_network,
    extract_keywords,
    render_network_mermaid,
)
from monkey_core.language import BilingualTokenizer
from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text


def test_extract_keywords_en_and_zh_tfidf_and_yake(
    lexicon_dir: Path,
    sample_en_doc: ParsedDocument,
    sample_zh_doc: ParsedDocument,
) -> None:
    """Feed 3 EN docs and 3 ZH docs; assert both tfidf and yake return non-empty descending score-sorted lists."""
    tokenizer = BilingualTokenizer(lexicon_dir)
    en_docs = [
        parse_text(sample_en_doc.markdown, file_name=f"en_{i}.md", doc_id=f"en_{i}")
        for i in range(3)
    ]
    zh_docs = [
        parse_text(sample_zh_doc.markdown, file_name=f"zh_{i}.txt", doc_id=f"zh_{i}")
        for i in range(3)
    ]

    for docs in (en_docs, zh_docs):
        for method in ("tfidf", "yake"):
            keywords = extract_keywords(docs, tokenizer, method=method)
            assert len(keywords) > 0
            scores = [k.score for k in keywords]
            assert scores == sorted(scores, reverse=True)


def test_single_doc_automatically_lowers_min_cooccurrence_to_one(
    lexicon_dir: Path,
    sample_en_doc: ParsedDocument,
) -> None:
    """Verify single-document corpora drop effective_min_cooccurrence from 3 to 1 and produce edges."""
    tokenizer = BilingualTokenizer(lexicon_dir)
    keywords = extract_keywords([sample_en_doc], tokenizer, method="tfidf")
    graph, diagnostics = build_cooccurrence_network(
        [sample_en_doc], tokenizer, keywords, min_cooccurrence=3
    )
    assert diagnostics.effective_min_cooccurrence == 1
    assert diagnostics.edge_count >= 1
    assert graph.number_of_edges() >= 1


def test_documents_without_linked_keywords_still_give_a_chart(lexicon_dir: Path) -> None:
    """Two very short documents share no keyword pairs, so the network has nodes but no edges."""
    texts = ("The battery warranty is confusing.", "The harbor museum moved in spring.")
    docs = [parse_text(text, file_name=f"{i}.md", doc_id=str(i)) for i, text in enumerate(texts)]
    result = analyze_corpus_network(docs, BilingualTokenizer(lexicon_dir))
    assert result.data["node_count"] > 0
    assert result.data["edge_count"] == 0
    assert result.artifact_html


def test_mermaid_syntax_escapes_quotes_and_matches_edges() -> None:
    """Verify Mermaid output begins with graph TD, escapes double quotes, and matches expected edge count."""
    graph = nx.Graph()
    graph.add_node('policy "alpha"', score=0.5, frequency=3)
    graph.add_node("beta", score=0.4, frequency=2)
    graph.add_node("gamma", score=0.3, frequency=1)
    graph.add_edge('policy "alpha"', "beta", weight=2)
    graph.add_edge("beta", "gamma", weight=1)

    mermaid = render_network_mermaid(graph)
    assert mermaid.startswith("graph TD")
    assert "&quot;alpha&quot;" in mermaid
    assert mermaid.count("---|") == 2


def test_analyze_corpus_network_emits_plotly_html_and_diagnostics(
    lexicon_dir: Path,
    sample_en_doc: ParsedDocument,
) -> None:
    """Verify analyze_corpus_network populates node_count, edge_count, graph_density, community_clusters, Mermaid, and self-contained HTML."""
    tokenizer = BilingualTokenizer(lexicon_dir)
    result = analyze_corpus_network([sample_en_doc], tokenizer)

    assert result.artifact_mermaid.startswith("graph TD")
    assert "<html" in result.artifact_html
    assert "plotly" in result.artifact_html

    assert result.data["node_count"] > 0
    assert result.data["edge_count"] >= 1
    assert result.data["graph_density"] >= 0.0
    assert result.data["community_clusters"]
