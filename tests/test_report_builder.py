"""Tests for the versioned Markdown/HTML research report builder."""

from __future__ import annotations

from monkey_core.models import AnalysisResult, Citation
from monkey_core.report_builder import ReportBuilder

XSS_PAYLOAD = "<script>alert('xss')</script> & quotes"


def _qda_result(prompt_hash: str) -> AnalysisResult:
    """Build a grounded-theory codebook plugin result with one citation."""
    return AnalysisResult(
        plugin="qda_codebook",
        data={"open_codes": {"Policy tension": 4, "Fiscal autonomy": 3}},
        summary_markdown="### Open codes\n- **Policy tension** (4)",
        model_id="claude-sonnet-5-5",
        prompt_hash=prompt_hash,
        retrieval_config={"top_k": 8, "language": "zh"},
        citations=[
            Citation(
                file_name="bilingual_policy.md",
                chunk_index=2,
                page=7,
                score=0.83,
                excerpt="Fiscal rules conflict with local autonomy goals.",
            )
        ],
    )


def _sentiment_result(prompt_hash: str) -> AnalysisResult:
    """Build a sentiment analysis plugin result with one citation."""
    return AnalysisResult(
        plugin="sentiment",
        data={"positive": 0.62, "negative": 0.21, "neutral": 0.17},
        summary_markdown="Overall tone is cautiously optimistic.",
        model_id="claude-sonnet-5-5",
        prompt_hash=prompt_hash,
        retrieval_config={"top_k": 8, "language": "zh"},
        citations=[
            Citation(
                file_name="interview_transcript.txt",
                chunk_index=0,
                score=0.74,
                excerpt="Officials remain hopeful but constrained by the rules.",
            )
        ],
    )


def _build_builder(qda_hash: str, sentiment_hash: str) -> ReportBuilder:
    """Assemble the multi-section bilingual deliverable report."""
    return (
        ReportBuilder("Bilingual Policy & QDA Deliverable", version="2.0")
        .add_text(
            "Executive Summary",
            "The corpus shows a recurring tension between fiscal rules and "
            "local autonomy.",
        )
        .add_search(
            heading="Evidence Retrieval",
            query="fiscal autonomy tension",
            citations=[
                Citation(
                    file_name="policy_white_paper.md",
                    chunk_index=1,
                    page=3,
                    score=0.91,
                    excerpt="Decentralization pressures remain unresolved.",
                )
            ],
            notes="Retrieved across bilingual sources.",
        )
        .add_plugin_result("Grounded Theory Codebook", _qda_result(qda_hash))
        .add_plugin_result("Sentiment Landscape", _sentiment_result(sentiment_hash))
    )


def test_report_builder_markdown_footnotes_sources_and_provenance() -> None:
    """Verify multi-section Markdown report emits matching [^1]/[^2] footnotes, **Sources:** blocks, and provenance table."""
    qda_hash = "3f9c1a0b7d2e4f5a6b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c"
    sentiment_hash = "9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a29182736455463728190abcd"
    builder = _build_builder(qda_hash, sentiment_hash)

    md = builder.render_md()

    assert "[^1]" in md
    assert "[^1]:" in md
    assert "**Sources:**" in md
    assert "Reproducibility Provenance" in md
    assert qda_hash in md
    assert sentiment_hash in md


def test_report_builder_html_escapes_special_chars_and_emits_cite_and_details() -> None:
    """Verify HTML renderer escapes <script>& tags while emitting <cite> and collapsible <details> elements."""
    builder = (
        ReportBuilder("Bilingual Policy & QDA Deliverable", version="2.0")
        .add_text("Executive Summary", XSS_PAYLOAD)
        .add_search(
            heading="Evidence Retrieval",
            query="fiscal autonomy tension",
            citations=[
                Citation(
                    file_name="policy_white_paper.md",
                    chunk_index=1,
                    excerpt=XSS_PAYLOAD,
                )
            ],
        )
        .add_plugin_result(
            "Grounded Theory Codebook",
            _qda_result("3f9c1a0b7d2e4f5a6b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c"),
        )
    )

    html_out = builder.render_html()

    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<cite " in html_out
    assert "<details" in html_out
    assert "<footer" in html_out


def test_report_builder_html_footnote_numbering_matches_ol_start() -> None:
    """Verify HTML footnote counters continue across sections and match each <ol start> value."""
    builder = (
        ReportBuilder("Bilingual Policy & QDA Deliverable", version="2.0")
        .add_search(
            heading="Evidence Retrieval",
            query="fiscal autonomy tension",
            citations=[
                Citation(
                    file_name="policy_white_paper.md",
                    chunk_index=1,
                    excerpt="Decentralization pressures remain unresolved.",
                ),
                Citation(
                    file_name="local_gazette.txt",
                    chunk_index=0,
                    excerpt="Resident surveys cite budget uncertainty.",
                ),
            ],
        )
        .add_plugin_result(
            "Grounded Theory Codebook",
            _qda_result("3f9c1a0b7d2e4f5a6b8c9d0e1f2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c"),
        )
    )

    html_out = builder.render_html()

    assert '<ol start="1">' in html_out
    assert '<ol start="3">' in html_out
    assert '<ol start="0">' not in html_out
    assert '<cite data-footnote="3">[3]</cite>' in html_out
