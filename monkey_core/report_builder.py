"""Versioned Markdown (footnotes) and HTML (<cite>/<details>) research report generator."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from monkey_core.models import AnalysisResult, Citation


class TextSection(BaseModel):
    """Narrative prose section in a deliverable research report."""

    heading: str
    body: str


class SearchSection(BaseModel):
    """Evidence retrieval section containing a query, notes, and source citations."""

    heading: str
    query: str
    citations: list[Citation] = Field(default_factory=list)
    notes: str = ""


class PluginSection(BaseModel):
    """Analytical tool output section with provenance and citations."""

    heading: str
    result: AnalysisResult


ReportSection = TextSection | SearchSection | PluginSection


class ReportBuilder:
    """Versioned Markdown ([^N] footnotes) and HTML (<cite>/<details>) research report generator."""

    title: str
    author: str
    version: str
    created_at: str
    sections: list[ReportSection]

    def __init__(
        self, title: str, *, author: str = "Monkey NG Analyst", version: str = "1.0"
    ) -> None:
        """Initialize the builder with report metadata and an empty section list."""
        self.title = title
        self.author = author
        self.version = version
        self.created_at = datetime.now(UTC).isoformat()
        self.sections: list[ReportSection] = []

    def add_text(self, heading: str, body: str) -> ReportBuilder:
        """Append a narrative prose section and return self for fluent chaining."""
        self.sections.append(TextSection(heading=heading, body=body))
        return self

    def add_search(
        self,
        heading: str,
        query: str,
        citations: Sequence[Citation],
        notes: str = "",
    ) -> ReportBuilder:
        """Append an evidence retrieval section and return self for fluent chaining."""
        self.sections.append(
            SearchSection(
                heading=heading, query=query, citations=list(citations), notes=notes
            )
        )
        return self

    def add_plugin_result(self, heading: str, result: AnalysisResult) -> ReportBuilder:
        """Append an analytical tool output section and return self for fluent chaining."""
        self.sections.append(PluginSection(heading=heading, result=result))
        return self

    # --- internal helpers -----------------------------------------------------

    @staticmethod
    def _page_suffix(citation: Citation) -> str:
        """Return `, p. {page}` for paginated citations, else an empty string."""
        return f", p. {citation.page}" if citation.page is not None else ""

    # --- Markdown rendering ---------------------------------------------------

    def render_md(self) -> str:
        """Render the full report as Markdown with a global [^N] footnote counter."""
        lines: list[str] = [
            f"# {self.title}",
            "",
            f"**Version:** {self.version} | **Author:** {self.author} | **Created:** {self.created_at}",
            "",
        ]
        fn_idx = 0
        footnote_defs: list[str] = []
        provenance_rows: list[tuple[str, str, str, str]] = []

        for section in self.sections:
            lines.append(f"## {section.heading}")
            lines.append("")
            if isinstance(section, TextSection):
                lines.append(section.body)
                lines.append("")
                continue

            citations = (
                section.citations if isinstance(section, SearchSection) else section.result.citations
            )
            if isinstance(section, SearchSection):
                lines.append(f"**Query:** {section.query}")
                lines.append("")
                if section.notes:
                    lines.append(f"**Notes:** {section.notes}")
                    lines.append("")
            else:
                result = section.result
                provenance_rows.append(
                    (section.heading, result.plugin, result.model_id, result.prompt_hash)
                )
                if result.summary_markdown:
                    lines.append(result.summary_markdown)
                    lines.append("")

            markers: list[str] = []
            for citation in citations:
                fn_idx += 1
                markers.append(f"[^{fn_idx}]")
                footnote_defs.append(
                    f"[^{fn_idx}]: **{citation.file_name}** "
                    f"(chunk {citation.chunk_index}{self._page_suffix(citation)}) — "
                    f"“{citation.excerpt}”"
                )
            if markers:
                lines.append(" ".join(markers))
                lines.append("")
                lines.append("**Sources:**")
                lines.append("")
                lines.extend(f"- {marker}" for marker in markers)
                lines.append("")

        if footnote_defs:
            lines.extend(footnote_defs)
            lines.append("")

        if provenance_rows:
            lines.append("## Reproducibility Provenance")
            lines.append("")
            lines.append("| Section | Plugin | Model ID | Prompt Hash |")
            lines.append("| --- | --- | --- | --- |")
            for row in provenance_rows:
                lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |")
            lines.append("")

        return "\n".join(lines)

    # --- HTML rendering -------------------------------------------------------

    @staticmethod
    def _esc(value: object) -> str:
        """Escape any untrusted string for safe HTML embedding."""
        return html.escape(str(value), quote=True)

    def render_html(self) -> str:
        """Render the full report as a self-contained HTML document."""
        esc = self._esc
        lines: list[str] = [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8" />',
            f"<title>{esc(self.title)}</title>",
            "<style>",
            "body { font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;",
            "  max-width: 60rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.55; color: #1a1a2e; }",
            "h1, h2 { line-height: 1.25; }",
            ".meta { color: #555; font-size: 0.9rem; }",
            "cite { color: #0b5394; font-style: normal; font-weight: 600; cursor: help; margin-left: 0.15rem; }",
            "details.sources { margin: 0.5rem 0 1.25rem; padding: 0.5rem 0.75rem;",
            "  background: #f4f6fa; border-left: 4px solid #0b5394; border-radius: 4px; }",
            "details.sources summary { cursor: pointer; font-weight: 600; }",
            "details.sources ol { margin: 0.5rem 0 0; padding-left: 1.5rem; }",
            "details.sources li { margin: 0.25rem 0; }",
            "table { border-collapse: collapse; margin: 1rem 0; }",
            "th, td { border: 1px solid #c9d1e0; padding: 0.4rem 0.7rem; text-align: left; }",
            "th { background: #e8edf5; }",
            "footer { margin-top: 2.5rem; border-top: 2px solid #c9d1e0; padding-top: 1rem; }",
            "pre { white-space: pre-wrap; background: #f4f6fa; padding: 0.75rem; border-radius: 4px; }",
            "</style>",
            "</head>",
            "<body>",
            f"<h1>{esc(self.title)}</h1>",
            f'<p class="meta">Version {esc(self.version)} &middot; {esc(self.author)} &middot; '
            f"Created {esc(self.created_at)}</p>",
        ]

        fn_idx = 0
        provenance_rows: list[tuple[str, AnalysisResult]] = []

        for section in self.sections:
            lines.append(f"<h2>{esc(section.heading)}</h2>")
            if isinstance(section, TextSection):
                lines.append(f"<p>{esc(section.body)}</p>")
                continue

            citations = (
                section.citations if isinstance(section, SearchSection) else section.result.citations
            )
            if isinstance(section, SearchSection):
                lines.append(f"<p><strong>Query:</strong> {esc(section.query)}</p>")
                if section.notes:
                    lines.append(f"<p><strong>Notes:</strong> {esc(section.notes)}</p>")
            else:
                result = section.result
                provenance_rows.append((section.heading, result))
                if result.summary_markdown:
                    lines.append(f"<pre>{esc(result.summary_markdown)}</pre>")

            if citations:
                fn_start = fn_idx + 1
                cite_tags: list[str] = []
                for _ in citations:
                    fn_idx += 1
                    cite_tags.append(f'<cite data-footnote="{fn_idx}">[{fn_idx}]</cite>')
                lines.append(" ".join(cite_tags))
                lines.append('<details class="sources">')
                lines.append(f"<summary>Sources ({len(citations)})</summary>")
                lines.append(f'<ol start="{fn_start}">')
                for citation in citations:
                    lines.append(
                        "<li>"
                        f"<strong>{esc(citation.file_name)}</strong> "
                        f"(chunk {citation.chunk_index}{esc(self._page_suffix(citation))}) — "
                        f"{esc(citation.excerpt)}"
                        "</li>"
                    )
                lines.append("</ol>")
                lines.append("</details>")

        if provenance_rows:
            lines.append("<footer>")
            lines.append("<h2>Reproducibility Provenance</h2>")
            lines.append("<table>")
            lines.append(
                "<thead><tr><th>Section</th><th>Plugin</th><th>Model ID</th>"
                "<th>Prompt Hash</th><th>Retrieval Config</th></tr></thead>"
            )
            lines.append("<tbody>")
            for heading, result in provenance_rows:
                config = esc(json.dumps(result.retrieval_config, ensure_ascii=False))
                lines.append(
                    "<tr>"
                    f"<td>{esc(heading)}</td>"
                    f"<td>{esc(result.plugin)}</td>"
                    f"<td>{esc(result.model_id)}</td>"
                    f"<td>{esc(result.prompt_hash)}</td>"
                    f"<td><code>{config}</code></td>"
                    "</tr>"
                )
            lines.append("</tbody>")
            lines.append("</table>")
            lines.append("</footer>")

        lines.append("</body>")
        lines.append("</html>")
        return "\n".join(lines)
