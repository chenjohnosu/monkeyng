"""The private review page of a report check: quotes, doubts and a sample for the user to judge."""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from webapp.report_check import Finding

__all__ = ["render_review"]

_STYLE = """
body{font:16px/1.55 system-ui,sans-serif;max-width:56rem;margin:2rem auto;padding:0 1rem;color:#1c2330}
h2{margin-top:2.2rem;border-bottom:2px solid #d5dbe6;padding-bottom:.3rem}
article{border:1px solid #d5dbe6;border-radius:6px;padding:.6rem .9rem;margin:.8rem 0}
blockquote{margin:.5rem 0;padding-left:.8rem;border-left:3px solid #d5dbe6;white-space:pre-wrap}
.meta{color:#5b6475} .private{background:#fff4d6;border-left:4px solid #d99a00;padding:.6rem .9rem}
"""


def _item(finding: Finding, *, show_check: bool) -> str:
    """Show one result; the sample leaves out the check's opinion so that it does not steer the user."""
    e = html.escape
    parts = [f"<article><strong>{e(finding.label)}</strong> <span class=meta>{e(finding.step)}, {e(finding.source)}</span>"]
    if finding.meaning:
        parts.append(f"<p>{e(finding.meaning)}</p>")
    parts.append(f"<blockquote>{e(finding.quote)}</blockquote>")
    if show_check:
        if finding.quote_note:
            parts.append(f"<p>{e(finding.quote_note.replace('*', '').strip())}</p>")
        parts.append(f"<p>Local model: <strong>{e(finding.verdict or 'no usable answer')}</strong>. {e(finding.reason)}</p>")
    else:
        parts.append("<p>☐ Right &nbsp; ☐ Wrong</p>")
    return "".join(parts) + "</article>"


def render_review(
    job: str, summary: Sequence[str], findings: Sequence[Finding], sample: Sequence[Finding], lost: Sequence[str]
) -> str:
    """Build the page; everything from the report is escaped."""
    doubts = [f for f in findings if f.quote_note or f.verdict != "fits"]
    nothing = "<p>None.</p>"
    return "".join([
        f"<!DOCTYPE html><html lang=en><meta charset=utf-8><title>Review of {html.escape(job)}</title><style>{_STYLE}</style>",
        f"<h1>Review of {html.escape(job)}</h1>",
        "<p class=private><strong>Private.</strong> This page quotes your documents. Do not paste it, or a picture of it, "
        "into an outside assistant. Only the summary below is safe to share.</p>",
        "<h2>Summary</h2><ul>", *(f"<li>{html.escape(line)}</li>" for line in summary), "</ul>",
        "<h2>For you to judge</h2><p>A random sample. Does each label fit its quote? The local model can repeat its own "
        "mistakes, so your judgment counts most. Print the page to tick the boxes.</p>",
        *([_item(f, show_check=False) for f in sample] or [nothing]),
        "<h2>Results with a doubt</h2>", *([_item(f, show_check=True) for f in doubts] or [nothing]),
        "<h2>Codes lost when the parts were joined</h2>",
        *([f"<p>{html.escape(code)}</p>" for code in lost] or [nothing]),
        "</html>",
    ])
