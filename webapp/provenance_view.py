"""Readable HTML view of a provenance record, rendered from its JSON."""

from __future__ import annotations

import html
import json
from typing import Any

from monkey_core.provenance import (
    CacheReuseEvent,
    LLMCallEvent,
    ProvenanceRecord,
    StepEvent,
    TruncationEvent,
)

__all__ = ["render_provenance"]

_STYLE = """
body{font:15px/1.55 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1c2330}
h2{margin-top:2.2rem;border-bottom:2px solid #d5dbe6;padding-bottom:.3rem}
table{border-collapse:collapse;width:100%} th,td{border:1px solid #d5dbe6;padding:.35rem .55rem;vertical-align:top;text-align:left}
code{font-size:.85em;overflow-wrap:anywhere} pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:.7rem}
details{border:1px solid #d5dbe6;border-radius:6px;padding:.4rem .7rem;margin:.5rem 0} summary{cursor:pointer}
.step{margin-top:1.4rem;font-weight:600} .meta{color:#5b6475}
.warn{background:#fff4d6;border-left:4px solid #d99a00;padding:.6rem .9rem}
"""


def _esc(value: object) -> str:
    if value is None:
        return ""
    return html.escape(str(value))


def _table(head: list[str], rows: list[list[str]]) -> str:
    """Build a table; cells are already-escaped HTML."""
    parts = ["<table>", "<tr>"]
    parts.extend(f"<th>{_esc(h)}</th>" for h in head)
    parts.append("</tr>")
    for row in rows:
        parts.append("<tr>")
        parts.extend(f"<td>{cell}</td>" for cell in row)
        parts.append("</tr>")
    parts.append("</table>")
    return "\n".join(parts)


def _pairs(values: dict[str, Any]) -> str:
    rows = []
    for key, value in values.items():
        if isinstance(value, (list, dict)):
            cell = f"<code>{_esc(json.dumps(value, ensure_ascii=False))}</code>"
        else:
            cell = _esc(value)
        rows.append([_esc(key), cell])
    return _table(["Name", "Value"], rows)


def _call(event: LLMCallEvent) -> str:
    facts = [
        f"{event.duration_s:.1f} s",
        f"{event.prompt_tokens if event.prompt_tokens is not None else '?'} tokens in",
        f"{event.output_tokens if event.output_tokens is not None else '?'} tokens out",
    ]
    if event.attempts > 1:
        facts.append(f"{event.attempts} attempts ({', '.join(event.retry_reasons)})")
    if event.input_cut_off:
        facts.append("INPUT MAY BE CUT OFF")
    if event.output_cut_off:
        facts.append("ANSWER CUT OFF")
    parts = [
        "<details>",
        (
            f"<summary>{event.seq}. Model request to {_esc(event.model)} &middot; "
            + ", ".join(_esc(fact) for fact in facts)
            + "</summary>"
        ),
        (
            f'<p class="meta">{_esc(event.role)} &middot; {_esc(event.started_at)} &middot; '
            f'Options: <code>{_esc(json.dumps(event.options, ensure_ascii=False))}</code></p>'
        ),
    ]
    for title, text in (
        ("System prompt", event.system_prompt),
        ("Prompt", event.prompt),
        ("Response", event.response),
    ):
        if text:
            parts.append(f"<h4>{title}</h4>")
            parts.append(f"<pre>{_esc(text)}</pre>")
    parts.append("</details>")
    return "\n".join(parts)


def _event(event: StepEvent | LLMCallEvent | CacheReuseEvent | TruncationEvent) -> str:
    if isinstance(event, LLMCallEvent):
        return _call(event)
    if isinstance(event, CacheReuseEvent):
        made = event.created_at or "at an unknown time"
        return "\n".join(
            [
                "<details>",
                (
                    f"<summary>{event.seq}. Reused an earlier result: {_esc(event.stage)} "
                    f"by {_esc(event.model)}, made {_esc(made)}</summary>"
                ),
                (
                    f'<p class="meta">Content hash {_esc(event.content_hash)} &middot; '
                    f"Fingerprint {_esc(event.fingerprint)}</p>"
                ),
                (
                    "<pre>"
                    f"{_esc(json.dumps(event.value, ensure_ascii=False, indent=2))}"
                    "</pre>"
                ),
                "</details>",
            ]
        )
    if isinstance(event, TruncationEvent):
        return (
            f'<p class="warn">{event.seq}. Document {_esc(event.doc_id)} was shortened to '
            f"{event.kept_chars} of {event.total_chars} characters: {_esc(event.reason)}</p>"
        )
    if event.phase == "start":
        return f'<p class="step">{event.seq}. Step {_esc(event.step)} started {_esc(event.at)}</p>'
    if event.failed:
        return (
            f'<p class="meta">{event.seq}. Step {_esc(event.step)} failed: '
            f"{_esc(event.error or 'unknown error')} ({_esc(event.at)})</p>"
        )
    return f'<p class="meta">{event.seq}. Step {_esc(event.step)} finished ({_esc(event.at)})</p>'


def render_provenance(record: ProvenanceRecord) -> str:
    """Render the whole record as one self-contained page without scripts."""
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head>',
        '<meta charset="utf-8" />',
        f"<title>Provenance of {_esc(record.job)}</title>",
        f"<style>{_STYLE}</style>",
        "</head><body>",
        f"<h1>Provenance of {_esc(record.job)}</h1>",
        (
            f'<p class="meta">Analysis: {_esc(record.analysis)} &middot; created '
            f"{_esc(record.created_at)} &middot; finished {_esc(record.finished_at)} &middot; "
            f"format version {_esc(record.format_version)}</p>"
        ),
    ]
    if record.report is not None:
        parts.append(
            f'<p>Report: {_esc(record.report.path)} (SHA-256 {_esc(record.report.sha256)})</p>'
        )
    for warning in record.cut_off_warnings:
        parts.append(f'<p class="warn">{_esc(warning)}</p>')
    parts.append("<h2>Models</h2>")
    parts.append(
        _table(
            ["Role", "Model", "Fingerprint"],
            [[_esc(m.role), _esc(m.name), _esc(m.digest)] for m in record.models],
        )
    )
    parts.append("<h2>Settings</h2>")
    parts.append(_pairs(record.settings))
    parts.append("<h2>System</h2>")
    parts.append(_pairs({"code version": record.code_version, **record.system}))
    parts.append("<h2>Documents</h2>")
    doc_rows = []
    for doc in record.documents:
        if doc.original_path and doc.original_sha256:
            original = f"{_esc(doc.original_path)} (SHA-256 {_esc(doc.original_sha256)})"
        else:
            original = "not available"
        doc_rows.append(
            [
                f"{_esc(doc.doc_id)} ({_esc(doc.file_name)}, {_esc(doc.language)})",
                f"{doc.characters:,}",
                f"{_esc(doc.extracted_path)} (SHA-256 {_esc(doc.extracted_sha256)})",
                original,
            ]
        )
    parts.append(_table(["Document", "Characters", "Extracted text", "Original file"], doc_rows))
    verbatim = sum(1 for p in record.passages if p.verbatim)
    parts.append(
        f"<p>{len(record.passages)} passages, {verbatim} with an exact position in the "
        "extracted text. Their positions are in the JSON file.</p>"
    )
    parts.append("<h2>What happened, in order</h2>")
    parts.extend(_event(event) for event in record.events)
    parts.append("</body></html>")
    return "\n".join(parts)
