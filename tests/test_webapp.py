"""Tests for report rendering."""

from __future__ import annotations

from monkey_core.parser import parse_text
from webapp.pipeline import (
    ENRICH,
    PRESETS,
    QUOTES,
    Section,
    length_warnings,
    render_note,
    render_report,
)


def test_report_escapes_untrusted_markup() -> None:
    """Raw HTML and images from documents or the model never reach the report as markup."""
    docs = [parse_text("x", file_name="<script>name</script>.md")]
    section = Section("S", "<script>alert(1)</script> ![x](http://evil.test/p.png)")
    report = render_report("T", PRESETS["quick"], docs, [section], [], "m")
    assert "<script>" not in report
    assert report.count("<img") == 1  # only our logo
    assert 'src="http' not in report


def test_a_document_too_long_to_summarize_triggers_a_warning() -> None:
    """Only summaries read a whole document in one request; the other steps read it in parts."""
    docs = [parse_text("word " * 5000, file_name="big.md")]
    assert length_warnings(docs, (ENRICH,), num_ctx=1000)
    assert not length_warnings(docs, (QUOTES,), num_ctx=1000)
    assert not length_warnings(docs, (ENRICH,), num_ctx=100_000)


def test_report_starts_with_embedded_logo() -> None:
    report = render_report("Title", PRESETS["quick"], [], [], [], "model")
    assert report.index('<img class="logo" src="data:image/jpeg;base64,') < report.index("<h1>")


def test_only_the_keyword_network_and_the_topic_map_need_no_gpu() -> None:
    assert {key for key, preset in PRESETS.items() if not preset.uses_gpu} == {"themes", "topics"}


def test_a_note_holds_the_text_of_the_report() -> None:
    docs = [parse_text("x", file_name="a.md"), parse_text("y", file_name="b.md")]
    sections = [
        Section("Topics", "| A | B |\n|---|---|\n| 1 | 2 |", graph_html="<svg>chart</svg>"),
        Section("Tone", "Calm."),
    ]
    note = render_note(PRESETS["quick"], docs, sections, ["Too long."], "Why?", "J0007")
    assert note == (
        "**Quick look** · 2 documents · J0007\n\n"
        "**Research question:** Why?\n\n"
        "**Warning:** Too long.\n\n"
        "## Topics\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n"
        "The interactive chart is in the full report.\n\n"
        "## Tone\n\nCalm.\n\n"
        "## Documents analyzed\n\n- a.md\n- b.md\n\n"
        "Machine-generated. Check findings and quotes against the original documents.\n"
    )
    assert "Research question" not in render_note(PRESETS["quick"], docs, sections, [], "", "J0007")


def test_a_note_has_no_untrusted_markup() -> None:
    docs = [parse_text("x", file_name="<img src=a>.md")]
    text = "<script>alert(1)</script> ![x](http://evil.test/p.png) !!![y](http://evil.test/q.png)"
    note = render_note(PRESETS["quick"], docs, [Section("S", text)], [], "<b>Q</b>", "J0007")
    assert "<" not in note
    assert "![" not in note
    assert "[x](http://evil.test/p.png)" in note
