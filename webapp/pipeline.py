"""Preset analysis sequences and HTML report rendering."""

from __future__ import annotations

import asyncio
import base64
import html
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from markdown_it import MarkdownIt

from monkey_core.cache import DiskStageCache
from monkey_core.keywords_network import analyze_corpus_network
from monkey_core.language import BilingualTokenizer
from monkey_core.models import AnalysisResult, ParsedDocument
from monkey_core.ports import LLMProvider
from monkey_core.practitioner import (
    compare_subcorpora,
    extract_entities,
    extract_timeline,
    mine_quotes,
    segment_personas,
)
from monkey_core.processing import process_documents
from monkey_core.provenance import (
    ModelRecord,
    ProvenanceRecord,
    ProvenanceRecorder,
    estimate_tokens,
    recording,
)
from monkey_core.provenance_bundle import (
    ArtifactNames,
    OriginalFile,
    artifact_names,
    build_record,
    write_bundle,
)
from monkey_core.qda import (
    categorize_deductive,
    cluster_and_axial_code,
    generate_codebook,
    interpret_meta_synthesis,
)
from monkey_core.sentiment import analyze_sentiment, analyze_stance
from monkey_core.topics import run_topic_modeling


@dataclass(frozen=True)
class Step:
    """One section of a report."""

    key: str
    title: str


# A report, also a downloaded one, may load or send nothing: the browser blocks every outside connection.
REPORT_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; "
    "form-action 'none'; base-uri 'none'"
)
ENRICH = Step("enrich", "Document summaries")
NETWORK = Step("network", "Themes and keyword network")
SENTIMENT = Step("sentiment", "Sentiment")
CODEBOOK = Step("codebook", "Codebook")
INTERPRET = Step("interpret", "Interpretation")
QUOTES = Step("quotes", "Quotes")
PERSONAS = Step("personas", "Personas")
STANCE = Step("stance", "Stance toward named entities")
TOPICS = Step("topics", "Topic map")
AXIAL = Step("axial", "Groups of codes")
CATEGORIES = Step("categories", "Sorting into categories")
TIMELINE = Step("timeline", "Timeline")
ENTITIES = Step("entities", "People, places and organizations")
COMPARISON = Step("comparison", "Comparison")


@dataclass(frozen=True)
class Preset:
    """A named, fixed sequence of analysis steps.

    single: one analysis, listed apart from the reports.
    terms: what the user may list for it, such as "Categories"; "" if it takes no list.
    """

    title: str
    description: str
    steps: tuple[Step, ...]
    needs_question: bool = False
    uses_topic: bool = False
    single: bool = False
    terms: str = ""
    needs_terms: bool = False
    compares: bool = False

    @property
    def uses_gpu(self) -> bool:
        """True if any step asks the language model; the keyword network and topic map do not."""
        return any(step not in (NETWORK, TOPICS) for step in self.steps)


PRESETS: dict[str, Preset] = {
    "quick": Preset(
        "Quick look",
        "Main themes and overall tone. The fastest option.",
        (NETWORK, SENTIMENT),
    ),
    "interview": Preset(
        "Interview study",
        "Summaries, themes, codebook, interpretation and quotes.",
        (ENRICH, NETWORK, CODEBOOK, INTERPRET, QUOTES),
        needs_question=True,
        uses_topic=True,
    ),
    "market": Preset(
        "Market research",
        "Summaries, personas, quotes and stance toward brands or products.",
        (ENRICH, PERSONAS, QUOTES, STANCE),
        uses_topic=True,
    ),
    "summaries": Preset(
        "Document summaries",
        "A summary and the themes of every document. Later reports on the same documents reuse it.",
        (ENRICH,),
        single=True,
    ),
    "themes": Preset(
        "Keyword network",
        "Frequent keywords and which ones appear together. Does not hold up chat.",
        (NETWORK,),
        single=True,
    ),
    "topics": Preset(
        "Topic map",
        "Groups passages with similar wording and marks unusual ones. Does not hold up chat.",
        (TOPICS,),
        single=True,
    ),
    "codebook": Preset(
        "Codebook",
        "Codes with definitions and example quotes.",
        (CODEBOOK,),
        needs_question=True,
        single=True,
    ),
    "axial": Preset(
        "Groups of codes",
        "Groups related passages and names what connects them.",
        (ENRICH, AXIAL),
        single=True,
    ),
    "categories": Preset(
        "Sort into categories",
        "Sorts the documents into categories that you list.",
        (CATEGORIES,),
        single=True,
        terms="Categories",
        needs_terms=True,
    ),
    "interpretation": Preset(
        "Interpretation",
        "One overall interpretation of all documents.",
        (INTERPRET,),
        needs_question=True,
        single=True,
    ),
    "sentiment": Preset(
        "Sentiment",
        "Overall tone, and tone by aspect.",
        (SENTIMENT,),
        single=True,
        terms="Aspects",
    ),
    "stance": Preset(
        "Stance",
        "Positions toward people, brands or organizations.",
        (STANCE,),
        single=True,
        terms="Names",
    ),
    "quotes": Preset(
        "Quotes",
        "Short word-for-word quotes.",
        (QUOTES,),
        uses_topic=True,
        single=True,
    ),
    "personas": Preset(
        "Personas",
        "Typical participants, with needs and pain points.",
        (PERSONAS,),
        single=True,
    ),
    "timeline": Preset(
        "Timeline",
        "Dated events in order.",
        (TIMELINE,),
        single=True,
    ),
    "entities": Preset(
        "People, places and organizations",
        "Names in the documents and their roles.",
        (ENTITIES,),
        single=True,
        terms="Types of names",
    ),
    "comparison": Preset(
        "Compare two knowledge bases",
        "Shared themes and differences between two sets of documents.",
        (COMPARISON,),
        single=True,
        compares=True,
    ),
}


@dataclass
class Settings:
    """What the analysis steps need beyond the documents."""

    llm: LLMProvider
    cache: DiskStageCache
    lexicon_dir: str
    num_ctx: int
    research_question: str = ""
    topic: str = ""
    terms: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()  # each document's knowledge base; a comparison needs two

    @property
    def part_tokens(self) -> int:
        """How much text one model call reads: a third of the context, leaving room for the answer."""
        return self.num_ctx // 3


@dataclass
class Section:
    """A finished report section."""

    title: str
    markdown: str
    graph_html: str | None = None
    failed: bool = False


ProgressCallback = Callable[[str], Awaitable[None] | None]


def length_warnings(docs: list[ParsedDocument], steps: tuple[Step, ...], num_ctx: int) -> list[str]:
    """Warn where a single request would likely exceed the model's context window."""
    limit = int(num_ctx * 0.8)
    warnings: list[str] = []
    if ENRICH in steps:
        long_docs = [d.file_name for d in docs if estimate_tokens(d.markdown) > limit]
        if long_docs:
            warnings.append(
                "These documents are probably too long to summarize in full: " + ", ".join(long_docs)
            )
    return warnings


async def _run_step(
    step: Step, docs: list[ParsedDocument], s: Settings, progress: ProgressCallback
) -> tuple[list[ParsedDocument], Section]:
    result: AnalysisResult
    if step == ENRICH:

        async def on_stage(stage: str, done: int, total: int) -> None:
            await _notify(progress, f"{stage}: document {done} of {total}")

        docs = await process_documents(docs, s.llm, path="general", cache=s.cache, on_progress=on_stage)
        parts = [f"### {d.file_name}\n\n{d.holistic_summary or '(no summary)'}" for d in docs]
        return docs, Section(step.title, "\n\n".join(parts))
    if step == NETWORK:
        result = await asyncio.to_thread(
            analyze_corpus_network, docs, BilingualTokenizer(s.lexicon_dir)
        )
        return docs, Section(step.title, result.summary_markdown, graph_html=result.artifact_html)
    if step == TOPICS:
        result = await asyncio.to_thread(
            run_topic_modeling, docs, device="cpu", lexicon_dir=s.lexicon_dir
        )
        return docs, Section(step.title, result.summary_markdown, graph_html=result.artifact_html)
    terms = list(s.terms) or None
    if step == SENTIMENT:
        result = await analyze_sentiment(docs, s.llm, aspects=terms, part_tokens=s.part_tokens)
    elif step == CODEBOOK:
        result = await generate_codebook(
            docs,
            s.llm,
            research_question=s.research_question,
            part_tokens=s.part_tokens,
        )
    elif step == INTERPRET:
        result = await interpret_meta_synthesis(
            docs,
            s.llm,
            research_question=s.research_question,
            part_tokens=s.part_tokens,
        )
    elif step == QUOTES:
        result = await mine_quotes(
            docs, s.llm, topic_focus=s.topic, part_tokens=s.part_tokens
        )
    elif step == PERSONAS:
        result = await segment_personas(docs, s.llm, part_tokens=s.part_tokens)
    elif step == STANCE:
        result = await analyze_stance(
            docs, s.llm, target_entities=terms, part_tokens=s.part_tokens
        )
    elif step == AXIAL:
        result = await cluster_and_axial_code(docs, s.llm)
    elif step == CATEGORIES:
        result = await categorize_deductive(
            docs, [], s.llm, categories=s.terms, part_tokens=s.part_tokens
        )
    elif step == TIMELINE:
        result = await extract_timeline(docs, s.llm, part_tokens=s.part_tokens)
    elif step == ENTITIES:
        result = await extract_entities(
            docs, [], s.llm, entity_types=terms, part_tokens=s.part_tokens
        )
    elif step == COMPARISON:
        result = await _compare(docs, s)
    else:
        raise ValueError(f"Unknown step: {step.key}")
    return docs, Section(step.title, result.summary_markdown)


async def _compare(docs: list[ParsedDocument], s: Settings) -> AnalysisResult:
    """Compare the documents of the two knowledge bases named in the settings."""
    names = list(dict.fromkeys(s.groups))
    if len(names) != 2:
        raise ValueError("A comparison needs two knowledge bases.")
    first, second = (
        [doc for doc, group in zip(docs, s.groups, strict=True) if group == name] for name in names
    )
    return await compare_subcorpora(
        first,
        second,
        s.llm,
        group_a_label=names[0],
        group_b_label=names[1],
        part_tokens=s.part_tokens,
    )


async def _notify(progress: ProgressCallback, message: str) -> None:
    outcome = progress(message)
    if outcome is not None:
        await outcome


async def run_preset_with_docs(
    preset: Preset,
    docs: list[ParsedDocument],
    settings: Settings,
    on_step: Callable[[int], None],
    progress: ProgressCallback,
    *,
    recorder: ProvenanceRecorder | None = None,
) -> tuple[list[ParsedDocument], list[Section]]:
    """Run every step of a preset; return the final documents and the sections.

    A failed step is recorded and the rest still run. With a recorder, each step is marked.
    """
    sections: list[Section] = []
    for index, step in enumerate(preset.steps):
        on_step(index)
        if recorder is not None:
            recorder.begin_step(step.key)
        try:
            docs, section = await _run_step(step, docs, settings, progress)
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            section = Section(step.title, f"This step failed: {reason}", failed=True)
        if recorder is not None:
            recorder.end_step(
                failed=section.failed, error=section.markdown if section.failed else None
            )
        sections.append(section)
    return docs, sections


async def run_preset(
    preset: Preset,
    docs: list[ParsedDocument],
    settings: Settings,
    on_step: Callable[[int], None],
    progress: ProgressCallback,
) -> list[Section]:
    """Run every step of a preset; a failed step is recorded and the rest still run."""
    _, sections = await run_preset_with_docs(preset, docs, settings, on_step, progress)
    return sections


async def produce_report(
    preset_key: str,
    docs: list[ParsedDocument],
    settings: Settings,
    *,
    title: str,
    job_number: int,
    code_version: str,
    models: Sequence[ModelRecord],
    originals: Mapping[str, OriginalFile],
    out_dir: Path,
    on_step: Callable[[int], None],
    progress: ProgressCallback,
    created: datetime | None = None,
    ollama_version: str = "",
) -> tuple[ArtifactNames, ProvenanceRecord]:
    """Run a preset while recording provenance; write the report, provenance JSON and zip."""
    preset = PRESETS[preset_key]
    created = created or datetime.now(UTC)
    names = artifact_names(created, job_number, preset_key)
    recorder = ProvenanceRecorder()
    with recording(recorder):
        final_docs, sections = await run_preset_with_docs(
            preset, docs, settings, on_step, progress, recorder=recorder
        )
    warnings = length_warnings(final_docs, preset.steps, settings.num_ctx)
    warnings += recorder.cut_off_warnings()
    job = f"J{job_number:04d}"
    report_html = render_report(
        title,
        preset,
        final_docs,
        sections,
        warnings,
        ", ".join(sorted({m.name for m in models})),
        settings.research_question,
        job=job,
        provenance_name=names.provenance,
    )
    record = build_record(
        recorder,
        job=job,
        analysis=preset_key,
        created_at=created.astimezone(UTC).isoformat(timespec="seconds"),
        code_version=code_version,
        models=models,
        settings={
            "preset": preset_key,
            "steps": [s.key for s in preset.steps],
            "research_question": settings.research_question,
            "topic": settings.topic,
            "terms": list(settings.terms),
            "groups": list(settings.groups),
            "num_ctx": settings.num_ctx,
            "processing_path": "general",
        },
        docs=final_docs,
        originals=originals,
    )
    if ollama_version:
        record.system["ollama"] = ollama_version
    intermediate = {
        f"documents/{i + 1:03d}.json": d.model_dump_json(indent=2) for i, d in enumerate(final_docs)
    }
    for i, (step, section) in enumerate(zip(preset.steps, sections, strict=True)):
        intermediate[f"sections/{i + 1:02d}_{step.key}.md"] = section.markdown
    final = write_bundle(
        record,
        out_dir=out_dir,
        names=names,
        report_html=report_html,
        docs=final_docs,
        originals=originals,
        intermediate=intermediate,
    )
    (out_dir / f"{names.stem}_note.md").write_text(
        render_note(preset, final_docs, sections, warnings, settings.research_question, job),
        encoding="utf-8",
    )
    return names, final


def _markdown(text: str) -> str:
    # Documents and model output are untrusted: raw HTML stays escaped, images are off.
    renderer = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
    return str(renderer.render(text))


def render_note(
    preset: Preset,
    docs: list[ParsedDocument],
    sections: list[Section],
    warnings: list[str],
    research_question: str,
    job: str,
) -> str:
    """Render the report's text as Markdown for an Open WebUI note; charts stay in the report."""
    count = "1 document" if len(docs) == 1 else f"{len(docs)} documents"
    blocks = [f"**{preset.title}** · {count} · {job}"]
    if research_question:
        blocks.append(f"**Research question:** {research_question}")
    blocks += [f"**Warning:** {warning}" for warning in warnings]
    for section in sections:
        blocks.append(f"## {section.title}")
        blocks.append(section.markdown)
        if section.graph_html:
            blocks.append("The interactive chart is in the full report.")
    blocks.append("## Documents analyzed")
    blocks.append("\n".join(f"- {doc.file_name}" for doc in docs))
    blocks.append("Machine-generated. Check findings and quotes against the original documents.")
    text = "\n\n".join(blocks) + "\n"
    # Documents and model output are untrusted: no raw HTML and no images, as in the report.
    text = text.replace("<", "&lt;")
    return re.sub(r"!+\[", "[", text)


# Embedded so that downloaded reports keep the logo.
_LOGO = base64.b64encode(Path(__file__).with_name("logo.jpg").read_bytes()).decode("ascii")

_STYLE = """
.logo{display:block;width:128px;height:128px;margin:0 auto 1rem;border-radius:50%}
body{font:16px/1.6 system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#1c2330}
h1{margin-bottom:.2rem} h2{margin-top:2.5rem;border-bottom:2px solid #d5dbe6;padding-bottom:.3rem}
.meta{color:#5b6475} .warn{background:#fff4d6;border-left:4px solid #d99a00;padding:.6rem .9rem}
.failed{background:#fde8e8;border-left:4px solid #b42318;padding:.1rem .9rem}
table{border-collapse:collapse;width:100%} th,td{border:1px solid #d5dbe6;padding:.4rem .6rem;vertical-align:top;text-align:left}
iframe{width:100%;height:32rem;border:1px solid #d5dbe6}
"""


def render_report(
    title: str,
    preset: Preset,
    docs: list[ParsedDocument],
    sections: list[Section],
    warnings: list[str],
    models: str,
    research_question: str = "",
    *,
    job: str = "",
    provenance_name: str = "",
) -> str:
    """Render the sections as one self-contained HTML document."""
    esc = html.escape
    out = [
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{REPORT_POLICY}">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{esc(title)}</title><style>{_STYLE}</style></head><body>",
        f'<img class="logo" src="data:image/jpeg;base64,{_LOGO}" alt="Monkey 4">',
        f"<h1>{esc(title)}</h1>",
        f'<p class="meta">{esc(preset.title)} &middot; {len(docs)} documents &middot; '
        f"{datetime.now():%Y-%m-%d %H:%M} &middot; {esc(models)}</p>",
    ]
    if job or provenance_name:
        out.append(
            f'<p class="meta">Job {esc(job)} &middot; Provenance: {esc(provenance_name)}</p>'
        )
    if research_question:
        out.append(f"<p><strong>Research question:</strong> {esc(research_question)}</p>")
    out += [f'<p class="warn">{esc(w)}</p>' for w in warnings]
    for section in sections:
        out.append(f"<h2>{esc(section.title)}</h2>")
        body = _markdown(section.markdown)
        out.append(f'<div class="failed">{body}</div>' if section.failed else body)
        if section.graph_html:
            out.append(
                f'<iframe sandbox="allow-scripts" title="{esc(section.title)}" '
                f'srcdoc="{esc(section.graph_html)}"></iframe>'
            )
    out.append("<h2>Documents analyzed</h2><ul>")
    out += [f"<li>{esc(d.file_name)}</li>" for d in docs]
    out.append(
        "</ul><p class='meta'>Machine-generated. Check findings and quotes against the "
        "original documents.</p></body></html>"
    )
    return "\n".join(out)
