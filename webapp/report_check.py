"""Check a finished report on this PC. The review page is for the user; only counts are printed.

Run by ``sudo scripts/admin.py check-report NUMBER`` inside the report service. Everything printed here may
be shown to a developer or an outside assistant, so it holds fixed words and numbers, never document text.
"""

from __future__ import annotations

import asyncio
import builtins
import os
import random
import re
import sys
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from monkey_core.llm_client import OllamaClient
from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.ports import LLMProvider
from monkey_core.practitioner import QuoteMiningOutput
from monkey_core.prompts import MAP_REDUCE_SYNTHESIS_PROMPT
from monkey_core.provenance import LLMCallEvent, ProvenanceRecord, StepEvent, TruncationEvent
from monkey_core.qda import CategorizeOutput, CodebookOutput
from monkey_core.quote_check import QuoteChecker
from monkey_core.sentiment import DocumentSentiment, EntityStanceReport
from webapp.review_page import render_review

__all__ = ["COUNTS", "Finding", "check_record", "failure_lines", "main", "safe_lines"]

Verdict = Literal["fits", "doubtful", "wrong"]

# The only things that may be printed, in this order: a fixed sentence and a number.
COUNTS: dict[str, str] = {
    "documents": "Documents in the report",
    "steps_failed": "Steps that failed",
    "cut_off": "Times text or an answer was cut off",
    "read_partly": "Documents not read to the end by some step",
    "never_named": "Documents that no checked result names",
    "quotes": "Quotes checked",
    "quotes_changed": "Quotes not word for word",
    "labels": "Labels, codes and themes checked against their quote",
    "doubtful": "Of these, doubtful",
    "wrong": "Of these, wrong",
    "unchecked": "Of these, the local model gave no usable answer",
    "codes_found": "Codes found in the separate parts",
    "codes_lost": "Codes lost when the parts were joined",
}


@dataclass
class Finding:
    """One result of the report with its quote, and what the check says about it."""

    step: str
    label: str
    meaning: str
    quote: str
    source: str
    blind: tuple[str, str] | None = None  # (what it is about, the label to find again)
    quote_note: str = ""
    verdict: Verdict | None = None
    reason: str = ""


class FitAnswer(BaseModel):
    """Whether a quote supports a code or theme; the reason comes first."""

    reason: str
    verdict: Verdict


class AttitudeAnswer(BaseModel):
    """The attitude of a quote, judged without knowing the label in the report."""

    reason: str
    attitude: Literal["positive", "negative", "neutral", "mixed"]


class LostAnswer(BaseModel):
    """Codes of the parts that the final codebook no longer covers."""

    lost_codes: list[str]


_ATTITUDE = {"supportive": "positive", "critical": "negative", "ambivalent": "mixed"}
_FIT_PROMPT = (
    "Does the passage support the label? Give a short reason, then the verdict: fits, doubtful, or wrong.\n\n"
    "Label: {label}\nMeaning: {meaning}\n\nPassage:\n{quote}"
)
_ATTITUDE_PROMPT = (
    "What attitude does the speaker of this passage show toward: {about}? Give a short reason, then the "
    "attitude: positive (likes or defends it), negative (dislikes it or wants it gone), mixed (both), or "
    "neutral (neither).\n\nPassage:\n{quote}"
)
_LOST_PROMPT = (
    "Several codebooks were joined into one. List in lost_codes every code of the separate codebooks whose "
    "meaning the final codebook no longer covers, copied exactly. Return an empty list if none is lost.\n\n"
    "Separate codebooks:\n{parts}\n\nFinal codebook:\n{final}"
)
# Steps that must read every document to its end; the others work from earlier results or without the model.
_FULL_TEXT = frozenset({"codebook", "interpret", "quotes", "personas", "stance", "sentiment", "categories",
                        "timeline", "entities", "comparison"})
_MERGE_START = MAP_REDUCE_SYNTHESIS_PROMPT.split(".")[0]


def _calls(record: ProvenanceRecord) -> dict[str, list[LLMCallEvent]]:
    calls: dict[str, list[LLMCallEvent]] = {}
    for event in record.events:
        if isinstance(event, LLMCallEvent):
            calls.setdefault(event.step, []).append(event)
    return calls


def _findings(step: str, response: str) -> list[Finding]:
    """Turn one model answer of a step into results that can be checked."""
    if step == "sentiment":
        return [
            Finding(step, f"{a.aspect}: {a.polarity}", "", a.evidence_quote, a.source_file, (a.aspect, a.polarity))
            for a in DocumentSentiment.model_validate_json(response).aspects
        ]
    if step == "stance":
        return [
            Finding(step, f"{e.entity}: {e.stance}", "", e.verbatim_quote, e.source_file,
                    (e.entity, _ATTITUDE.get(e.stance, e.stance)))
            for e in EntityStanceReport.model_validate_json(response).entities
        ]
    if step == "codebook":
        return [
            Finding(step, e.code, e.definition, e.example_quote, e.source_file)
            for e in CodebookOutput.model_validate_json(response).entries
        ]
    if step == "quotes":
        return [
            Finding(step, q.theme, "the theme of the passage", q.quote, q.source_file)
            for q in QuoteMiningOutput.model_validate_json(response).quotes
        ]
    if step == "categories":
        return [
            Finding(step, a.assigned_category, a.rationale, a.supporting_excerpt, a.file_name)
            for a in CategorizeOutput.model_validate_json(response).assignments
        ]
    return []


def _pieces(text: str) -> list[str]:
    """Cut a text into sentences without spaces, to look for them in what was sent."""
    return [p for p in ("".join(s.split()) for s in re.split(r"(?<=[.!?。！？])\s*|\n", text)) if len(p) > 3]


def _read_partly(docs: Sequence[ParsedDocument], calls: dict[str, list[LLMCallEvent]]) -> set[str]:
    """Return the documents of which some full-text step did not see every sentence."""
    partly: set[str] = set()
    for step, events in calls.items():
        if step not in _FULL_TEXT:
            continue
        sent = "".join("".join(event.prompt.split()) for event in events)
        for doc in docs:
            pieces = _pieces(doc.markdown)
            # A sentence may be cut where two parts meet; more than a few missing means lost text.
            if pieces and sum(piece not in sent for piece in pieces) > 2 + len(pieces) // 50:
                partly.add(doc.doc_id)
    return partly


async def _judge(finding: Finding, llm: LLMProvider) -> None:
    """Let the local model judge one result; attitudes are judged without showing the label."""
    if finding.blind is None:
        fit = await llm.generate_structured(
            _FIT_PROMPT.format(label=finding.label, meaning=finding.meaning, quote=finding.quote),
            FitAnswer, role="synthesis",
        )
        finding.verdict, finding.reason = fit.verdict, fit.reason
        return
    about, expected = finding.blind
    seen = await llm.generate_structured(
        _ATTITUDE_PROMPT.format(about=about, quote=finding.quote), AttitudeAnswer, role="synthesis"
    )
    finding.reason = f"Judged again without the label: {seen.attitude}. {seen.reason}"
    if seen.attitude == expected:
        finding.verdict = "fits"
    else:
        finding.verdict = "wrong" if {seen.attitude, expected} == {"positive", "negative"} else "doubtful"


async def _lost_codes(calls: Sequence[LLMCallEvent], llm: LLMProvider) -> tuple[int, list[str]]:
    """Return how many codes the parts had, and those the final codebook no longer covers."""
    parts = [c for c in calls if not c.prompt.startswith(_MERGE_START)]
    if len(parts) < 2:
        return 0, []
    found = [e for c in parts for e in CodebookOutput.model_validate_json(c.response).entries]
    final = CodebookOutput.model_validate_json(calls[-1].response).entries

    def text(entries: Iterable[Any]) -> str:
        return "\n".join(f"- {e.code}: {e.definition}" for e in entries)

    answer = await llm.generate_structured(
        _LOST_PROMPT.format(parts=text(found), final=text(final)), LostAnswer, role="synthesis"
    )
    names = {e.code for e in found}
    return len(found), sorted({code for code in answer.lost_codes if code in names})


async def check_record(
    record: ProvenanceRecord, docs: Sequence[ParsedDocument], llm: LLMProvider
) -> tuple[dict[str, int], list[Finding], list[str]]:
    """Check one report; return the counts, every result checked, and the codes that were lost."""
    calls = _calls(record)
    counts = dict.fromkeys(COUNTS, 0)
    findings: list[Finding] = []
    for step, events in calls.items():
        merged = step in ("sentiment", "stance", "codebook")
        for event in events[-1:] if merged else events:
            try:
                findings += _findings(step, event.response)
            except ValidationError:
                counts["unchecked"] += 1
    checker = QuoteChecker(docs)
    for finding in findings:
        finding.quote_note = checker.mark(finding.quote, finding.source)
        try:
            await _judge(finding, llm)
        except (ValidationError, TimeoutError):
            counts["unchecked"] += 1
    lost: list[str] = []
    if "codebook" in calls:
        try:
            counts["codes_found"], lost = await _lost_codes(calls["codebook"], llm)
        except (ValidationError, TimeoutError):
            counts["unchecked"] += 1
    sources = " ".join(finding.source for finding in findings)
    counts |= {
        "documents": len(docs),
        "steps_failed": sum(isinstance(e, StepEvent) and e.failed for e in record.events),
        "cut_off": sum(
            isinstance(e, TruncationEvent) or (isinstance(e, LLMCallEvent) and (e.input_cut_off or e.output_cut_off))
            for e in record.events
        ),
        "read_partly": len(_read_partly(docs, calls)),
        "never_named": sum(doc.file_name not in sources for doc in docs) if findings else 0,
        "quotes": checker.checked,
        "quotes_changed": checker.checked - checker.exact,
        "labels": len(findings),
        "doubtful": sum(f.verdict == "doubtful" for f in findings),
        "wrong": sum(f.verdict == "wrong" for f in findings),
        "codes_lost": len(lost),
    }
    return counts, findings, lost


def safe_lines(counts: dict[str, int]) -> list[str]:
    """Return the printable summary: the fixed sentences with whole numbers, and nothing else."""
    return [f"{sentence}: {int(counts[key])}" for key, sentence in COUNTS.items()]


_FRAME = re.compile(r'File "[^"]*/((?:monkey_core|webapp|gateway)/\w+\.py)", line (\d+)')
_ERROR = re.compile(r"^(?:\w+\.)*([A-Za-z]+)(?::|$)", re.MULTILINE)
_KNOWN_ERRORS = frozenset(name for name in dir(builtins) if name.endswith(("Error", "Exception"))) | {
    "ValidationError", "ClientError", "ClientConnectorError", "ClientResponseError", "ServerDisconnectedError",
    "CancelledError", "BadZipFile", "JSONDecodeError",
}


def failure_lines(trace: str) -> list[str]:
    """Describe an error by its type and places in our code; its message may quote a document."""
    kinds = [name for name in _ERROR.findall(trace) if name in _KNOWN_ERRORS]
    places = [f"{name}:{line}" for name, line in _FRAME.findall(trace)]
    return [f"Error type: {kinds[-1] if kinds else 'unknown'}", f"Places in the code: {', '.join(places[-6:]) or 'none'}"]


def _load(output: Path) -> tuple[ProvenanceRecord, list[ParsedDocument], str]:
    file = next(iter(output.glob("*_provenance.json")))
    record = ProvenanceRecord.model_validate_json(file.read_text(encoding="utf-8"))
    with zipfile.ZipFile(file.with_suffix(".zip")) as bundle:
        docs = [
            parse_text(bundle.read(d.extracted_path).decode("utf-8"), file_name=d.file_name, doc_id=d.doc_id)
            for d in record.documents
        ]
    return record, docs, file.name.removesuffix("_provenance.json")


async def _run(folder: Path) -> list[str]:
    output = folder / "output"
    if not any(output.glob("*_provenance.json")):
        log = folder / "error.log"
        if log.is_file():
            return ["This job failed.", *failure_lines(log.read_text(encoding="utf-8"))]
        return ["This job has no finished report with provenance."]
    record, docs, stem = _load(output)
    async with OllamaClient(base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")) as llm:
        counts, findings, lost = await check_record(record, docs, llm)
    sample = random.sample(findings, min(10, len(findings)))
    page = render_review(record.job, safe_lines(counts), findings, sample, lost)
    (output / f"{stem}_review.html").write_text(page, encoding="utf-8")
    return safe_lines(counts)


def main(argv: Sequence[str]) -> int:
    """Check the job with the given number; print only fixed sentences and numbers."""
    try:
        number = int(argv[0])
        lines = asyncio.run(_run(Path(os.environ.get("MONKEY_JOBS_DIR", "./.monkey_jobs")) / f"J{number:04d}"))
    except Exception:  # never let a message or traceback with document text through
        import traceback

        print("\n".join(["The check itself failed.", *failure_lines(traceback.format_exc())]))
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
