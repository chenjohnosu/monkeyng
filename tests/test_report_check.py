"""The report check: what it finds, and that nothing it prints can hold document text."""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from monkey_core.llm_client import OllamaClient
from monkey_core.models import ParsedDocument
from monkey_core.provenance import ProvenanceRecord, ProvenanceRecorder
from monkey_core.provenance_bundle import artifact_names, build_record, write_bundle
from scripts import admin
from tests.test_made_up_interviews import ANSWERS, DOCS
from webapp import report_check
from webapp.report_check import COUNTS, check_record, failure_lines, main, safe_lines

ANVIL: dict[str, str] = ANSWERS["opposite_views"]["anvil"]
B = "Interview_B.md"


def _call(recorder: ProvenanceRecorder, step: str, prompt: str, answer: dict[str, Any]) -> None:
    recorder.begin_step(step)
    recorder.record_llm_call(
        model="m", role="synthesis", system_prompt="", prompt=prompt, response=json.dumps(answer), structured=True,
        started_at="2026-12-16T00:00:00+00:00", duration_s=1.0,
    )
    recorder.end_step()


def _stance(quote: str, label: str) -> dict[str, Any]:
    item = {"entity": "anvil logo", "source_file": B, "verbatim_quote": quote, "stance": label, "intensity": 0.9}
    return {"entities": [item], "synthesis": ""}


def _record(recorder: ProvenanceRecorder, docs: list[ParsedDocument]) -> ProvenanceRecord:
    return build_record(recorder, job="J0001", analysis="stance", created_at="2026-12-16T00:00:00+00:00",
                        code_version="x", models=[], settings={}, docs=docs, originals={})


class Judge:
    """A stand-in for the local model that always sees a negative attitude."""

    async def generate_structured(self, prompt: str, schema: Any, **_: Any) -> Any:
        if schema is report_check.AttitudeAnswer:
            assert "supportive" not in prompt, "the label must stay hidden"
            return schema(reason="wants it gone", attitude="negative")
        if schema is report_check.LostAnswer:
            return schema(lost_codes=["Dull blades", "Made up by the model"])
        return schema(reason="", verdict="fits")


FULL = "\n".join(doc.markdown for doc in DOCS)


async def test_finds_a_wrong_label_and_an_altered_quote() -> None:
    recorder = ProvenanceRecorder()
    _call(recorder, "stance", FULL, _stance(ANVIL[B], "supportive"))
    counts, findings, _ = await check_record(_record(recorder, DOCS), DOCS, Judge())  # type: ignore[arg-type]
    assert (counts["labels"], counts["wrong"], counts["quotes_changed"]) == (1, 1, 0)
    assert counts["read_partly"] == 0 and counts["never_named"] == 2
    assert findings[0].verdict == "wrong"

    recorder = ProvenanceRecorder()
    _call(recorder, "stance", FULL, _stance("I always adored the anvil and the whole ring", "critical"))
    counts, _, _ = await check_record(_record(recorder, DOCS), DOCS, Judge())  # type: ignore[arg-type]
    assert (counts["wrong"], counts["quotes_changed"]) == (0, 1)


async def test_finds_unread_text_and_lost_codes() -> None:
    def codes(*names: str) -> dict[str, Any]:
        return {"entries": [{"code": n, "definition": "d", "example_quote": ANVIL[B], "source_file": B,
                             "inclusion_criteria": "", "exclusion_criteria": ""} for n in names], "methodology_notes": ""}

    recorder = ProvenanceRecorder()
    half = len(FULL) // 2
    _call(recorder, "codebook", FULL[:half], codes("Anvil"))
    _call(recorder, "codebook", "", codes("Dull blades"))
    _call(recorder, "codebook", report_check._MERGE_START, codes("Anvil"))
    counts, _, lost = await check_record(_record(recorder, DOCS), DOCS, Judge())  # type: ignore[arg-type]
    assert counts["read_partly"] >= 1
    assert (counts["codes_found"], counts["codes_lost"], lost) == (2, 1, ["Dull blades"])


def test_only_fixed_words_and_numbers_are_printed() -> None:
    lines = safe_lines(dict.fromkeys(COUNTS, 3))
    assert [re.sub(r"\d+$", "", line) for line in lines] == [f"{text}: " for text in COUNTS.values()]
    with pytest.raises(ValueError):
        safe_lines({**dict.fromkeys(COUNTS, 0), "quotes": "Ann Smith"})  # type: ignore[dict-item]


def test_an_error_is_described_without_its_message() -> None:
    trace = ('Traceback\n  File "/home/ann/webapp/pipeline.py", line 12, in run\n    x\n'
             'pydantic_core.ValidationError: 1 error: input "Ann Smith said"\nSmithError: Ann\nAnn: hello')
    assert failure_lines(trace) == ["Error type: ValidationError", "Places in the code: webapp/pipeline.py:12"]


def test_the_command_writes_the_review_and_prints_only_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder = ProvenanceRecorder()
    _call(recorder, "stance", FULL, _stance(ANVIL[B], "supportive"))
    names = artifact_names(datetime(2026, 12, 16, tzinfo=UTC), 1, "stance")
    output = tmp_path / "J0001" / "output"
    write_bundle(_record(recorder, DOCS), out_dir=output, names=names, report_html="r", docs=DOCS, originals={},
                 intermediate={})

    class Client(Judge):
        def __init__(self, **_: Any) -> None: ...
        async def __aenter__(self) -> Client:
            return self
        async def __aexit__(self, *_: object) -> None: ...

    monkeypatch.setattr(report_check, "OllamaClient", Client)
    monkeypatch.setenv("MONKEY_JOBS_DIR", str(tmp_path))
    assert main(["1"]) == 0
    printed = capsys.readouterr()
    assert not printed.err
    assert [re.sub(r"\d+$", "", line) for line in printed.out.splitlines()] == [f"{t}: " for t in COUNTS.values()]
    page = (output / f"{names.stem}_review.html").read_text()
    assert ANVIL[B] in page and "Private." in page

    (output / names.provenance).write_text('{"job": "Ann Smith said"}')
    assert main(["1"]) == 1
    assert "Ann" not in "".join(capsys.readouterr())


def test_the_admin_command_hides_error_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        assert command[-1] == "5" and options["stderr"] == subprocess.DEVNULL
        return subprocess.CompletedProcess(command, 0, stdout="Quotes checked: 3\n")

    monkeypatch.setattr(admin.os, "geteuid", lambda: 0)
    monkeypatch.setattr(subprocess, "run", run)
    assert admin.main(["check-report", "5"]) == 0
    assert "Quotes checked: 3" in capsys.readouterr().out


@pytest.mark.integration
async def test_the_real_model_finds_planted_errors() -> None:
    """MONKEY_RUN_LIVE_OLLAMA=1. Two labels are right, one is the reverse of what was said."""
    if not os.environ.get("MONKEY_RUN_LIVE_OLLAMA"):
        pytest.skip("needs the real model")
    items = [
        {"entity": "anvil logo", "source_file": name, "verbatim_quote": ANVIL[name], "stance": label, "intensity": 0.9}
        for name, label in (("Interview_A.md", "supportive"), (B, "supportive"), ("Interview_C.md", "neutral"))
    ]
    recorder = ProvenanceRecorder()
    _call(recorder, "stance", FULL, {"entities": items, "synthesis": ""})
    async with OllamaClient() as llm:
        counts, findings, _ = await check_record(_record(recorder, DOCS), DOCS, llm)
    assert findings[1].verdict == "wrong", [f.reason for f in findings]
    assert findings[0].verdict == "fits" and counts["wrong"] == 1, [f.reason for f in findings]
