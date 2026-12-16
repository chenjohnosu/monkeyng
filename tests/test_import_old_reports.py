"""Test for importing reports made before the job service."""

from __future__ import annotations

from pathlib import Path

import pytest

from monkey_core.parser import parse_text
from scripts.import_old_reports import main
from webapp.jobs import JobStore
from webapp.pipeline import PRESETS, Section, render_report


def test_old_reports_get_an_owner_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = tmp_path / "old"
    old.mkdir()
    preset = PRESETS["interview"]
    docs = [parse_text("x", file_name="a.md"), parse_text("y", file_name="b.md")]
    page = render_report("R&D: notes: Interview study", preset, docs, [Section("S", "t")], [], "m")
    (old / "abc.html").write_text(page, encoding="utf-8")
    (old / "other.html").write_text("<h1>Not a report</h1>", encoding="utf-8")
    args = ["--reports-dir", str(old), "--jobs-dir", str(tmp_path / "jobs")]
    args += ["--owner-id", "u1", "--owner-name", "Ann"]
    assert main(args) == 0
    assert main(args) == 0  # a second run adds nothing
    assert "1 reports imported." in capsys.readouterr().out
    store = JobStore(tmp_path / "jobs")
    jobs = store.list_jobs("u1")
    assert len(jobs) == 1
    job = jobs[0]
    assert (job.kb_name, job.preset, job.documents) == ("R&D: notes", "interview", 2)
    assert (job.state, job.uses_gpu) == ("done", True)
    saved = store.folder(job.number) / "output" / f"{job.stem}_report.html"
    assert saved.read_text(encoding="utf-8") == page
